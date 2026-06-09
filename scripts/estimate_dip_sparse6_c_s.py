import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from physics.smpl_fk import smpl_axis_angle_fk  # noqa: E402


SENSOR_NAMES = ["L_LowArm", "R_LowArm", "L_LowLeg", "R_LowLeg", "Head", "Pelvis"]
SENSOR_JOINT_NAMES = ["left_elbow", "right_elbow", "left_knee", "right_knee", "head", "pelvis"]
SENSOR_JOINT_IDS = [18, 19, 4, 5, 15, 0]


def load_pkl(path):
    with Path(path).open("rb") as f:
        return pickle.load(f, encoding="latin1")


def geodesic_deg(pred, target):
    rel = pred.transpose(-1, -2) @ target
    cos = ((torch.diagonal(rel, dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
    skew_vec = torch.stack(
        (
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ),
        dim=-1,
    )
    sin = 0.5 * torch.linalg.norm(skew_vec, dim=-1)
    return torch.rad2deg(torch.atan2(sin, cos))


def project_to_rotation(matrix):
    u, _, vh = torch.linalg.svd(matrix)
    rot = u @ vh
    bad = torch.linalg.det(rot) < 0
    if bad.any():
        u = u.clone()
        u[bad, :, -1] *= -1.0
        rot = u @ vh
    return rot


def iter_batches(gt, ori, batch_size, device):
    n = min(gt.shape[0], ori.shape[0])
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        pose = torch.as_tensor(gt[start:end], dtype=torch.float32, device=device).reshape(-1, 24, 3)
        target_ori = torch.as_tensor(ori[start:end], dtype=torch.float32, device=device)
        yield pose, target_ori


def estimate_c_s(paths, batch_size, device):
    c_sum = torch.zeros(6, 3, 3, dtype=torch.float64, device=device)
    count = 0
    idx = torch.as_tensor(SENSOR_JOINT_IDS, dtype=torch.long, device=device)
    with torch.no_grad():
        for path in paths:
            data = load_pkl(path)
            for pose, target_ori in iter_batches(data["gt"], data["ori"], batch_size, device):
                _, global_rot = smpl_axis_angle_fk(pose)
                bone = global_rot.index_select(-3, idx)
                c_t = bone.transpose(-1, -2) @ target_ori
                c_sum += c_t.double().sum(dim=0)
                count += c_t.shape[0]
    c_mean = c_sum / float(max(count, 1))
    return project_to_rotation(c_mean.float()), count


def evaluate(paths, c_s, batch_size, device):
    idx = torch.as_tensor(SENSOR_JOINT_IDS, dtype=torch.long, device=device)
    c_s = c_s.to(device=device, dtype=torch.float32)
    sensor_sums = torch.zeros(6, dtype=torch.float64, device=device)
    sensor_sq_sums = torch.zeros(6, dtype=torch.float64, device=device)
    sensor_max = torch.zeros(6, dtype=torch.float64, device=device)
    count = 0
    rows = []
    with torch.no_grad():
        for path in paths:
            data = load_pkl(path)
            seq_sum = torch.zeros(6, dtype=torch.float64, device=device)
            seq_count = 0
            for pose, target_ori in iter_batches(data["gt"], data["ori"], batch_size, device):
                _, global_rot = smpl_axis_angle_fk(pose)
                bone = global_rot.index_select(-3, idx)
                err = geodesic_deg(bone @ c_s.reshape(1, 6, 3, 3), target_ori).double()
                sensor_sums += err.sum(dim=0)
                sensor_sq_sums += (err * err).sum(dim=0)
                sensor_max = torch.maximum(sensor_max, err.max(dim=0).values)
                seq_sum += err.sum(dim=0)
                seq_count += err.shape[0]
                count += err.shape[0]
            seq_mean = seq_sum / float(max(seq_count, 1))
            row = {"sequence": Path(path).stem, "frames": int(seq_count)}
            for sensor_id, sensor in enumerate(SENSOR_NAMES):
                row[f"{sensor}_mean_error_deg"] = float(seq_mean[sensor_id].cpu())
            rows.append(row)
    mean = sensor_sums / float(max(count, 1))
    rmse = torch.sqrt(sensor_sq_sums / float(max(count, 1)))
    summary_rows = []
    for sensor_id, sensor in enumerate(SENSOR_NAMES):
        summary_rows.append(
            {
                "sensor_id": sensor_id,
                "sensor": sensor,
                "bone_joint": SENSOR_JOINT_NAMES[sensor_id],
                "mean_error_deg": float(mean[sensor_id].cpu()),
                "rmse_error_deg": float(rmse[sensor_id].cpu()),
                "max_error_deg": float(sensor_max[sensor_id].cpu()),
            }
        )
    return summary_rows, rows, int(count)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Estimate fixed DIP sparse-6 bone-to-sensor rotations C_s from GT FK and IMU orientation.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    paths = sorted(Path(args.dataset_dir).glob("*.pkl"))
    if not paths:
        raise FileNotFoundError(f"No converted DIP sparse-6 pkls found in {args.dataset_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    c_s, frames_for_fit = estimate_c_s(paths, args.batch_size, device)
    summary_rows, seq_rows, frames_for_eval = evaluate(paths, c_s, args.batch_size, device)

    torch.save(
        {
            "c_s": c_s.cpu(),
            "sensor_names": SENSOR_NAMES,
            "sensor_joint_names": SENSOR_JOINT_NAMES,
            "sensor_joint_ids": SENSOR_JOINT_IDS,
            "dataset_dir": str(args.dataset_dir),
        },
        out_dir / "dip_sparse6_c_s.pt",
    )
    write_csv(out_dir / "dip_sparse6_c_s_sensor_errors.csv", summary_rows)
    write_csv(out_dir / "dip_sparse6_c_s_sequence_errors.csv", seq_rows)
    (out_dir / "dip_sparse6_c_s_matrices.txt").write_text(str(c_s.cpu().numpy()))
    report = {
        "dataset_dir": str(args.dataset_dir),
        "frames_for_fit": frames_for_fit,
        "frames_for_eval": frames_for_eval,
        "sensor_summary": summary_rows,
    }
    (out_dir / "dip_sparse6_c_s_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
