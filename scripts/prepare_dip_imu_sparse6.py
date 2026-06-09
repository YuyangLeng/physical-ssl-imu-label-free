import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from physics.skeleton import DIP_IMU_NAMES  # noqa: E402


SPARSE_SENSOR_NAMES = [
    "left_elbow",
    "right_elbow",
    "left_knee",
    "right_knee",
    "head",
]

PELVIS_SENSOR_CHOICES = {
    "belly": "belly",
    "spine2": "spine2",
}


def load_pickle(path):
    with Path(path).open("rb") as f:
        return pickle.load(f, encoding="latin1")


def finite_rows(*arrays):
    mask = None
    for array in arrays:
        flat = np.asarray(array).reshape(array.shape[0], -1)
        current = np.isfinite(flat).all(axis=1)
        mask = current if mask is None else (mask & current)
    return mask


def rotation_validity(ori):
    r = ori.reshape(-1, 3, 3)
    eye = np.eye(3, dtype=r.dtype)
    ortho = np.matmul(np.swapaxes(r, -1, -2), r) - eye
    det = np.linalg.det(r)
    return {
        "max_orthogonality_error": float(np.abs(ortho).max()),
        "mean_orthogonality_error": float(np.abs(ortho).mean()),
        "min_det": float(det.min()),
        "max_det": float(det.max()),
        "mean_det": float(det.mean()),
    }


def convert_file(path, out_path, sensor_indices, trim_nan):
    data = load_pickle(path)
    required = ["gt", "imu_ori", "imu_acc"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"{path} missing keys: {missing}")

    gt = np.asarray(data["gt"], dtype=np.float32)
    ori = np.asarray(data["imu_ori"], dtype=np.float32)[:, sensor_indices]
    acc = np.asarray(data["imu_acc"], dtype=np.float32)[:, sensor_indices]
    n_raw = min(gt.shape[0], ori.shape[0], acc.shape[0])
    gt = gt[:n_raw]
    ori = ori[:n_raw]
    acc = acc[:n_raw]

    valid = finite_rows(gt, ori, acc)
    if trim_nan:
        gt = gt[valid]
        ori = ori[valid]
        acc = acc[valid]

    out = {
        "gt": gt,
        "ori": ori,
        "acc": acc,
        "source_path": str(path),
        "source_dataset": "DIP_IMU_raw",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)

    rot_stats = rotation_validity(ori)
    return {
        "source": str(path),
        "output": str(out_path),
        "frames_raw": int(n_raw),
        "frames_written": int(gt.shape[0]),
        "dropped_nonfinite_frames": int(n_raw - gt.shape[0]) if trim_nan else int((~valid).sum()),
        "gt_shape": list(gt.shape),
        "ori_shape": list(ori.shape),
        "acc_shape": list(acc.shape),
        "gt_min": float(np.nanmin(gt)),
        "gt_max": float(np.nanmax(gt)),
        "acc_min": float(np.nanmin(acc)),
        "acc_max": float(np.nanmax(acc)),
        **rot_stats,
    }


def main():
    parser = argparse.ArgumentParser(description="Convert raw DIP-IMU pkls to the sparse-6 format used by the current IMU training scripts.")
    parser.add_argument("--raw_dir", required=True, help="Raw DIP_IMU directory containing s_*/XX.pkl files.")
    parser.add_argument("--out_dir", required=True, help="Output directory for converted sparse-6 pkls.")
    parser.add_argument("--pelvis_sensor", choices=sorted(PELVIS_SENSOR_CHOICES), default="belly")
    parser.add_argument("--trim_nan", action="store_true", help="Drop frames with non-finite gt/ori/acc values.")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    pelvis_name = PELVIS_SENSOR_CHOICES[args.pelvis_sensor]
    sensor_names = SPARSE_SENSOR_NAMES + [pelvis_name]
    sensor_indices = [DIP_IMU_NAMES.index(name) for name in sensor_names]

    files = sorted(raw_dir.glob("s_*/*.pkl"))
    if not files:
        raise FileNotFoundError(f"No raw DIP-IMU pkls found under {raw_dir}")

    rows = []
    for path in files:
        seq_name = f"{path.parent.name}_{path.stem}"
        row = convert_file(path, out_dir / f"{seq_name}.pkl", sensor_indices, args.trim_nan)
        row["sequence"] = seq_name
        rows.append(row)

    mapping_rows = [
        {
            "sparse_sensor_id": i,
            "training_sensor_name": name if i < 5 else "pelvis",
            "dip_sensor_name": name,
            "dip_sensor_index": idx,
        }
        for i, (name, idx) in enumerate(zip(sensor_names, sensor_indices))
    ]

    summary = {
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "num_sequences": len(rows),
        "total_frames": int(sum(row["frames_written"] for row in rows)),
        "trim_nan": bool(args.trim_nan),
        "sensor_mapping": mapping_rows,
        "frame_count_min": int(min(row["frames_written"] for row in rows)),
        "frame_count_max": int(max(row["frames_written"] for row in rows)),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "conversion_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    with (out_dir / "conversion_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "sensor_mapping.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(mapping_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mapping_rows)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
