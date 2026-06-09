import argparse
import csv
import json
import math
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from physics.skeleton import SMPL_JOINT_NAMES  # noqa: E402


def load_pose(path):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as data:
            if "poses" not in data:
                raise KeyError(f"AMASS npz missing 'poses': {path}")
            pose = np.asarray(data["poses"])
        if pose.ndim == 3 and pose.shape[1:] == (24, 3):
            return torch.as_tensor(pose, dtype=torch.float32).contiguous()
        if pose.ndim == 2 and pose.shape[1] >= 72:
            return torch.as_tensor(pose[:, :72], dtype=torch.float32).reshape(-1, 24, 3).contiguous()
        raise ValueError(f"Unsupported AMASS pose shape {pose.shape} in {path}")
    with path.open("rb") as f:
        data = pickle.load(f, encoding="latin1")
    if isinstance(data, dict):
        pose = data["gt"] if "gt" in data else data["poses"]
    else:
        pose = data
    pose = torch.as_tensor(pose, dtype=torch.float32)
    if pose.ndim == 2 and pose.shape[1] >= 72:
        pose = pose[:, :72].reshape(-1, 24, 3)
    else:
        pose = pose.reshape(-1, 24, 3)
    return pose.contiguous()


def load_pose_sample(path, frame_stride=1, max_frames=0):
    pose = load_pose(path)
    stride = max(1, int(frame_stride))
    if stride > 1:
        pose = pose[::stride]
    max_frames = int(max_frames)
    if max_frames > 0 and pose.shape[0] > max_frames:
        idx = torch.linspace(0, pose.shape[0] - 1, steps=max_frames).round().long()
        pose = pose.index_select(0, idx)
    return pose


def list_pose_paths(dataset_dir, max_sequences=0, seed=1234):
    root = Path(dataset_dir)
    paths = sorted(root.rglob("*.pkl")) + sorted(root.rglob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .pkl or .npz pose files found in {dataset_dir}")
    max_sequences = int(max_sequences)
    if max_sequences > 0 and len(paths) > max_sequences:
        rng = random.Random(seed)
        paths = list(paths)
        rng.shuffle(paths)
        paths = sorted(paths[:max_sequences])
    return paths


def split_names(names, val_ratio, seed):
    names = list(names)
    shuffled = list(names)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(names) * val_ratio)))
    val = set(shuffled[:val_count])
    train = [name for name in names if name not in val]
    val_ordered = [name for name in names if name in val]
    return train, val_ordered


def quantile_limits(pose, lower_q, upper_q):
    flat = pose.reshape(-1, 24, 3)
    lower = torch.quantile(flat, float(lower_q), dim=0)
    upper = torch.quantile(flat, float(upper_q), dim=0)
    return lower, upper


def minmax_limits(pose):
    flat = pose.reshape(-1, 24, 3)
    return flat.amin(dim=0), flat.amax(dim=0)


def write_limits(path, lower, upper):
    rows = []
    lower = lower.clone()
    upper = upper.clone()
    lower[0] = -math.pi
    upper[0] = math.pi
    for joint_id, joint_name in enumerate(SMPL_JOINT_NAMES):
        row = {"joint_id": joint_id, "joint_name": joint_name}
        for axis, axis_name in enumerate(["x", "y", "z"]):
            lo = float(lower[joint_id, axis])
            hi = float(upper[joint_id, axis])
            row[f"min_{axis_name}_rad"] = lo
            row[f"max_{axis_name}_rad"] = hi
            row[f"min_{axis_name}_deg"] = math.degrees(lo)
            row[f"max_{axis_name}_deg"] = math.degrees(hi)
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def violation_stats(pose, lower, upper):
    flat = pose.reshape(-1, 24, 3)
    below = flat < lower.reshape(1, 24, 3)
    above = flat > upper.reshape(1, 24, 3)
    viol = below | above
    rows = []
    for joint_id, joint_name in enumerate(SMPL_JOINT_NAMES):
        mag = torch.relu(lower[joint_id] - flat[:, joint_id]) + torch.relu(flat[:, joint_id] - upper[joint_id])
        rows.append(
            {
                "joint_id": joint_id,
                "joint_name": joint_name,
                "violation_frac": float(viol[:, joint_id].float().mean()),
                "mean_violation_deg": float(torch.rad2deg(mag).mean()),
                "max_violation_deg": float(torch.rad2deg(mag).max()),
            }
        )
    return rows


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Build SMPL axis-angle joint limits from a dataset split.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--split", choices=["train", "all"], default="train")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--method", choices=["minmax", "quantile"], default="minmax")
    parser.add_argument("--lower_q", type=float, default=0.001)
    parser.add_argument("--upper_q", type=float, default=0.999)
    parser.add_argument("--margin_deg", type=float, default=0.0)
    parser.add_argument("--max_sequences", type=int, default=0)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--max_frames_per_sequence", type=int, default=0)
    args = parser.parse_args()

    paths = list_pose_paths(args.dataset_dir, max_sequences=args.max_sequences, seed=args.seed)
    names = [path.stem for path in paths]
    train_names, val_names = split_names(names, args.val_ratio, args.seed)
    selected = set(names if args.split == "all" else train_names)
    selected_paths = [path for path in paths if path.stem in selected]

    poses = torch.cat(
        [load_pose_sample(path, args.frame_stride, args.max_frames_per_sequence) for path in selected_paths],
        dim=0,
    )
    if args.method == "minmax":
        lower, upper = minmax_limits(poses)
    else:
        lower, upper = quantile_limits(poses, args.lower_q, args.upper_q)

    margin = math.radians(float(args.margin_deg))
    lower = lower - margin
    upper = upper + margin
    write_limits(Path(args.out_csv), lower, upper)

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.out_csv).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    split = {"train_sequences": train_names, "val_sequences": val_names, "selected_split": args.split}
    (out_dir / "joint_limit_split.json").write_text(json.dumps(split, indent=2))
    summary = {
        "dataset_dir": str(args.dataset_dir),
        "out_csv": str(args.out_csv),
        "split": args.split,
        "method": args.method,
        "lower_q": args.lower_q,
        "upper_q": args.upper_q,
        "margin_deg": args.margin_deg,
        "max_sequences": args.max_sequences,
        "frame_stride": args.frame_stride,
        "max_frames_per_sequence": args.max_frames_per_sequence,
        "num_sequences": len(paths),
        "num_selected_sequences": len(selected_paths),
        "num_frames": int(poses.shape[0]),
    }
    (out_dir / "joint_limit_summary.json").write_text(json.dumps(summary, indent=2))

    all_pose = torch.cat([load_pose_sample(path, args.frame_stride, args.max_frames_per_sequence) for path in paths], dim=0)
    train_pose = poses
    val_paths = [path for path in paths if path.stem in set(val_names)]
    val_pose = torch.cat([load_pose_sample(path, args.frame_stride, args.max_frames_per_sequence) for path in val_paths], dim=0)
    write_csv(out_dir / "joint_limit_train_violation.csv", violation_stats(train_pose, lower, upper))
    write_csv(out_dir / "joint_limit_val_violation.csv", violation_stats(val_pose, lower, upper))
    write_csv(out_dir / "joint_limit_all_violation.csv", violation_stats(all_pose, lower, upper))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
