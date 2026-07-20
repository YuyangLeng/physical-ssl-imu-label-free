import argparse
import csv
import json
import math
import pickle
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.append(str(Path(__file__).resolve().parents[1]))

from debug.prepare_totalcapture_sequence import read_sensor_file  # noqa: E402
from physics.rotations import axis_angle_to_matrix  # noqa: E402
from physics.smpl_fk import smpl_axis_angle_fk  # noqa: E402
from scripts.debug_ttc_no_acc_constraint_sweep import (  # noqa: E402
    RIGHT_ARM_IDS,
    RIGHT_ARM_JOINTS,
    SENSOR_JOINT_NAMES,
    SENSORS,
    SMPL_JOINT_NAMES,
    BoundedIMUViT,
    SweepConfig,
    center_and_scale,
    geodesic_rad,
    grad_norm,
    load_fixed_c_s,
    load_joint_limits_csv,
    lr_for_epoch,
    make_variant_limits,
    write_csv,
)


WINDOW_TRAIN_DEFAULT = 1024
WINDOW_STRIDE_DEFAULT = 512
RAW_FEATURE_ACC_SCALE = 30.0
SENSOR_JOINT_IDS = [18, 19, 4, 5, 15, 0]
COMBO_PRIOR_GROUPS = {
    "right_upper": ["right_collar", "right_shoulder", "right_elbow", "right_wrist", "right_hand"],
    "left_upper": ["left_collar", "left_shoulder", "left_elbow", "left_wrist", "left_hand"],
    "right_lower": ["right_hip", "right_knee", "right_ankle", "right_foot"],
    "left_lower": ["left_hip", "left_knee", "left_ankle", "left_foot"],
    "spine": ["spine1", "spine2", "spine3", "neck", "head"],
}
DEFAULT_COMBO_PRIOR_GROUPS = ["right_upper", "left_upper", "right_lower", "left_lower", "spine"]


def build_raw_imu_features(acc, ori):
    return torch.cat([acc.reshape(acc.shape[0], -1) / RAW_FEATURE_ACC_SCALE, ori.reshape(ori.shape[0], -1)], dim=-1)


def geodesic_deg(pred, target):
    return torch.rad2deg(geodesic_rad(pred, target))


def smpl_fk_flat(pose_axis_angle):
    flat = pose_axis_angle.reshape(-1, 24, 3)
    joint_pos, joint_rot = smpl_axis_angle_fk(flat)
    pos_shape = pose_axis_angle.shape[:-2] + (24, 3)
    rot_shape = pose_axis_angle.shape[:-2] + (24, 3, 3)
    return joint_pos.reshape(pos_shape), joint_rot.reshape(rot_shape)


def joint_limit_loss_frames(pose_axis_angle, lower, upper):
    flat = pose_axis_angle.reshape(-1, 24, 3)
    below = torch.relu(lower.reshape(1, 24, 3) - flat)
    above = torch.relu(flat - upper.reshape(1, 24, 3))
    violation = below + above
    violation = violation.clone()
    violation[:, 0] = 0.0
    return (violation * violation).mean(), violation.abs().amax()


def second_difference_mid(pos, fps):
    denom = (1.0 / float(fps)) ** 2
    if pos.ndim == 4:
        return (pos[:, 2:] + pos[:, :-2] - 2.0 * pos[:, 1:-1]) / denom
    if pos.ndim == 3:
        return (pos[2:] + pos[:-2] - 2.0 * pos[1:-1]) / denom
    raise ValueError(f"Expected [B,T,S,3] or [T,S,3] position tensor, got shape {tuple(pos.shape)}")


def robust_clipped_huber(diff, clip=20.0, delta=1.0):
    diff = diff.clamp(-float(clip), float(clip))
    abs_diff = diff.abs()
    return torch.where(abs_diff <= delta, 0.5 * abs_diff * abs_diff / delta, abs_diff - 0.5 * delta).mean()


def acc_metrics(pred_acc, target_acc):
    diff = pred_acc - target_acc
    return {
        "acc_mae": float(diff.abs().mean().detach()),
        "acc_rmse": float(torch.sqrt((diff * diff).mean()).detach()),
        "acc_max_abs": float(diff.abs().max().detach()),
    }


def broadcast_c_s_like(c_s, pred_bone):
    if c_s.ndim == 3:
        return c_s.reshape((1,) * (pred_bone.ndim - 3) + (6, 3, 3))
    if c_s.ndim == 4:
        extra = pred_bone.ndim - c_s.ndim
        if extra < 0:
            raise ValueError(f"Cannot broadcast c_s shape {tuple(c_s.shape)} to pred_bone shape {tuple(pred_bone.shape)}")
        return c_s.reshape(c_s.shape[0], *([1] * extra), 6, 3, 3)
    raise ValueError(f"Expected c_s shape [6,3,3] or [B,6,3,3], got {tuple(c_s.shape)}")


def compute_metrics(pred_pose, gt_pose, target_ori, c_s):
    pred_local = axis_angle_to_matrix(pred_pose)
    gt_local = axis_angle_to_matrix(gt_pose)
    local_err = geodesic_deg(pred_local, gt_local)
    pred_joint_pos, pred_global = smpl_fk_flat(pred_pose)
    gt_joint_pos, gt_global = smpl_fk_flat(gt_pose)
    idx = torch.as_tensor(SENSOR_JOINT_IDS, device=pred_pose.device)
    pred_bone = pred_global.index_select(-3, idx)
    gt_bone = gt_global.index_select(-3, idx)
    pred_imu = pred_bone @ broadcast_c_s_like(c_s, pred_bone)
    sensor_ori_err = geodesic_deg(pred_imu, target_ori)
    sensor_bone_global_err = geodesic_deg(pred_bone, gt_bone)
    return {
        "local_err_deg": local_err,
        "pred_joint_pos": pred_joint_pos,
        "gt_joint_pos": gt_joint_pos,
        "pred_global": pred_global,
        "gt_global": gt_global,
        "pred_bone": pred_bone,
        "gt_bone": gt_bone,
        "pred_imu": pred_imu,
        "sensor_ori_err_deg": sensor_ori_err,
        "sensor_bone_global_err_deg": sensor_bone_global_err,
        "total_pose_error_deg": local_err.mean(),
        "root_global_error_deg": local_err[..., 0].mean(),
        "body_joint_error_deg": local_err[..., 1:].mean(),
    }


@dataclass
class SequenceCache:
    name: str
    path: str
    gt_pose: torch.Tensor
    target_ori: torch.Tensor
    acc: torch.Tensor
    features: torch.Tensor

    @property
    def num_frames(self):
        return int(self.gt_pose.shape[0])


@dataclass
class WindowSpec:
    seq_idx: int
    start: int
    end: int


class WindowDataset(Dataset):
    def __init__(self, sequences, windows):
        self.sequences = sequences
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        spec = self.windows[idx]
        seq = self.sequences[spec.seq_idx]
        sl = slice(spec.start, spec.end)
        return {
            "features": seq.features[sl],
            "gt_pose": seq.gt_pose[sl],
            "target_ori": seq.target_ori[sl],
            "target_acc": seq.acc[sl],
            "seq_name": seq.name,
            "start": spec.start,
            "end": spec.end,
        }


def load_sequence_cache(path):
    with Path(path).open("rb") as f:
        data = pickle.load(f, encoding="latin1")
    gt_pose = torch.as_tensor(data["gt"], dtype=torch.float32).reshape(-1, 24, 3)
    target_ori = torch.as_tensor(data["ori"], dtype=torch.float32)
    acc = torch.as_tensor(data["acc"], dtype=torch.float32)
    n = min(gt_pose.shape[0], target_ori.shape[0], acc.shape[0])
    gt_pose = gt_pose[:n].contiguous()
    target_ori = target_ori[:n].contiguous()
    acc = acc[:n].contiguous()
    features = build_raw_imu_features(acc, target_ori).contiguous()
    return SequenceCache(
        name=Path(path).stem,
        path=str(path),
        gt_pose=gt_pose,
        target_ori=target_ori,
        acc=acc,
        features=features,
    )


def split_sequences(sequence_names, val_ratio, seed):
    names = list(sequence_names)
    rng = random.Random(seed)
    rng.shuffle(names)
    val_count = max(1, int(round(len(names) * val_ratio)))
    val_names = set(names[:val_count])
    train = [name for name in sequence_names if name not in val_names]
    val = [name for name in sequence_names if name in val_names]
    return train, val


def build_windows(sequences, sequence_names, window_len, stride):
    windows = []
    name_to_idx = {seq.name: i for i, seq in enumerate(sequences)}
    for name in sequence_names:
        seq_idx = name_to_idx[name]
        seq = sequences[seq_idx]
        if seq.num_frames < window_len:
            continue
        starts = list(range(0, seq.num_frames - window_len + 1, stride))
        last_start = seq.num_frames - window_len
        if not starts or starts[-1] != last_start:
            starts.append(last_start)
        for start in starts:
            windows.append(WindowSpec(seq_idx=seq_idx, start=start, end=start + window_len))
    return windows


def collate_batch(batch):
    return {
        "features": torch.stack([item["features"] for item in batch], dim=0),
        "gt_pose": torch.stack([item["gt_pose"] for item in batch], dim=0),
        "target_ori": torch.stack([item["target_ori"] for item in batch], dim=0),
        "target_acc": torch.stack([item["target_acc"] for item in batch], dim=0),
        "seq_name": [item["seq_name"] for item in batch],
        "start": torch.as_tensor([item["start"] for item in batch], dtype=torch.long),
        "end": torch.as_tensor([item["end"] for item in batch], dtype=torch.long),
    }


def normalize_sequences(sequences, train_sequence_names):
    train_feats = torch.cat([seq.features for seq in sequences if seq.name in train_sequence_names], dim=0)
    mean = train_feats.mean(dim=0, keepdim=True)
    std = train_feats.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5)
    for seq in sequences:
        seq.features = (seq.features - mean) / std
    return {"mean": mean.detach().cpu(), "std": std.detach().cpu()}


def parse_combo_prior_groups(group_spec):
    if not group_spec:
        return list(DEFAULT_COMBO_PRIOR_GROUPS)
    groups = [item.strip() for item in group_spec.split(",") if item.strip()]
    unknown = [name for name in groups if name not in COMBO_PRIOR_GROUPS]
    if unknown:
        raise KeyError(f"Unknown combo prior groups: {unknown}. Available: {sorted(COMBO_PRIOR_GROUPS)}")
    return groups


def build_combo_prior_group_ids(group_names):
    name_to_idx = {name: idx for idx, name in enumerate(SMPL_JOINT_NAMES)}
    group_joint_ids = {}
    for group_name in group_names:
        joint_ids = []
        for joint_name in COMBO_PRIOR_GROUPS[group_name]:
            if joint_name not in name_to_idx:
                raise KeyError(f"Joint '{joint_name}' required by combo prior group '{group_name}' not found")
            joint_ids.append(name_to_idx[joint_name])
        group_joint_ids[group_name] = joint_ids
    return group_joint_ids


def fit_combo_prior_stats(sequences, sequence_names, group_names, reg=1e-3):
    selected_names = set(sequence_names)
    selected_sequences = [seq for seq in sequences if seq.name in selected_names]
    if not selected_sequences:
        raise ValueError("No sequences selected for combo prior fitting")

    group_joint_ids = build_combo_prior_group_ids(group_names)
    stats = {
        "reg": float(reg),
        "group_names": list(group_names),
        "source_sequences": [seq.name for seq in selected_sequences],
        "groups": {},
    }

    for group_name in group_names:
        joint_ids = group_joint_ids[group_name]
        dim = 3 * len(joint_ids)
        stats["groups"][group_name] = {
            "joint_names": list(COMBO_PRIOR_GROUPS[group_name]),
            "joint_ids": list(joint_ids),
            "dim": int(dim),
            "count": 0,
            "sum": torch.zeros(dim, dtype=torch.float64),
            "outer": torch.zeros(dim, dim, dtype=torch.float64),
        }

    for seq_idx, seq in enumerate(selected_sequences, start=1):
        pose = seq.gt_pose.to(dtype=torch.float64)
        for group_name in group_names:
            group = stats["groups"][group_name]
            ids = torch.as_tensor(group["joint_ids"], dtype=torch.long)
            vec = pose.index_select(1, ids).reshape(pose.shape[0], -1)
            group["sum"] += vec.sum(dim=0)
            group["outer"] += vec.transpose(0, 1) @ vec
            group["count"] += int(vec.shape[0])
        if seq_idx == 1 or seq_idx % 10 == 0 or seq_idx == len(selected_sequences):
            print(f"combo_prior_stats: scanned {seq_idx}/{len(selected_sequences)} sequences")

    for group_name in group_names:
        group = stats["groups"][group_name]
        count = max(1, int(group["count"]))
        mean = group["sum"] / float(count)
        cov = (group["outer"] - float(count) * mean[:, None] @ mean[None, :]) / float(max(1, count - 1))
        cov = 0.5 * (cov + cov.transpose(0, 1))
        cov = cov + float(reg) * torch.eye(cov.shape[0], dtype=cov.dtype)
        precision = torch.linalg.inv(cov)
        group["mean"] = mean.to(dtype=torch.float32)
        group["cov"] = cov.to(dtype=torch.float32)
        group["precision"] = precision.to(dtype=torch.float32)
        group["count"] = int(count)
        group.pop("sum")
        group.pop("outer")
    return stats


class ComboPosePrior(nn.Module):
    def __init__(self, stats):
        super().__init__()
        self.group_names = list(stats["group_names"])
        for group_name in self.group_names:
            group = stats["groups"][group_name]
            self.register_buffer(f"{group_name}_joint_ids", torch.as_tensor(group["joint_ids"], dtype=torch.long))
            self.register_buffer(f"{group_name}_mean", torch.as_tensor(group["mean"], dtype=torch.float32))
            self.register_buffer(f"{group_name}_precision", torch.as_tensor(group["precision"], dtype=torch.float32))

    def forward(self, pose_axis_angle):
        flat = pose_axis_angle.reshape(-1, 24, 3)
        total = flat.new_tensor(0.0)
        per_group = {}
        for group_name in self.group_names:
            joint_ids = getattr(self, f"{group_name}_joint_ids")
            mean = getattr(self, f"{group_name}_mean")
            precision = getattr(self, f"{group_name}_precision")
            vec = flat.index_select(1, joint_ids).reshape(flat.shape[0], -1)
            diff = vec - mean
            quad = torch.einsum("bi,ij,bj->b", diff, precision, diff)
            group_loss = 0.5 * quad.mean() / float(diff.shape[-1])
            per_group[group_name] = group_loss
            total = total + group_loss
        return total / float(max(1, len(self.group_names))), per_group


def aggregate_scalar(total, count, value, weight):
    total += float(value) * float(weight)
    count += float(weight)
    return total, count


def acc_lambda_for_epoch(epoch_1based, lambda_acc, zero_epochs, warmup_epochs):
    if lambda_acc <= 0:
        return 0.0
    if epoch_1based <= zero_epochs:
        return 0.0
    if warmup_epochs <= 0:
        return float(lambda_acc)
    progress = min(1.0, float(epoch_1based - zero_epochs) / float(warmup_epochs))
    return float(lambda_acc) * progress


def metric_rows_from_batch(metrics, batch_size, seq_names=None, starts=None, ends=None, loss_total=None, loss_ori=None, limit_loss=None, limit_violation=None, combo_prior_loss=None, pose_grad=None, first_grad=None, last_grad=None):
    rows = []
    for b in range(batch_size):
        row = {}
        if seq_names is not None:
            row["sequence"] = seq_names[b]
        if starts is not None:
            row["window_start"] = int(starts[b])
        if ends is not None:
            row["window_end"] = int(ends[b])
        if loss_total is not None:
            row["loss_total"] = float(loss_total)
        if loss_ori is not None:
            row["loss_ori_deg"] = float(loss_ori)
        if limit_loss is not None:
            row["joint_limit_loss"] = float(limit_loss)
        if limit_violation is not None:
            row["joint_limit_max_violation_rad"] = float(limit_violation)
        if combo_prior_loss is not None:
            row["combo_prior_loss"] = float(combo_prior_loss)
        if pose_grad is not None:
            row["pred_pose_grad_norm"] = float(pose_grad)
        if first_grad is not None:
            row["first_layer_grad_norm"] = float(first_grad)
        if last_grad is not None:
            row["last_layer_grad_norm"] = float(last_grad)
        row["total_pose_error_deg"] = float(metrics["total_pose_error_deg"])
        row["root_global_error_deg"] = float(metrics["root_global_error_deg"])
        row["body_joint_error_deg"] = float(metrics["body_joint_error_deg"])
        row["sensor_ori_error_mean_deg"] = float(metrics["sensor_ori_err_deg"].mean())
        row["sensor_bone_global_error_mean_deg"] = float(metrics["sensor_bone_global_err_deg"].mean())
        for name, jid in zip(RIGHT_ARM_JOINTS, RIGHT_ARM_IDS):
            row[f"{name}_local_error_deg"] = float(metrics["local_err_deg"][..., jid].mean())
        for sid, sensor in enumerate(SENSORS):
            row[f"{sensor}_imu_ori_error_deg"] = float(metrics["sensor_ori_err_deg"][..., sid].mean())
            row[f"{sensor}_bone_global_error_deg"] = float(metrics["sensor_bone_global_err_deg"][..., sid].mean())
        rows.append(row)
    return rows


def step_epoch(
    model,
    loader,
    device,
    c_s,
    lower,
    upper,
    optimizer=None,
    grad_clip=1.0,
    combo_prior=None,
    combo_prior_weight=0.0,
    lambda_acc=0.0,
    fps=60.0,
    acc_clip=20.0,
    acc_huber_delta=1.0,
):
    train = optimizer is not None
    if train:
        model.train()
    else:
        model.eval()

    totals = defaultdict(float)
    counts = defaultdict(float)
    batch_rows = []
    first_params = list(model.input_proj.parameters())
    last_params = list(model.head.parameters())

    for batch in loader:
        x = batch["features"].to(device)
        gt_pose = batch["gt_pose"].to(device)
        target_ori = batch["target_ori"].to(device)
        target_acc = batch["target_acc"].to(device)
        batch_size = x.shape[0]

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            pred_pose = model(x)
            pred_pose.retain_grad() if train else None
            metrics = compute_metrics(pred_pose, gt_pose, target_ori, c_s)
            loss_ori = geodesic_rad(metrics["pred_imu"], target_ori).mean()
            limit_loss, limit_violation = joint_limit_loss_frames(pred_pose, lower, upper)
            combo_loss = None
            if combo_prior is not None and combo_prior_weight != 0.0:
                combo_loss, _ = combo_prior(pred_pose)
            idx = torch.as_tensor(SENSOR_JOINT_IDS, device=pred_pose.device)
            pred_acc = second_difference_mid(metrics["pred_joint_pos"].index_select(-2, idx), fps=fps)
            target_acc_mid = target_acc[:, 1:-1]
            acc_loss = robust_clipped_huber(pred_acc - target_acc_mid, clip=acc_clip, delta=acc_huber_delta)
            acc_row = acc_metrics(pred_acc.detach(), target_acc_mid.detach())
            loss = loss_ori + model.limit_lambda * limit_loss
            if combo_loss is not None:
                loss = loss + combo_prior_weight * combo_loss
            if lambda_acc != 0.0:
                loss = loss + lambda_acc * acc_loss

            if train:
                loss.backward()
                pose_grad = 0.0 if pred_pose.grad is None else float(pred_pose.grad.detach().norm())
                first_grad = grad_norm(first_params)
                last_grad = grad_norm(last_params)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            else:
                pose_grad = 0.0
                first_grad = 0.0
                last_grad = 0.0

        totals["loss_total"], counts["loss_total"] = aggregate_scalar(totals["loss_total"], counts["loss_total"], loss.detach().mean().item(), batch_size)
        totals["loss_ori_deg"], counts["loss_ori_deg"] = aggregate_scalar(
            totals["loss_ori_deg"], counts["loss_ori_deg"], torch.rad2deg(loss_ori.detach()).item(), batch_size
        )
        totals["joint_limit_loss"], counts["joint_limit_loss"] = aggregate_scalar(
            totals["joint_limit_loss"], counts["joint_limit_loss"], limit_loss.detach().item(), batch_size
        )
        totals["joint_limit_max_violation_rad"], counts["joint_limit_max_violation_rad"] = aggregate_scalar(
            totals["joint_limit_max_violation_rad"], counts["joint_limit_max_violation_rad"], limit_violation.detach().item(), batch_size
        )
        if combo_loss is not None:
            totals["combo_prior_loss"], counts["combo_prior_loss"] = aggregate_scalar(
                totals["combo_prior_loss"], counts["combo_prior_loss"], combo_loss.detach().item(), batch_size
            )
        totals["lambda_acc"], counts["lambda_acc"] = aggregate_scalar(totals["lambda_acc"], counts["lambda_acc"], lambda_acc, batch_size)
        totals["acc_loss"], counts["acc_loss"] = aggregate_scalar(totals["acc_loss"], counts["acc_loss"], acc_loss.detach().item(), batch_size)
        for key, value in acc_row.items():
            totals[key], counts[key] = aggregate_scalar(totals[key], counts[key], value, batch_size)
        totals["total_pose_error_deg"], counts["total_pose_error_deg"] = aggregate_scalar(
            totals["total_pose_error_deg"], counts["total_pose_error_deg"], metrics["total_pose_error_deg"].detach().item(), batch_size
        )
        totals["root_global_error_deg"], counts["root_global_error_deg"] = aggregate_scalar(
            totals["root_global_error_deg"], counts["root_global_error_deg"], metrics["root_global_error_deg"].detach().item(), batch_size
        )
        totals["body_joint_error_deg"], counts["body_joint_error_deg"] = aggregate_scalar(
            totals["body_joint_error_deg"], counts["body_joint_error_deg"], metrics["body_joint_error_deg"].detach().item(), batch_size
        )
        totals["sensor_ori_error_mean_deg"], counts["sensor_ori_error_mean_deg"] = aggregate_scalar(
            totals["sensor_ori_error_mean_deg"], counts["sensor_ori_error_mean_deg"], metrics["sensor_ori_err_deg"].mean().detach().item(), batch_size
        )
        totals["sensor_bone_global_error_mean_deg"], counts["sensor_bone_global_error_mean_deg"] = aggregate_scalar(
            totals["sensor_bone_global_error_mean_deg"],
            counts["sensor_bone_global_error_mean_deg"],
            metrics["sensor_bone_global_err_deg"].mean().detach().item(),
            batch_size,
        )
        totals["pred_pose_grad_norm"], counts["pred_pose_grad_norm"] = aggregate_scalar(totals["pred_pose_grad_norm"], counts["pred_pose_grad_norm"], pose_grad, batch_size)
        totals["first_layer_grad_norm"], counts["first_layer_grad_norm"] = aggregate_scalar(totals["first_layer_grad_norm"], counts["first_layer_grad_norm"], first_grad, batch_size)
        totals["last_layer_grad_norm"], counts["last_layer_grad_norm"] = aggregate_scalar(totals["last_layer_grad_norm"], counts["last_layer_grad_norm"], last_grad, batch_size)

        for name, jid in zip(RIGHT_ARM_JOINTS, RIGHT_ARM_IDS):
            key = f"{name}_local_error_deg"
            totals[key], counts[key] = aggregate_scalar(totals[key], counts[key], metrics["local_err_deg"][..., jid].mean().detach().item(), batch_size)
        for sid, sensor in enumerate(SENSORS):
            key_ori = f"{sensor}_imu_ori_error_deg"
            key_bone = f"{sensor}_bone_global_error_deg"
            totals[key_ori], counts[key_ori] = aggregate_scalar(totals[key_ori], counts[key_ori], metrics["sensor_ori_err_deg"][..., sid].mean().detach().item(), batch_size)
            totals[key_bone], counts[key_bone] = aggregate_scalar(
                totals[key_bone], counts[key_bone], metrics["sensor_bone_global_err_deg"][..., sid].mean().detach().item(), batch_size
            )

    row = {key: (totals[key] / counts[key] if counts[key] else float("nan")) for key in totals.keys()}
    return row


def evaluate_windows(
    model,
    loader,
    device,
    c_s,
    lower,
    upper,
    combo_prior=None,
    combo_prior_weight=0.0,
    lambda_acc=0.0,
    fps=60.0,
    acc_clip=20.0,
    acc_huber_delta=1.0,
):
    model.eval()
    rows = []
    totals = defaultdict(float)
    counts = defaultdict(float)
    with torch.no_grad():
        for batch in loader:
            x = batch["features"].to(device)
            gt_pose = batch["gt_pose"].to(device)
            target_ori = batch["target_ori"].to(device)
            target_acc = batch["target_acc"].to(device)
            pred_pose = model(x)
            metrics = compute_metrics(pred_pose, gt_pose, target_ori, c_s)
            limit_loss, limit_violation = joint_limit_loss_frames(pred_pose, lower, upper)
            combo_loss = None
            if combo_prior is not None and combo_prior_weight != 0.0:
                combo_loss, _ = combo_prior(pred_pose)
            idx = torch.as_tensor(SENSOR_JOINT_IDS, device=pred_pose.device)
            pred_acc = second_difference_mid(metrics["pred_joint_pos"].index_select(-2, idx), fps=fps)
            target_acc_mid = target_acc[:, 1:-1]
            acc_loss = robust_clipped_huber(pred_acc - target_acc_mid, clip=acc_clip, delta=acc_huber_delta)
            acc_row = acc_metrics(pred_acc, target_acc_mid)
            batch_size = x.shape[0]
            for i in range(batch_size):
                window_combo_loss = None
                if combo_prior is not None and combo_prior_weight != 0.0:
                    window_combo_loss, _ = combo_prior(pred_pose[i : i + 1])
                window_acc_loss = robust_clipped_huber(
                    pred_acc[i : i + 1] - target_acc_mid[i : i + 1],
                    clip=acc_clip,
                    delta=acc_huber_delta,
                )
                window_acc_row = acc_metrics(pred_acc[i : i + 1], target_acc_mid[i : i + 1])
                loss_total = geodesic_rad(metrics["pred_imu"][i : i + 1], target_ori[i : i + 1]).mean() + model.limit_lambda * limit_loss
                if window_combo_loss is not None:
                    loss_total = loss_total + combo_prior_weight * window_combo_loss
                if lambda_acc != 0.0:
                    loss_total = loss_total + lambda_acc * window_acc_loss
                row = {
                    "sequence": batch["seq_name"][i],
                    "window_start": int(batch["start"][i]),
                    "window_end": int(batch["end"][i]),
                    "window_index": len(rows),
                    "loss_total": float(loss_total.detach().item()),
                    "loss_ori_deg": float(torch.rad2deg(geodesic_rad(metrics["pred_imu"][i : i + 1], target_ori[i : i + 1]).mean()).detach().item()),
                    "joint_limit_loss": float(limit_loss.detach().item()),
                    "joint_limit_max_violation_rad": float(limit_violation.detach().item()),
                    "combo_prior_loss": float(window_combo_loss.detach().item()) if window_combo_loss is not None else 0.0,
                    "lambda_acc": float(lambda_acc),
                    "acc_loss": float(window_acc_loss.detach().item()),
                    "acc_mae": window_acc_row["acc_mae"],
                    "acc_rmse": window_acc_row["acc_rmse"],
                    "acc_max_abs": window_acc_row["acc_max_abs"],
                    "total_pose_error_deg": float(metrics["local_err_deg"][i].mean().detach().item()),
                    "root_global_error_deg": float(metrics["local_err_deg"][i, :, 0].mean().detach().item()),
                    "body_joint_error_deg": float(metrics["local_err_deg"][i, :, 1:].mean().detach().item()),
                    "sensor_ori_error_mean_deg": float(metrics["sensor_ori_err_deg"][i].mean().detach().item()),
                    "sensor_bone_global_error_mean_deg": float(metrics["sensor_bone_global_err_deg"][i].mean().detach().item()),
                }
                for name, jid in zip(RIGHT_ARM_JOINTS, RIGHT_ARM_IDS):
                    row[f"{name}_local_error_deg"] = float(metrics["local_err_deg"][i, :, jid].mean().detach().item())
                for sid, sensor in enumerate(SENSORS):
                    row[f"{sensor}_imu_ori_error_deg"] = float(metrics["sensor_ori_err_deg"][i, :, sid].mean().detach().item())
                    row[f"{sensor}_bone_global_error_deg"] = float(metrics["sensor_bone_global_err_deg"][i, :, sid].mean().detach().item())
                rows.append(row)

            totals["total_pose_error_deg"], counts["total_pose_error_deg"] = aggregate_scalar(
                totals["total_pose_error_deg"], counts["total_pose_error_deg"], metrics["local_err_deg"].mean().detach().item(), batch_size
            )
            totals["root_global_error_deg"], counts["root_global_error_deg"] = aggregate_scalar(
                totals["root_global_error_deg"], counts["root_global_error_deg"], metrics["local_err_deg"][..., 0].mean().detach().item(), batch_size
            )
            totals["body_joint_error_deg"], counts["body_joint_error_deg"] = aggregate_scalar(
                totals["body_joint_error_deg"], counts["body_joint_error_deg"], metrics["local_err_deg"][..., 1:].mean().detach().item(), batch_size
            )
            totals["sensor_ori_error_mean_deg"], counts["sensor_ori_error_mean_deg"] = aggregate_scalar(
                totals["sensor_ori_error_mean_deg"], counts["sensor_ori_error_mean_deg"], metrics["sensor_ori_err_deg"].mean().detach().item(), batch_size
            )
            totals["sensor_bone_global_error_mean_deg"], counts["sensor_bone_global_error_mean_deg"] = aggregate_scalar(
                totals["sensor_bone_global_error_mean_deg"],
                counts["sensor_bone_global_error_mean_deg"],
                metrics["sensor_bone_global_err_deg"].mean().detach().item(),
                batch_size,
            )
            totals["joint_limit_loss"], counts["joint_limit_loss"] = aggregate_scalar(
                totals["joint_limit_loss"], counts["joint_limit_loss"], limit_loss.detach().item(), batch_size
            )
            totals["joint_limit_max_violation_rad"], counts["joint_limit_max_violation_rad"] = aggregate_scalar(
                totals["joint_limit_max_violation_rad"], counts["joint_limit_max_violation_rad"], limit_violation.detach().item(), batch_size
            )
            if combo_loss is not None:
                totals["combo_prior_loss"], counts["combo_prior_loss"] = aggregate_scalar(
                    totals["combo_prior_loss"], counts["combo_prior_loss"], combo_loss.detach().item(), batch_size
                )
            totals["lambda_acc"], counts["lambda_acc"] = aggregate_scalar(totals["lambda_acc"], counts["lambda_acc"], lambda_acc, batch_size)
            totals["acc_loss"], counts["acc_loss"] = aggregate_scalar(totals["acc_loss"], counts["acc_loss"], acc_loss.detach().item(), batch_size)
            for key, value in acc_row.items():
                totals[key], counts[key] = aggregate_scalar(totals[key], counts[key], value, batch_size)
            for name, jid in zip(RIGHT_ARM_JOINTS, RIGHT_ARM_IDS):
                key = f"{name}_local_error_deg"
                totals[key], counts[key] = aggregate_scalar(totals[key], counts[key], metrics["local_err_deg"][..., jid].mean().detach().item(), batch_size)
            for sid, sensor in enumerate(SENSORS):
                key_ori = f"{sensor}_imu_ori_error_deg"
                key_bone = f"{sensor}_bone_global_error_deg"
                totals[key_ori], counts[key_ori] = aggregate_scalar(totals[key_ori], counts[key_ori], metrics["sensor_ori_err_deg"][..., sid].mean().detach().item(), batch_size)
                totals[key_bone], counts[key_bone] = aggregate_scalar(
                    totals[key_bone], counts[key_bone], metrics["sensor_bone_global_err_deg"][..., sid].mean().detach().item(), batch_size
                )

    summary = {key: (totals[key] / counts[key] if counts[key] else float("nan")) for key in totals.keys()}
    return summary, rows


def aggregate_sequence_rows(window_rows):
    by_seq = defaultdict(list)
    for row in window_rows:
        by_seq[row["sequence"]].append(row)
    seq_rows = []
    for seq_name, rows in sorted(by_seq.items()):
        out = {
            "sequence": seq_name,
            "num_windows": len(rows),
            "mean_total_pose_error_deg": sum(r["total_pose_error_deg"] for r in rows) / len(rows),
            "mean_body_joint_error_deg": sum(r["body_joint_error_deg"] for r in rows) / len(rows),
            "mean_root_global_error_deg": sum(r["root_global_error_deg"] for r in rows) / len(rows),
            "mean_sensor_ori_error_deg": sum(r["sensor_ori_error_mean_deg"] for r in rows) / len(rows),
            "mean_sensor_bone_global_error_deg": sum(r["sensor_bone_global_error_mean_deg"] for r in rows) / len(rows),
            "mean_acc_mae": sum(r.get("acc_mae", 0.0) for r in rows) / len(rows),
            "mean_acc_rmse": sum(r.get("acc_rmse", 0.0) for r in rows) / len(rows),
        }
        for name in RIGHT_ARM_JOINTS:
            out[f"mean_{name}_local_error_deg"] = sum(r[f"{name}_local_error_deg"] for r in rows) / len(rows)
        seq_rows.append(out)
    return seq_rows


def save_plots(out_dir, epoch_rows, val_rows):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return [f"matplotlib_unavailable: {exc}"]

    paths = []
    epochs = [r["epoch"] for r in epoch_rows]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(epochs, [r["train_total_pose_error_deg"] for r in epoch_rows], label="train pose")
    ax.plot(epochs, [r["val_total_pose_error_deg"] for r in epoch_rows], label="val pose")
    ax.plot(epochs, [r["train_sensor_ori_error_mean_deg"] for r in epoch_rows], label="train ori")
    ax.plot(epochs, [r["val_sensor_ori_error_mean_deg"] for r in epoch_rows], label="val ori")
    ax.set_xlabel("epoch")
    ax.set_ylabel("deg")
    ax.set_title("Full-dataset orientation-only training curves")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "train_val_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))

    if "train_acc_mae" in epoch_rows[-1] and "val_acc_mae" in epoch_rows[-1]:
        fig, ax1 = plt.subplots(figsize=(12, 4))
        ax1.plot(epochs, [r["train_acc_mae"] for r in epoch_rows], label="train acc MAE")
        ax1.plot(epochs, [r["val_acc_mae"] for r in epoch_rows], label="val acc MAE")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("m/s^2")
        ax1.grid(True, alpha=0.3)
        ax2 = ax1.twinx()
        ax2.plot(epochs, [r.get("lambda_acc", 0.0) for r in epoch_rows], color="black", linestyle="--", label="lambda_acc")
        ax2.set_ylabel("lambda_acc")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
        ax1.set_title("Acceleration curriculum")
        fig.tight_layout()
        path = out_dir / "acc_curriculum_curves.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(str(path))

    fig, ax = plt.subplots(figsize=(12, 4))
    for name in RIGHT_ARM_JOINTS:
        ax.plot(epochs, [r[f"val_{name}_local_error_deg"] for r in epoch_rows], label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("deg")
    ax.set_title("Validation right-arm local error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "val_right_arm_local_error_over_time.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))

    if val_rows:
        fig, ax = plt.subplots(figsize=(12, 4))
        seq_rows = aggregate_sequence_rows(val_rows)
        names = [row["sequence"] for row in seq_rows]
        vals = [row["mean_total_pose_error_deg"] for row in seq_rows]
        ax.bar(range(len(names)), vals)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=65, ha="right")
        ax.set_ylabel("deg")
        ax.set_title("Final validation sequence pose error")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / "final_val_sequence_pose_error.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(str(path))

    return paths


def main():
    parser = argparse.ArgumentParser(description="Full-dataset TTC orientation-only training, no overfit.")
    parser.add_argument("--dataset_dir", default="/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis")
    parser.add_argument("--c_s_pt", default="configs/constants/dip_sparse6_c_s.json")
    parser.add_argument("--joint_limits_csv", default="configs/constants/joint_angle_limits.csv")
    parser.add_argument("--window_len", type=int, default=WINDOW_TRAIN_DEFAULT)
    parser.add_argument("--stride", type=int, default=WINDOW_STRIDE_DEFAULT)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--lambda_limit", type=float, default=0.05)
    parser.add_argument("--combo_prior_weight", type=float, default=0.0)
    parser.add_argument("--combo_prior_reg", type=float, default=1e-3)
    parser.add_argument("--combo_prior_groups", default="right_upper,left_upper,right_lower,left_lower,spine")
    parser.add_argument("--combo_prior_fit_split", choices=["train", "all"], default="train")
    parser.add_argument("--lambda_acc", type=float, default=0.0)
    parser.add_argument("--acc_zero_epochs", type=int, default=2)
    parser.add_argument("--acc_warmup_epochs", type=int, default=4)
    parser.add_argument("--acc_clip", type=float, default=20.0)
    parser.add_argument("--acc_huber_delta", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--print_every", type=int, default=1)
    parser.add_argument("--config_name", default="zero_maxabs_hinge_maxabs_off1")
    parser.add_argument("--center_mode", default="zero_maxabs")
    parser.add_argument("--hinge", action="store_true", default=True)
    parser.add_argument("--no_hinge", dest="hinge", action="store_false")
    parser.add_argument("--hinge_axis_mode", default="maxabs")
    parser.add_argument("--offaxis_deg", type=float, default=1.0)
    parser.add_argument("--tight_wrist_ankle_scale", type=float, default=0.5)
    parser.add_argument("--range_scale", type=float, default=0.5)
    parser.add_argument("--out_dir", default="outputs/orientation_only_full_dataset_1024w")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    pkl_paths = sorted(Path(args.dataset_dir).glob("*.pkl"))
    if not pkl_paths:
        raise FileNotFoundError(f"No TotalCapture DIP pkls found in {args.dataset_dir}")

    sequences = [load_sequence_cache(path) for path in pkl_paths]
    train_names, val_names = split_sequences([seq.name for seq in sequences], args.val_ratio, args.seed)
    normalizer = normalize_sequences(sequences, train_names)
    torch.save(normalizer, out_dir / "imu_feature_normalizer.pt")

    combo_prior = None
    combo_prior_stats = None
    combo_prior_groups = parse_combo_prior_groups(args.combo_prior_groups)
    combo_prior_fit_names = train_names if args.combo_prior_fit_split == "train" else [seq.name for seq in sequences]
    if args.combo_prior_weight != 0.0:
        combo_prior_stats = fit_combo_prior_stats(
            sequences,
            combo_prior_fit_names,
            combo_prior_groups,
            reg=args.combo_prior_reg,
        )
        combo_prior = ComboPosePrior(combo_prior_stats).to(device)
        torch.save(combo_prior_stats, out_dir / "combo_prior_stats.pt")
        print(
            "combo_prior: enabled",
            f"weight={args.combo_prior_weight}",
            f"reg={args.combo_prior_reg}",
            f"fit_split={args.combo_prior_fit_split}",
            f"groups={combo_prior_groups}",
        )
    else:
        print("combo_prior: disabled")

    train_windows = build_windows(sequences, train_names, args.window_len, args.stride)
    val_windows = build_windows(sequences, val_names, args.window_len, args.stride)
    full_windows = build_windows(sequences, [seq.name for seq in sequences], args.window_len, args.stride)

    train_ds = WindowDataset(sequences, train_windows)
    val_ds = WindowDataset(sequences, val_windows)
    full_ds = WindowDataset(sequences, full_windows)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=collate_batch)
    full_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=collate_batch)

    c_s = load_fixed_c_s(args.c_s_pt, device)
    base_lower, base_upper = load_joint_limits_csv(args.joint_limits_csv, device)
    cfg = SweepConfig(
        name=args.config_name,
        center_mode=args.center_mode,
        hinge=args.hinge,
        hinge_axis_mode=args.hinge_axis_mode,
        offaxis_deg=args.offaxis_deg,
        tight_wrist_ankle_scale=args.tight_wrist_ankle_scale,
        lambda_limit=args.lambda_limit,
        range_scale=args.range_scale,
    )
    variant_lower, variant_upper, axis_rows = make_variant_limits(base_lower, base_upper, cfg)
    center, scale = center_and_scale(variant_lower, variant_upper, cfg.center_mode, cfg.range_scale)

    model = BoundedIMUViT(
        seq_len=args.window_len,
        input_dim=train_ds[0]["features"].shape[-1],
        center=center,
        scale=scale,
        d_model=args.d_model,
        depth=args.depth,
        nhead=args.nhead,
        dropout=args.dropout,
    ).to(device)
    model.limit_lambda = args.lambda_limit

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    first_params = list(model.input_proj.parameters())
    last_params = list(model.head.parameters())

    write_csv(out_dir / "hinge_axis_config.csv", axis_rows)
    (out_dir / "split.json").write_text(json.dumps({"train_sequences": train_names, "val_sequences": val_names}, indent=2))

    epoch_rows = []
    best_val_pose = None
    best_val_pose_score = None
    best_state = None
    best_epoch = None

    for epoch in range(args.epochs):
        epoch_1based = epoch + 1
        lr = lr_for_epoch(epoch, args.epochs, args.lr, args.warmup_epochs)
        current_lambda_acc = acc_lambda_for_epoch(
            epoch_1based,
            args.lambda_acc,
            args.acc_zero_epochs,
            args.acc_warmup_epochs,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        train_row = step_epoch(
            model,
            train_loader,
            device,
            c_s,
            variant_lower,
            variant_upper,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
            combo_prior=combo_prior,
            combo_prior_weight=args.combo_prior_weight,
            lambda_acc=current_lambda_acc,
            fps=args.fps,
            acc_clip=args.acc_clip,
            acc_huber_delta=args.acc_huber_delta,
        )
        val_row = step_epoch(
            model,
            val_loader,
            device,
            c_s,
            variant_lower,
            variant_upper,
            optimizer=None,
            grad_clip=args.grad_clip,
            combo_prior=combo_prior,
            combo_prior_weight=args.combo_prior_weight,
            lambda_acc=current_lambda_acc,
            fps=args.fps,
            acc_clip=args.acc_clip,
            acc_huber_delta=args.acc_huber_delta,
        )

        row = {"epoch": epoch_1based, "lr": lr, "lambda_acc": current_lambda_acc}
        for prefix, stats in [("train", train_row), ("val", val_row)]:
            for key, value in stats.items():
                row[f"{prefix}_{key}"] = float(value)
        epoch_rows.append(row)

        if args.print_every and (epoch + 1) % args.print_every == 0:
            print(
                f"epoch={epoch_1based:03d} "
                f"lambda_acc={current_lambda_acc:.6g} "
                f"train_pose={row['train_total_pose_error_deg']:.2f} val_pose={row['val_total_pose_error_deg']:.2f} "
                f"train_ori={row['train_sensor_ori_error_mean_deg']:.2f} val_ori={row['val_sensor_ori_error_mean_deg']:.2f} "
                f"train_acc={row['train_acc_mae']:.2f} val_acc={row['val_acc_mae']:.2f} "
                f"val_rsho={row['val_right_shoulder_local_error_deg']:.2f} val_relb={row['val_right_elbow_local_error_deg']:.2f} "
                f"train_combo={row.get('train_combo_prior_loss', 0.0):.4f} val_combo={row.get('val_combo_prior_loss', 0.0):.4f}"
            )

        if best_val_pose_score is None or row["val_total_pose_error_deg"] < best_val_pose_score:
            best_val_pose_score = row["val_total_pose_error_deg"]
            best_epoch = epoch_1based
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_pose = row

    final_train_row = step_epoch(
        model,
        train_loader,
        device,
        c_s,
        variant_lower,
        variant_upper,
        optimizer=None,
        combo_prior=combo_prior,
        combo_prior_weight=args.combo_prior_weight,
        lambda_acc=args.lambda_acc,
        fps=args.fps,
        acc_clip=args.acc_clip,
        acc_huber_delta=args.acc_huber_delta,
    )
    final_val_row, final_val_window_rows = evaluate_windows(
        model,
        val_loader,
        device,
        c_s,
        variant_lower,
        variant_upper,
        combo_prior=combo_prior,
        combo_prior_weight=args.combo_prior_weight,
        lambda_acc=args.lambda_acc,
        fps=args.fps,
        acc_clip=args.acc_clip,
        acc_huber_delta=args.acc_huber_delta,
    )
    final_full_row, final_full_window_rows = evaluate_windows(
        model,
        full_loader,
        device,
        c_s,
        variant_lower,
        variant_upper,
        combo_prior=combo_prior,
        combo_prior_weight=args.combo_prior_weight,
        lambda_acc=args.lambda_acc,
        fps=args.fps,
        acc_clip=args.acc_clip,
        acc_huber_delta=args.acc_huber_delta,
    )
    full_sequence_rows = aggregate_sequence_rows(final_full_window_rows)

    write_csv(out_dir / "epoch_log.csv", epoch_rows)
    write_csv(out_dir / "val_window_metrics.csv", final_val_window_rows)
    write_csv(out_dir / "full_dataset_window_metrics.csv", final_full_window_rows)
    write_csv(out_dir / "full_dataset_sequence_metrics.csv", full_sequence_rows)

    final_metrics_tensor = {
        "local_err_deg": None,
    }

    torch.save(best_state, out_dir / "simple_vit_best_state.pt")
    torch.save(model.state_dict(), out_dir / "simple_vit_final_state.pt")
    torch.save({"mean": normalizer["mean"], "std": normalizer["std"], "window_len": args.window_len, "stride": args.stride}, out_dir / "imu_feature_normalizer.pt")

    # Save a representative best prediction for the first validation window batch if available.
    if val_windows:
        sample = val_ds[0]
        with torch.no_grad():
            pred_pose = model(sample["features"].unsqueeze(0).to(device)).squeeze(0).detach().cpu()
        torch.save(pred_pose, out_dir / "pred_pose_example.pt")
        torch.save(sample["gt_pose"], out_dir / "gt_pose_example.pt")

    train_plot_rows = []
    for row in epoch_rows:
        plot_row = {
            "epoch": row["epoch"],
            "train_total_pose_error_deg": row["train_total_pose_error_deg"],
            "val_total_pose_error_deg": row["val_total_pose_error_deg"],
            "train_sensor_ori_error_mean_deg": row["train_sensor_ori_error_mean_deg"],
            "val_sensor_ori_error_mean_deg": row["val_sensor_ori_error_mean_deg"],
            "train_acc_mae": row.get("train_acc_mae", float("nan")),
            "val_acc_mae": row.get("val_acc_mae", float("nan")),
            "lambda_acc": row.get("lambda_acc", 0.0),
        }
        for name in RIGHT_ARM_JOINTS:
            plot_row[f"val_{name}_local_error_deg"] = row[f"val_{name}_local_error_deg"]
        train_plot_rows.append(plot_row)
    plot_paths = save_plots(out_dir, train_plot_rows, final_val_window_rows)

    summary = {
        "script": "train_ttc_orientation_only_full_dataset.py",
        "dataset_dir": args.dataset_dir,
        "num_sequences": len(sequences),
        "train_sequences": train_names,
        "val_sequences": val_names,
        "window_len": args.window_len,
        "stride": args.stride,
        "num_train_windows": len(train_windows),
        "num_val_windows": len(val_windows),
        "num_full_windows": len(full_windows),
        "config": cfg.__dict__,
        "combo_prior": {
            "enabled": combo_prior is not None,
            "weight": args.combo_prior_weight,
            "reg": args.combo_prior_reg,
            "groups": combo_prior_groups,
            "fit_split": args.combo_prior_fit_split,
            "fit_sequences": combo_prior_fit_names if combo_prior is not None else [],
        },
        "acc_loss": {
            "enabled": args.lambda_acc > 0,
            "lambda_acc": args.lambda_acc,
            "zero_epochs": args.acc_zero_epochs,
            "warmup_epochs": args.acc_warmup_epochs,
            "fps": args.fps,
            "clip": args.acc_clip,
            "huber_delta": args.acc_huber_delta,
            "target": "DIP reference acceleration",
            "decoder": "SMPL FK joint-center second difference, no root translation, no sensor offset",
        },
        "best_epoch": best_epoch,
        "best_val_pose_error_deg": best_val_pose_score,
        "final_train": final_train_row,
        "final_val": final_val_row,
        "final_full_dataset": final_full_row,
        "plots": plot_paths,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    report_lines = [
        "# TTC Orientation-Only Full-Dataset Run",
        "",
        "This run trains a single label-free SimpleIMUViT on windows sampled from the full TotalCapture DIP dataset.",
        "The loss is the same orientation-only physical loss used in the single-window experiments, with the bounded joint-range configuration that worked best in the earlier sweep.",
        "",
        "## Setup",
        "",
        f"- dataset sequences: `{len(sequences)}`",
        f"- train sequences: `{len(train_names)}`",
        f"- val sequences: `{len(val_names)}`",
        f"- window length: `{args.window_len}`",
        f"- stride: `{args.stride}`",
        f"- train windows: `{len(train_windows)}`",
        f"- val windows: `{len(val_windows)}`",
        f"- full-dataset windows: `{len(full_windows)}`",
        f"- config: `{cfg.__dict__}`",
        f"- combo prior enabled: `{combo_prior is not None}`",
        f"- combo prior weight: `{args.combo_prior_weight}`",
        f"- combo prior fit split: `{args.combo_prior_fit_split}`",
        f"- combo prior groups: `{combo_prior_groups}`",
        f"- acceleration loss enabled: `{args.lambda_acc > 0}`",
        f"- lambda_acc target: `{args.lambda_acc}`",
        f"- acc zero epochs: `{args.acc_zero_epochs}`",
        f"- acc warmup epochs: `{args.acc_warmup_epochs}`",
        "",
        "## Final Metrics",
        "",
        "| split | pose deg | body deg | root deg | sensor ori deg | acc MAE | acc RMSE | combo loss | right shoulder | right elbow | right wrist |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| train | {final_train_row['total_pose_error_deg']:.4f} | {final_train_row['body_joint_error_deg']:.4f} | {final_train_row['root_global_error_deg']:.4f} | {final_train_row['sensor_ori_error_mean_deg']:.4f} | {final_train_row.get('acc_mae', 0.0):.4f} | {final_train_row.get('acc_rmse', 0.0):.4f} | {final_train_row.get('combo_prior_loss', 0.0):.4f} | {final_train_row['right_shoulder_local_error_deg']:.4f} | {final_train_row['right_elbow_local_error_deg']:.4f} | {final_train_row['right_wrist_local_error_deg']:.4f} |",
        f"| val | {final_val_row['total_pose_error_deg']:.4f} | {final_val_row['body_joint_error_deg']:.4f} | {final_val_row['root_global_error_deg']:.4f} | {final_val_row['sensor_ori_error_mean_deg']:.4f} | {final_val_row.get('acc_mae', 0.0):.4f} | {final_val_row.get('acc_rmse', 0.0):.4f} | {final_val_row.get('combo_prior_loss', 0.0):.4f} | {final_val_row['right_shoulder_local_error_deg']:.4f} | {final_val_row['right_elbow_local_error_deg']:.4f} | {final_val_row['right_wrist_local_error_deg']:.4f} |",
        f"| full | {final_full_row['total_pose_error_deg']:.4f} | {final_full_row['body_joint_error_deg']:.4f} | {final_full_row['root_global_error_deg']:.4f} | {final_full_row['sensor_ori_error_mean_deg']:.4f} | {final_full_row.get('acc_mae', 0.0):.4f} | {final_full_row.get('acc_rmse', 0.0):.4f} | {final_full_row.get('combo_prior_loss', 0.0):.4f} | {final_full_row['right_shoulder_local_error_deg']:.4f} | {final_full_row['right_elbow_local_error_deg']:.4f} | {final_full_row['right_wrist_local_error_deg']:.4f} |",
        "",
        "## Best Epoch",
        "",
        f"- best epoch by validation pose error: `{best_epoch}`",
        f"- best validation pose error: `{best_val_pose_score:.4f} deg`",
        "",
        "## Interpretation",
        "",
        "If validation pose error stays high while sensor orientation error is low, the model still finds sensor-equivalent poses and the ambiguity is not removed by simply training on more data.",
        "If validation pose error drops materially compared with the single-window overfit run, the full dataset is helping disambiguate the local chain decomposition.",
    ]
    (out_dir / "full_dataset_report.md").write_text("\n".join(report_lines))

    print("OUT_DIR", out_dir)
    print("BEST_EPOCH", best_epoch)
    print("BEST_VAL_POSE", best_val_pose_score)
    print("FINAL_TRAIN", final_train_row)
    print("FINAL_VAL", final_val_row)
    print("FINAL_FULL", final_full_row)
    print("PLOTS")
    for path in plot_paths:
        print(path)


if __name__ == "__main__":
    main()
