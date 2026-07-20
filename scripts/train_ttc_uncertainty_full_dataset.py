import argparse
import json
import math
import pickle
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from physics.rotations import axis_angle_to_matrix  # noqa: E402
from scripts.debug_ttc_no_acc_constraint_sweep import (  # noqa: E402
    RIGHT_ARM_IDS,
    RIGHT_ARM_JOINTS,
    SENSOR_JOINT_NAMES,
    SENSORS,
    SMPL_JOINT_NAMES,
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
from scripts.train_ttc_orientation_only_full_dataset import (  # noqa: E402
    ComboPosePrior,
    WindowDataset,
    WindowSpec,
    acc_metrics,
    acc_lambda_for_epoch,
    aggregate_sequence_rows,
    build_windows,
    collate_batch,
    compute_metrics,
    fit_combo_prior_stats,
    load_sequence_cache,
    normalize_sequences,
    parse_combo_prior_groups,
    robust_clipped_huber,
    second_difference_mid,
    split_sequences,
    smpl_fk_flat,
)


SENSOR_JOINT_IDS = [18, 19, 4, 5, 15, 0]
BODY_JOINT_IDS = list(range(1, 24))
SMPL_PARENTS_LOCAL = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
ANATOMICAL_CHAIN_PAIRS = [
    ("right_collar", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_hand"),
    ("left_collar", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_hand"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_foot"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_foot"),
    ("spine1", "spine2"),
    ("spine2", "spine3"),
    ("spine3", "neck"),
    ("neck", "head"),
]


SENSOR_OBJECT_PLACEMENT_SENSOR_NAMES = ["L_LowArm", "R_LowArm", "Pelvis"]
SENSOR_OBJECT_PLACEMENT_ANCHOR_NAMES = ["left_wrist", "right_wrist", "pelvis"]
SENSOR_OBJECT_PLACEMENT_ORI_ANCHOR_NAMES = ["left_elbow", "right_elbow", "pelvis"]
SENSOR_OBJECT_PLACEMENT_NUM = 3
_CUSTOM_SENSOR_OBJECT_CANDIDATES = None
_CUSTOM_SENSOR_OBJECT_ORI_CANDIDATES = None
_SENSOR_OBJECT_ASSIGNMENT_MODE = "auto"


def _sensor_name_from_token(token):
    token = str(token).strip()
    if token in SENSORS:
        return token
    lower = token.lower()
    if lower.startswith("sensor"):
        suffix = lower[len("sensor") :]
        if suffix.isdigit():
            idx = int(suffix)
            if 0 <= idx < len(SENSORS):
                return SENSORS[idx]
    raise ValueError(f"Unknown sensor {token!r}; use one of {SENSORS} or sensor0..sensor{len(SENSORS) - 1}.")


def _joint_id_from_token(token):
    token = str(token).strip()
    if token in SMPL_JOINT_NAMES:
        return SMPL_JOINT_NAMES.index(token)
    return int(token)


def _parse_sensor_candidate_spec(spec):
    if spec is None or str(spec).strip() == "":
        return None
    parsed = {}
    for chunk in str(spec).split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(f"Invalid candidate item {chunk!r}; expected sensor:candidate,candidate.")
        sensor_token, values = chunk.split(":", 1)
        sensor_name = _sensor_name_from_token(sensor_token)
        joint_ids = [_joint_id_from_token(value) for value in values.split(",") if value.strip()]
        if not joint_ids:
            raise ValueError(f"No candidates provided for {sensor_token!r}.")
        parsed[sensor_name] = joint_ids
    return parsed


def configure_sensor_object_candidates(position_spec="", orientation_spec=""):
    global _CUSTOM_SENSOR_OBJECT_CANDIDATES, _CUSTOM_SENSOR_OBJECT_ORI_CANDIDATES
    position = _parse_sensor_candidate_spec(position_spec)
    orientation = _parse_sensor_candidate_spec(orientation_spec)
    if position is None:
        _CUSTOM_SENSOR_OBJECT_CANDIDATES = None
        _CUSTOM_SENSOR_OBJECT_ORI_CANDIDATES = None
        return
    if orientation is None:
        orientation = {sensor: list(joints) for sensor, joints in position.items()}
    if set(position) != set(orientation):
        raise ValueError("Position and orientation candidate specs must contain the same sensors.")
    for sensor in position:
        if len(position[sensor]) != len(orientation[sensor]):
            raise ValueError(f"{sensor} has different position/orientation candidate counts.")
    _CUSTOM_SENSOR_OBJECT_CANDIDATES = position
    _CUSTOM_SENSOR_OBJECT_ORI_CANDIDATES = orientation


def configure_sensor_object_assignment_mode(mode="auto"):
    global _SENSOR_OBJECT_ASSIGNMENT_MODE
    if mode not in {"auto", "per_sensor", "sinkhorn"}:
        raise ValueError(f"Unknown assignment mode {mode!r}.")
    _SENSOR_OBJECT_ASSIGNMENT_MODE = mode


def _custom_sensor_object_candidates(kind="position"):
    if kind == "orientation":
        return _CUSTOM_SENSOR_OBJECT_ORI_CANDIDATES or {}
    return _CUSTOM_SENSOR_OBJECT_CANDIDATES or {}


def sensor_object_active_sensor_names(scope):
    if scope == "custom":
        return list((_CUSTOM_SENSOR_OBJECT_CANDIDATES or {}).keys())
    if scope == "hands_pelvis":
        return list(SENSOR_OBJECT_PLACEMENT_SENSOR_NAMES)
    return []


def sensor_object_active_sensor_ids(device=None, scope="hands_pelvis"):
    ids = [SENSORS.index(name) for name in sensor_object_active_sensor_names(scope)]
    return torch.as_tensor(ids, dtype=torch.long, device=device)


def sensor_object_max_candidates(scope):
    if scope == "custom":
        candidates = _CUSTOM_SENSOR_OBJECT_CANDIDATES or {}
        return max((len(values) for values in candidates.values()), default=1)
    if scope == "hands_pelvis":
        return SENSOR_OBJECT_PLACEMENT_NUM
    return 1


def sensor_object_anchor_joint_ids(device=None, kind="position"):
    if kind == "orientation":
        names = SENSOR_OBJECT_PLACEMENT_ORI_ANCHOR_NAMES
    else:
        names = SENSOR_OBJECT_PLACEMENT_ANCHOR_NAMES
    ids = [SMPL_JOINT_NAMES.index(name) for name in names]
    return torch.as_tensor(ids, dtype=torch.long, device=device)


def sensor_object_placement_tensors(scope, device=None, kind="position"):
    max_candidates = sensor_object_max_candidates(scope)
    candidate_ids = torch.as_tensor(SENSOR_JOINT_IDS, dtype=torch.long, device=device).reshape(len(SENSORS), 1).repeat(
        1, max_candidates
    )
    candidate_mask = torch.zeros(len(SENSORS), max_candidates, dtype=torch.bool, device=device)
    if scope == "hands_pelvis":
        active_ids = sensor_object_active_sensor_ids(device=device, scope=scope)
        anchor_ids = sensor_object_anchor_joint_ids(device=device, kind=kind)
        candidate_ids[active_ids] = anchor_ids.reshape(1, SENSOR_OBJECT_PLACEMENT_NUM).expand(len(active_ids), -1)
        candidate_mask[active_ids] = True
    elif scope == "custom":
        custom = _custom_sensor_object_candidates(kind=kind)
        for sensor_name, joint_ids in custom.items():
            sensor_id = SENSORS.index(sensor_name)
            ids = torch.as_tensor(joint_ids, dtype=torch.long, device=device)
            candidate_ids[sensor_id, : ids.numel()] = ids
            candidate_mask[sensor_id, : ids.numel()] = True
    return candidate_ids, candidate_mask


def sinkhorn3(logits, iters=8):
    z = logits
    for _ in range(int(iters)):
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)
    return z.exp()


def sensor_object_place_probs(place_logits, scope):
    if place_logits is None:
        return None, None, None
    candidate_ids, candidate_mask = sensor_object_placement_tensors(scope, device=place_logits.device)
    if scope not in {"hands_pelvis", "custom"} or not bool(candidate_mask.any()):
        return None, candidate_ids, candidate_mask
    active_ids = sensor_object_active_sensor_ids(device=place_logits.device, scope=scope)
    active_logits = place_logits.index_select(1, active_ids)
    probs = place_logits.new_zeros(place_logits.shape[0], len(SENSORS), place_logits.shape[-1])
    active_mask = candidate_mask.index_select(0, active_ids).reshape(1, active_logits.shape[1], active_logits.shape[2])
    use_sinkhorn = (
        _SENSOR_OBJECT_ASSIGNMENT_MODE == "sinkhorn"
        or (_SENSOR_OBJECT_ASSIGNMENT_MODE == "auto" and scope == "hands_pelvis")
    )
    if use_sinkhorn:
        if active_logits.shape[1] != active_logits.shape[2] or not bool(active_mask.all()):
            raise ValueError("Sinkhorn placement assignment requires a square fully-valid candidate matrix.")
        active_probs = sinkhorn3(active_logits)
    else:
        active_probs = torch.softmax(active_logits.masked_fill(~active_mask, -1e9), dim=-1)
        active_probs = active_probs * active_mask.to(active_probs.dtype)
    probs[:, active_ids] = active_probs
    return probs, candidate_ids, candidate_mask



LEFT_RIGHT_JOINT_PAIRS = [
    ("left_hip", "right_hip"),
    ("left_knee", "right_knee"),
    ("left_ankle", "right_ankle"),
    ("left_foot", "right_foot"),
    ("left_collar", "right_collar"),
    ("left_shoulder", "right_shoulder"),
    ("left_elbow", "right_elbow"),
    ("left_wrist", "right_wrist"),
    ("left_hand", "right_hand"),
]
LEFT_RIGHT_JOINT_PAIR_IDS = [
    (SMPL_JOINT_NAMES.index(left), SMPL_JOINT_NAMES.index(right))
    for left, right in LEFT_RIGHT_JOINT_PAIRS
]


def mirror_local_rotations_x(local_rot):
    signs = local_rot.new_tensor([-1.0, 1.0, 1.0])
    view_rows = (1,) * (local_rot.ndim - 2) + (3, 1)
    view_cols = (1,) * (local_rot.ndim - 2) + (1, 3)
    mirrored = local_rot * signs.reshape(view_rows) * signs.reshape(view_cols)
    mirrored = mirrored.clone()
    for left_id, right_id in LEFT_RIGHT_JOINT_PAIR_IDS:
        left_val = mirrored[..., left_id, :, :].clone()
        mirrored[..., left_id, :, :] = mirrored[..., right_id, :, :]
        mirrored[..., right_id, :, :] = left_val
    return mirrored


def mirror_pose_error_vectors(pose, gt_pose):
    pred_local = axis_angle_to_matrix(pose)
    gt_local = axis_angle_to_matrix(gt_pose)
    mirrored_local = mirror_local_rotations_x(pred_local)
    local = torch.rad2deg(geodesic_rad(mirrored_local, gt_local))
    return {"local_err_deg": local}, {
        "pose": local.mean(dim=(1, 2)),
        "body": local[:, :, 1:].mean(dim=(1, 2)),
        "root": local[:, :, 0].mean(dim=1),
    }


def choose_eval_vec(raw_vec, mirror_vec, use_mirror):
    return {
        key: torch.where(use_mirror, mirror_vec[key], raw_vec[key])
        for key in ("pose", "body", "root")
    }


def sensor_object_candidate_rows(scope):
    if scope not in {"hands_pelvis", "custom"}:
        return []
    rows = []
    candidate_ids, candidate_mask = sensor_object_placement_tensors(scope, device=None, kind="position")
    ori_candidate_ids, _ = sensor_object_placement_tensors(scope, device=None, kind="orientation")
    active = set(sensor_object_active_sensor_names(scope))
    for sensor in SENSORS:
        is_active = sensor in active
        sensor_id = SENSORS.index(sensor)
        pos_ids = candidate_ids[sensor_id][candidate_mask[sensor_id]].tolist() if is_active else []
        ori_ids = ori_candidate_ids[sensor_id][candidate_mask[sensor_id]].tolist() if is_active else []
        rows.append(
            {
                "sensor": sensor,
                "active_for_placement": int(is_active),
                "candidate_position_joint_ids": " ".join(str(joint_id) for joint_id in pos_ids),
                "candidate_position_joint_names": " ".join(SMPL_JOINT_NAMES[joint_id] for joint_id in pos_ids),
                "candidate_orientation_joint_ids": " ".join(str(joint_id) for joint_id in ori_ids),
                "candidate_orientation_joint_names": " ".join(SMPL_JOINT_NAMES[joint_id] for joint_id in ori_ids),
                "assignment_type": (
                    "coupled_sinkhorn"
                    if is_active and (
                        _SENSOR_OBJECT_ASSIGNMENT_MODE == "sinkhorn"
                        or (_SENSOR_OBJECT_ASSIGNMENT_MODE == "auto" and scope == "hands_pelvis")
                    )
                    else ("per_sensor_masked_softmax" if is_active else "none")
                ),
                "small_sensor_object_motion": "global_per_sensor_window",
                "rotation_limit_deg": 10.0,
                "translation_limit_m": 0.005,
                "note": "configured placement candidates" if is_active else "not_placement_classified_small_motion_only",
            }
        )
    return rows



@dataclass
class PoseOnlySequence:
    name: str
    path: str
    gt_pose: torch.Tensor


def _pose_from_amass_npz(path):
    with np.load(path, allow_pickle=True) as data:
        if "poses" not in data:
            raise KeyError(f"AMASS npz missing 'poses': {path}")
        poses = np.asarray(data["poses"])
    if poses.ndim == 3 and poses.shape[1:] == (24, 3):
        pose = poses
    elif poses.ndim == 2 and poses.shape[1] >= 72:
        pose = poses[:, :72].reshape(-1, 24, 3)
    else:
        raise ValueError(f"Unsupported AMASS pose shape {poses.shape} in {path}")
    return torch.as_tensor(pose, dtype=torch.float32).contiguous()


def _pose_from_pickle(path):
    with Path(path).open("rb") as f:
        data = pickle.load(f, encoding="latin1")
    if isinstance(data, dict):
        if "gt" in data:
            pose = data["gt"]
        elif "poses" in data:
            pose = data["poses"]
        else:
            raise KeyError(f"Pickle prior source has no 'gt' or 'poses': {path}")
    else:
        pose = data
    pose = torch.as_tensor(pose, dtype=torch.float32)
    if pose.ndim == 2 and pose.shape[1] >= 72:
        pose = pose[:, :72].reshape(-1, 24, 3)
    else:
        pose = pose.reshape(-1, 24, 3)
    return pose.contiguous()


def load_prior_pose_cache(path, frame_stride=1, max_frames_per_sequence=0):
    path = Path(path)
    if path.suffix == ".npz":
        pose = _pose_from_amass_npz(path)
    elif path.suffix == ".pkl":
        pose = _pose_from_pickle(path)
    else:
        raise ValueError(f"Unsupported prior source extension: {path}")
    stride = max(1, int(frame_stride))
    if stride > 1:
        pose = pose[::stride]
    max_frames = int(max_frames_per_sequence)
    if max_frames > 0 and pose.shape[0] > max_frames:
        idx = torch.linspace(0, pose.shape[0] - 1, steps=max_frames).round().long()
        pose = pose.index_select(0, idx)
    if pose.numel() == 0:
        raise ValueError(f"Prior source has no pose frames after subsampling: {path}")
    try:
        name = str(path.relative_to(path.parents[2])).replace("/", "__").replace(path.suffix, "")
    except Exception:
        name = path.stem
    return PoseOnlySequence(name=name, path=str(path), gt_pose=pose.contiguous())


def list_prior_pose_paths(source_dir, max_sequences=0, seed=1234):
    source = Path(source_dir)
    paths = sorted(source.rglob("*.pkl")) + sorted(source.rglob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .pkl or .npz files found in combo_prior_source_dir={source_dir}")
    max_sequences = int(max_sequences)
    if max_sequences > 0 and len(paths) > max_sequences:
        rng = random.Random(seed)
        paths = list(paths)
        rng.shuffle(paths)
        paths = sorted(paths[:max_sequences])
    return paths


def scalar_mean(x):
    return float(x.detach().mean())


def temporal_lowpass_pose(pose, factor):
    factor = int(factor)
    if factor <= 1:
        return pose
    if pose.ndim == 4:
        b, t, j, c = pose.shape
        flat = pose.permute(0, 2, 3, 1).reshape(b, j * c, t)
        pooled = F.avg_pool1d(flat, kernel_size=factor, stride=factor, ceil_mode=True)
        up = F.interpolate(pooled, size=t, mode="linear", align_corners=False)
        return up.reshape(b, j, c, t).permute(0, 3, 1, 2).contiguous()
    if pose.ndim == 5:
        b, k, t, j, c = pose.shape
        flat = pose.permute(0, 1, 3, 4, 2).reshape(b * k, j * c, t)
        pooled = F.avg_pool1d(flat, kernel_size=factor, stride=factor, ceil_mode=True)
        up = F.interpolate(pooled, size=t, mode="linear", align_corners=False)
        return up.reshape(b, k, j, c, t).permute(0, 1, 4, 2, 3).contiguous()
    raise ValueError(f"Expected pose shape [B,T,J,3] or [B,K,T,J,3], got {tuple(pose.shape)}")


def temporal_highpass_pose(pose, factor):
    return pose - temporal_lowpass_pose(pose, factor)


def temporal_downsample_hidden(h, factor):
    factor = int(factor)
    if factor <= 1:
        return h
    flat = h.permute(0, 2, 1)
    pooled = F.avg_pool1d(flat, kernel_size=factor, stride=factor, ceil_mode=True)
    return pooled.permute(0, 2, 1).contiguous()


def temporal_interpolate_tensor(x, target_len):
    if x.shape[1] == target_len:
        return x
    b, t = x.shape[:2]
    tail = x.shape[2:]
    flat = x.reshape(b, t, -1).permute(0, 2, 1)
    up = F.interpolate(flat, size=target_len, mode="linear", align_corners=False)
    return up.permute(0, 2, 1).reshape(b, target_len, *tail).contiguous()


def broadcast_c_s_like(c_s, pred_bone):
    if c_s.ndim == 3:
        return c_s.reshape((1,) * (pred_bone.ndim - 3) + (6, 3, 3))
    if c_s.ndim == 4:
        extra = pred_bone.ndim - c_s.ndim
        if extra < 0:
            raise ValueError(f"Cannot broadcast c_s shape {tuple(c_s.shape)} to pred_bone shape {tuple(pred_bone.shape)}")
        return c_s.reshape(c_s.shape[0], *([1] * extra), 6, 3, 3)
    raise ValueError(f"Expected c_s shape [6,3,3] or [B,6,3,3], got {tuple(c_s.shape)}")


def apply_c_s_to_bone(pred_bone, c_s):
    return pred_bone @ broadcast_c_s_like(c_s, pred_bone)


def sensor_object_motion_components(sensor_object_motion):
    if sensor_object_motion is None:
        return None, None
    if sensor_object_motion.shape[-1] != 6:
        raise ValueError(f"Expected sensor_object_motion last dim 6, got {tuple(sensor_object_motion.shape)}")
    return sensor_object_motion[..., :3], sensor_object_motion[..., 3:6]


def sensor_object_delta_rotation(sensor_object_motion):
    rot_axis_angle, _ = sensor_object_motion_components(sensor_object_motion)
    if rot_axis_angle is None:
        return None
    return axis_angle_to_matrix(rot_axis_angle)


def apply_sensor_object_motion_to_imu(pred_imu, sensor_object_motion):
    delta_rot = sensor_object_delta_rotation(sensor_object_motion)
    if delta_rot is None:
        return pred_imu
    return pred_imu @ delta_rot


def parse_vector3(text, device, dtype):
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if len(vals) != 3:
        raise ValueError(f"Expected three comma-separated values, got {text!r}")
    return torch.as_tensor(vals, device=device, dtype=dtype)


def pred_imu_from_pose(pose_axis_angle, c_s, sensor_object_motion=None):
    _, pred_global = smpl_fk_flat(pose_axis_angle)
    idx = torch.as_tensor(SENSOR_JOINT_IDS, device=pose_axis_angle.device)
    pred_bone = pred_global.index_select(-3, idx)
    pred_imu = apply_c_s_to_bone(pred_bone, c_s)
    pred_imu = apply_sensor_object_motion_to_imu(pred_imu, sensor_object_motion)
    return pred_imu, pred_bone


def _c_s_sensor(c_s, sensor_id, base_shape):
    if c_s.ndim == 3:
        return c_s[sensor_id].reshape(*([1] * len(base_shape)), 3, 3)
    return c_s[:, sensor_id].reshape(c_s.shape[0], *([1] * (len(base_shape) - 1)), 3, 3)


def _delta_rot_sensor(delta_rot, sensor_id):
    if delta_rot is None:
        return None
    return delta_rot[..., sensor_id, :, :]


def sensor_orientation_error_tensor(
    pose_axis_angle,
    target_ori,
    c_s,
    sensor_object_motion=None,
    sensor_object_place_logits=None,
    placement_scope="none",
):
    _, global_rot = smpl_fk_flat(pose_axis_angle)
    base_shape = pose_axis_angle.shape[:-2]
    delta_rot = sensor_object_delta_rotation(sensor_object_motion)
    place_probs, candidate_ids, candidate_mask = sensor_object_place_probs(sensor_object_place_logits, placement_scope)
    if placement_scope in {"hands_pelvis", "custom"}:
        candidate_ids, candidate_mask = sensor_object_placement_tensors(placement_scope, device=pose_axis_angle.device, kind="orientation")
    per_sensor = []
    for sensor_id, default_joint_id in enumerate(SENSOR_JOINT_IDS):
        c_s_sensor = _c_s_sensor(c_s, sensor_id, base_shape)
        delta_sensor = _delta_rot_sensor(delta_rot, sensor_id)
        target_sensor = target_ori[..., sensor_id, :, :]

        def pred_for_joint(joint_id):
            pred = global_rot[..., int(joint_id), :, :] @ c_s_sensor
            if delta_sensor is not None:
                pred = pred @ delta_sensor
            return pred

        if place_probs is not None and bool(candidate_mask[sensor_id].any()):
            valid = candidate_mask[sensor_id]
            candidate_errors = []
            for cand_idx in torch.nonzero(valid, as_tuple=False).flatten().tolist():
                joint_id = int(candidate_ids[sensor_id, cand_idx])
                candidate_errors.append(geodesic_rad(pred_for_joint(joint_id), target_sensor))
            err_stack = torch.stack(candidate_errors, dim=-1)
            probs = place_probs[:, sensor_id, valid].reshape(place_probs.shape[0], *([1] * (err_stack.ndim - 2)), -1)
            err = (err_stack * probs).sum(dim=-1)
        else:
            err = geodesic_rad(pred_for_joint(default_joint_id), target_sensor)
        per_sensor.append(err)
    return torch.stack(per_sensor, dim=-1)


def sensor_anchor_positions(joint_pos, sensor_object_place_logits=None, placement_scope="none"):
    idx = torch.as_tensor(SENSOR_JOINT_IDS, dtype=torch.long, device=joint_pos.device)
    default_pos = joint_pos.index_select(-2, idx)
    place_probs, candidate_ids, candidate_mask = sensor_object_place_probs(sensor_object_place_logits, placement_scope)
    if placement_scope in {"hands_pelvis", "custom"}:
        candidate_ids, candidate_mask = sensor_object_placement_tensors(placement_scope, device=joint_pos.device, kind="position")
    if place_probs is None:
        return default_pos
    per_sensor = []
    for sensor_id, default_joint_id in enumerate(SENSOR_JOINT_IDS):
        if bool(candidate_mask[sensor_id].any()):
            valid = candidate_mask[sensor_id]
            cand_pos = []
            for cand_idx in torch.nonzero(valid, as_tuple=False).flatten().tolist():
                cand_pos.append(joint_pos[..., int(candidate_ids[sensor_id, cand_idx]), :])
            cand_pos = torch.stack(cand_pos, dim=-2)
            probs = place_probs[:, sensor_id, valid].reshape(place_probs.shape[0], *([1] * (cand_pos.ndim - 3)), -1, 1)
            per_sensor.append((cand_pos * probs).sum(dim=-2))
        else:
            per_sensor.append(joint_pos[..., int(default_joint_id), :])
    return torch.stack(per_sensor, dim=-2)


def project_rotations_to_so3(mats):
    u, _, vh = torch.linalg.svd(mats.double())
    r = u @ vh
    det = torch.det(r)
    if bool((det < 0).any()):
        u = u.clone()
        u[det < 0, :, -1] *= -1.0
        r = u @ vh
    return r.float()


def rotation_chordal_mean(rotations):
    return project_rotations_to_so3(rotations.double().mean(dim=0))


def fit_sequence_c_s_map(sequences):
    seq_c_s = {}
    rows = []
    idx = torch.as_tensor(SENSOR_JOINT_IDS, dtype=torch.long)
    with torch.no_grad():
        for seq in sequences:
            _, gt_global = smpl_fk_flat(seq.gt_pose)
            gt_bone = gt_global.index_select(-3, idx)
            rel = gt_bone.transpose(-1, -2) @ seq.target_ori
            c_s = rotation_chordal_mean(rel)
            seq_c_s[seq.name] = c_s.contiguous()
            pred_imu = gt_bone @ c_s.reshape(1, 6, 3, 3)
            err = torch.rad2deg(geodesic_rad(pred_imu, seq.target_ori))
            row = {"sequence": seq.name, "frames": int(seq.gt_pose.shape[0]), "mean_error_deg": float(err.mean())}
            for sensor_idx, sensor_name in enumerate(SENSORS):
                row[f"{sensor_name}_mean_error_deg"] = float(err[:, sensor_idx].mean())
            rows.append(row)
    return seq_c_s, rows


def summarize_sequence_c_s_errors(rows):
    if not rows:
        return {}
    vals = torch.as_tensor([row["mean_error_deg"] for row in rows], dtype=torch.float32)
    return {
        "count": len(rows),
        "mean_error_deg": float(vals.mean()),
        "median_error_deg": float(vals.median()),
        "p90_error_deg": float(torch.quantile(vals, 0.90)),
        "max_error_deg": float(vals.max()),
    }


def c_s_for_batch(batch, seq_c_s_map, device):
    if seq_c_s_map is None:
        return None
    return torch.stack([seq_c_s_map[name] for name in batch["seq_name"]], dim=0).to(device=device, dtype=torch.float32)


def effective_c_s_for_batch(model, base_c_s, batch, seq_c_s_map, device):
    if model.mount_head is None and seq_c_s_map is not None:
        return c_s_for_batch(batch, seq_c_s_map, device), base_c_s.new_tensor(0.0)
    return model.effective_c_s(base_c_s)


def smpl_path_to_root(joint_id):
    path = []
    j = int(joint_id)
    while j != -1:
        path.append(j)
        j = SMPL_PARENTS_LOCAL[j]
    return list(reversed(path))


SENSOR_ROOT_PATHS = [smpl_path_to_root(joint_id) for joint_id in SENSOR_JOINT_IDS]


def smpl_tree_path_and_moves(start_joint_id, end_joint_id):
    start_joint_id = int(start_joint_id)
    end_joint_id = int(end_joint_id)
    start_to_root = []
    j = start_joint_id
    while j != -1:
        start_to_root.append(j)
        j = SMPL_PARENTS_LOCAL[j]
    end_to_root = []
    j = end_joint_id
    while j != -1:
        end_to_root.append(j)
        j = SMPL_PARENTS_LOCAL[j]
    start_set = set(start_to_root)
    lca = next(joint_id for joint_id in end_to_root if joint_id in start_set)

    moves = []
    j = start_joint_id
    while j != lca:
        moves.append(("up", j))
        j = SMPL_PARENTS_LOCAL[j]
    down_nodes = []
    j = end_joint_id
    while j != lca:
        down_nodes.append(j)
        j = SMPL_PARENTS_LOCAL[j]
    for joint_id in reversed(down_nodes):
        moves.append(("down", joint_id))

    path_nodes = [start_joint_id]
    current = start_joint_id
    for direction, joint_id in moves:
        if direction == "up":
            current = SMPL_PARENTS_LOCAL[joint_id]
        else:
            current = joint_id
        path_nodes.append(current)
    return path_nodes, moves


MULTIVIEW_DETOUR_CHAINS = []
for sensor_id, anchor_id in enumerate(SENSOR_JOINT_IDS):
    for start_joint_id in range(len(SMPL_PARENTS_LOCAL)):
        path_nodes, moves = smpl_tree_path_and_moves(start_joint_id, anchor_id)
        MULTIVIEW_DETOUR_CHAINS.append(
            {
                "sensor_id": sensor_id,
                "anchor_joint_id": anchor_id,
                "start_joint_id": start_joint_id,
                "path": path_nodes,
                "moves": moves,
            }
        )


def multi_view_chain_rows():
    rows = []
    for chain in MULTIVIEW_DETOUR_CHAINS:
        sensor_id = chain["sensor_id"]
        anchor_id = chain["anchor_joint_id"]
        start_joint_id = chain["start_joint_id"]
        path_nodes = chain["path"]
        rows.append(
            {
                "sensor": SENSORS[sensor_id],
                "anchor_joint_id": anchor_id,
                "anchor_joint_name": SMPL_JOINT_NAMES[anchor_id],
                "start_joint_id": start_joint_id,
                "start_joint_name": SMPL_JOINT_NAMES[start_joint_id],
                "path_joint_ids": " ".join(str(joint_id) for joint_id in path_nodes),
                "path_joint_names": " -> ".join(SMPL_JOINT_NAMES[joint_id] for joint_id in path_nodes),
                "path_moves": " ".join(f"{direction}:{joint_id}" for direction, joint_id in chain["moves"]),
                "num_path_edges": max(0, len(path_nodes) - 1),
            }
        )
    return rows


def sensor_orientation_energy_direct_and_multiview(
    pose_axis_angle,
    target_ori,
    c_s,
    args,
    sensor_object_motion=None,
    sensor_object_place_logits=None,
):
    direct_err = sensor_orientation_error_tensor(
        pose_axis_angle,
        target_ori,
        c_s,
        sensor_object_motion=sensor_object_motion,
        sensor_object_place_logits=sensor_object_place_logits,
        placement_scope=getattr(args, "sensor_object_candidate_scope", "none"),
    )
    direct = direct_err.mean(dim=(1, 2))
    if not getattr(args, "multi_view_kinematic", False):
        return direct, direct, direct

    local_rot = axis_angle_to_matrix(pose_axis_angle.reshape(-1, pose_axis_angle.shape[-3], 3)).reshape(
        *pose_axis_angle.shape[:-1],
        3,
        3,
    )
    _, global_rot = smpl_fk_flat(pose_axis_angle)
    delta_rot = sensor_object_delta_rotation(sensor_object_motion)
    place_probs, candidate_ids, candidate_mask = sensor_object_place_probs(
        sensor_object_place_logits,
        getattr(args, "sensor_object_candidate_scope", "none"),
    )
    max_splits = int(getattr(args, "multi_view_max_splits", 0))
    base_shape = pose_axis_angle.shape[:-2]
    eye = torch.eye(3, dtype=pose_axis_angle.dtype, device=pose_axis_angle.device).reshape(
        *([1] * len(base_shape)), 3, 3
    )
    eye = eye.expand(*base_shape, 3, 3)

    def chain_error(sensor_id, anchor_id):
        chains = []
        for start_joint_id in range(len(SMPL_PARENTS_LOCAL)):
            _, moves = smpl_tree_path_and_moves(start_joint_id, int(anchor_id))
            chains.append({"start_joint_id": start_joint_id, "moves": moves})
        if max_splits > 0 and len(chains) > max_splits:
            chains = sorted(chains, key=lambda chain: (len(chain["moves"]), chain["start_joint_id"]))[:max_splits]
        c_s_sensor = _c_s_sensor(c_s, sensor_id, base_shape)
        delta_sensor = _delta_rot_sensor(delta_rot, sensor_id)
        errors = []
        for chain in chains:
            start_joint = chain["start_joint_id"]
            rel = eye
            for direction, joint_id in chain["moves"]:
                step = local_rot[..., joint_id, :, :]
                if direction == "up":
                    step = step.transpose(-1, -2)
                rel = rel @ step
            start_global = global_rot[..., start_joint, :, :]
            if start_joint not in (0, int(anchor_id)):
                start_global = start_global.detach()
            pred_sensor = start_global @ rel @ c_s_sensor
            if delta_sensor is not None:
                pred_sensor = pred_sensor @ delta_sensor
            errors.append(geodesic_rad(pred_sensor, target_ori[..., sensor_id, :, :]))
        return torch.stack(errors, dim=0).mean(dim=0)

    per_sensor = []
    for sensor_id, default_anchor_id in enumerate(SENSOR_JOINT_IDS):
        if place_probs is not None and bool(candidate_mask[sensor_id].any()):
            valid = candidate_mask[sensor_id]
            candidate_errors = []
            for cand_idx in torch.nonzero(valid, as_tuple=False).flatten().tolist():
                candidate_errors.append(chain_error(sensor_id, int(candidate_ids[sensor_id, cand_idx])))
            err_stack = torch.stack(candidate_errors, dim=-1)
            probs = place_probs[:, sensor_id, valid].reshape(place_probs.shape[0], *([1] * (err_stack.ndim - 2)), -1)
            per_sensor.append((err_stack * probs).sum(dim=-1))
        else:
            per_sensor.append(chain_error(sensor_id, default_anchor_id))

    multi_view = torch.stack(per_sensor, dim=-1).mean(dim=(1, 2))
    weight = min(1.0, max(0.0, float(getattr(args, "multi_view_weight", 1.0))))
    blended = (1.0 - weight) * direct + weight * multi_view
    return blended, direct, multi_view


def range_energy_per_item(pose_axis_angle, lower, upper):
    flat = pose_axis_angle.reshape(pose_axis_angle.shape[0], -1, 24, 3)
    below = torch.relu(lower.reshape(1, 1, 24, 3) - flat)
    above = torch.relu(flat - upper.reshape(1, 1, 24, 3))
    violation = below + above
    violation[:, :, 0] = 0.0
    return (violation * violation).mean(dim=(1, 2, 3))


def hinge_energy_per_item(pose_axis_angle, hinge_axis_rows):
    if not hinge_axis_rows:
        return pose_axis_angle.new_zeros(pose_axis_angle.shape[0])
    axis_to_id = {"x": 0, "y": 1, "z": 2}
    flat = pose_axis_angle.reshape(pose_axis_angle.shape[0], -1, 24, 3)
    vals = []
    for row in hinge_axis_rows:
        jid = int(row["joint_id"])
        keep = axis_to_id[row["kept_axis"]]
        off_axes = [axis for axis in range(3) if axis != keep]
        vals.append((flat[:, :, jid, off_axes] ** 2).mean(dim=(1, 2)))
    return torch.stack(vals, dim=0).mean(dim=0)


def temporal_energy_per_item(pose_axis_angle):
    flat = pose_axis_angle.reshape(pose_axis_angle.shape[0], -1, 24, 3)
    if flat.shape[1] < 2:
        return flat.new_zeros(flat.shape[0])
    vel = flat[:, 1:, 1:] - flat[:, :-1, 1:]
    return (vel * vel).mean(dim=(1, 2, 3))


def robust_clipped_huber_per_item(diff, clip=20.0, delta=1.0):
    diff = diff.clamp(-float(clip), float(clip))
    abs_diff = diff.abs()
    loss = torch.where(abs_diff <= delta, 0.5 * abs_diff * abs_diff / delta, abs_diff - 0.5 * delta)
    return loss.reshape(loss.shape[0], -1).mean(dim=1)


def acceleration_prediction(pose_axis_angle, c_s=None, acc_comp_mid=None, fps=60.0, acc_frame="world", gravity_vector=None, sensor_object_motion=None, sensor_object_place_logits=None, placement_scope="none"):
    joint_pos, joint_rot = smpl_fk_flat(pose_axis_angle)
    idx = torch.as_tensor(SENSOR_JOINT_IDS, device=pose_axis_angle.device)
    sensor_pos = sensor_anchor_positions(joint_pos, sensor_object_place_logits, placement_scope)
    _, rel_pos = sensor_object_motion_components(sensor_object_motion)
    if rel_pos is not None:
        pred_bone_rot = joint_rot.index_select(-3, idx)
        sensor_pos = sensor_pos + (pred_bone_rot @ rel_pos.unsqueeze(-1)).squeeze(-1)
    pred_world = second_difference_mid(sensor_pos, fps=fps)
    if acc_frame == "world":
        pred_acc = pred_world
    else:
        pred_mid = pred_world
        if "gravity" in acc_frame:
            if gravity_vector is None:
                gravity_vector = pred_world.new_tensor([0.0, -9.81, 0.0])
            view = (1,) * (pred_world.ndim - 1) + (3,)
            gravity = gravity_vector.to(device=pred_world.device, dtype=pred_world.dtype).reshape(view)
            if "minus_gravity" in acc_frame:
                pred_mid = pred_mid - gravity
            elif "plus_gravity" in acc_frame:
                pred_mid = pred_mid + gravity
        if acc_frame.startswith("sensor"):
            if c_s is None:
                raise ValueError("Sensor-frame acceleration requires c_s")
            pred_bone_mid = joint_rot.index_select(-3, idx)[:, 1:-1]
            motion_mid = sensor_object_motion[:, 1:-1] if sensor_object_motion is not None else None
            r_ws = apply_c_s_to_bone(pred_bone_mid, c_s)
            r_ws = apply_sensor_object_motion_to_imu(r_ws, motion_mid)
            pred_acc = (r_ws.transpose(-1, -2) @ pred_mid.unsqueeze(-1)).squeeze(-1)
        elif acc_frame.startswith("world"):
            pred_acc = pred_mid
        else:
            raise ValueError(f"Unknown acc_frame {acc_frame!r}")
    if acc_comp_mid is not None:
        pred_acc = pred_acc + acc_comp_mid
    return pred_acc


def acceleration_energy_per_item(
    pose_axis_angle,
    target_acc,
    c_s=None,
    acc_comp_mid=None,
    fps=60.0,
    clip=20.0,
    delta=1.0,
    acc_frame="world",
    gravity_vector=None,
    sensor_object_motion=None,
    sensor_object_place_logits=None,
    placement_scope="none",
):
    if target_acc is None:
        return pose_axis_angle.new_zeros(pose_axis_angle.shape[0])
    pred_acc = acceleration_prediction(
        pose_axis_angle,
        c_s=c_s,
        acc_comp_mid=acc_comp_mid,
        fps=fps,
        acc_frame=acc_frame,
        gravity_vector=gravity_vector,
        sensor_object_motion=sensor_object_motion,
        sensor_object_place_logits=sensor_object_place_logits,
        placement_scope=placement_scope,
    )
    target_mid = target_acc[:, 1:-1]
    return robust_clipped_huber_per_item(pred_acc - target_mid, clip=clip, delta=delta)


def acc_metric_tensors(pred_acc, target_acc):
    diff = pred_acc - target_acc
    flat = diff.reshape(diff.shape[0], -1)
    return {
        "mae": flat.abs().mean(dim=1),
        "rmse": torch.sqrt((flat * flat).mean(dim=1)),
        "max_abs": flat.abs().amax(dim=1),
    }


def combo_energy_per_item(pose_axis_angle, combo_prior):
    if combo_prior is None:
        return pose_axis_angle.new_zeros(pose_axis_angle.shape[0])
    flat = pose_axis_angle.reshape(pose_axis_angle.shape[0], -1, 24, 3)
    total = flat.new_zeros(flat.shape[0])
    for group_name in combo_prior.group_names:
        joint_ids = getattr(combo_prior, f"{group_name}_joint_ids")
        mean = getattr(combo_prior, f"{group_name}_mean")
        precision = getattr(combo_prior, f"{group_name}_precision")
        vec = flat.index_select(2, joint_ids).reshape(flat.shape[0], flat.shape[1], -1)
        diff = vec - mean
        quad = torch.einsum("bti,ij,btj->bt", diff, precision, diff)
        total = total + 0.5 * quad.mean(dim=1) / float(diff.shape[-1])
    return total / float(max(1, len(combo_prior.group_names)))


def combo_robust_margin_energy_per_item(pose_axis_angle, combo_prior, margin=2.0, delta=1.0):
    if combo_prior is None:
        return pose_axis_angle.new_zeros(pose_axis_angle.shape[0])
    flat = pose_axis_angle.reshape(pose_axis_angle.shape[0], -1, 24, 3)
    total = flat.new_zeros(flat.shape[0])
    margin = float(margin)
    delta = max(float(delta), 1e-6)
    for group_name in combo_prior.group_names:
        joint_ids = getattr(combo_prior, f"{group_name}_joint_ids")
        mean = getattr(combo_prior, f"{group_name}_mean")
        precision = getattr(combo_prior, f"{group_name}_precision")
        vec = flat.index_select(2, joint_ids).reshape(flat.shape[0], flat.shape[1], -1)
        diff = vec - mean
        quad = torch.einsum("bti,ij,btj->bt", diff, precision, diff)
        normalized_radius = torch.sqrt((quad / float(diff.shape[-1])).clamp_min(0.0))
        excess = torch.relu(normalized_radius - margin)
        group_loss = torch.where(excess <= delta, 0.5 * excess * excess / delta, excess - 0.5 * delta)
        total = total + group_loss.mean(dim=1)
    return total / float(max(1, len(combo_prior.group_names)))


def combo_regularizer_energy_per_item(pose_axis_angle, combo_prior, args):
    if getattr(args, "combo_prior_mode", "additive") == "anatomical_regularizer":
        return anatomical_chain_regularizer_energy_per_item(
            pose_axis_angle,
            margin_deg=getattr(args, "anatomical_regularizer_margin_deg", 60.0),
            delta_deg=getattr(args, "anatomical_regularizer_huber_delta_deg", 20.0),
        )
    if getattr(args, "combo_prior_mode", "additive") == "robust_regularizer":
        return combo_robust_margin_energy_per_item(
            pose_axis_angle,
            combo_prior,
            margin=getattr(args, "combo_regularizer_margin", 2.0),
            delta=getattr(args, "combo_regularizer_huber_delta", 1.0),
        )
    return combo_energy_per_item(pose_axis_angle, combo_prior)


def anatomical_chain_regularizer_energy_per_item(pose_axis_angle, margin_deg=60.0, delta_deg=20.0):
    flat = pose_axis_angle.reshape(pose_axis_angle.shape[0], -1, 24, 3)
    name_to_id = {name: idx for idx, name in enumerate(SMPL_JOINT_NAMES)}
    pair_ids = [(name_to_id[parent], name_to_id[child]) for parent, child in ANATOMICAL_CHAIN_PAIRS]
    parent_ids = torch.as_tensor([parent for parent, _ in pair_ids], dtype=torch.long, device=flat.device)
    child_ids = torch.as_tensor([child for _, child in pair_ids], dtype=torch.long, device=flat.device)
    parent = flat.index_select(2, parent_ids)
    child = flat.index_select(2, child_ids)
    dist = (child - parent).norm(dim=-1)
    margin = math.radians(float(margin_deg))
    delta = max(math.radians(float(delta_deg)), 1e-6)
    normalized_excess = torch.relu(dist - margin) / delta
    loss = torch.where(
        normalized_excess <= 1.0,
        0.5 * normalized_excess * normalized_excess,
        normalized_excess - 0.5,
    )
    return loss.mean(dim=(1, 2))


def combo_gate_from_ori(e_ori, args):
    mode = getattr(args, "combo_prior_mode", "additive")
    if mode == "additive" or float(getattr(args, "lambda_combo", 0.0)) == 0.0:
        return torch.ones_like(e_ori)
    if mode in {"sample_select", "regularizer", "robust_regularizer", "anatomical_regularizer"}:
        return torch.zeros_like(e_ori)
    threshold = math.radians(float(getattr(args, "combo_prior_ori_gate_deg", 5.0)))
    if mode == "ori_hard_gated":
        return (e_ori.detach() <= threshold).to(dtype=e_ori.dtype)
    if mode == "ori_gated":
        softness = max(math.radians(float(getattr(args, "combo_prior_ori_gate_softness_deg", 1.0))), 1e-6)
        return torch.sigmoid((threshold - e_ori.detach()) / softness)
    raise ValueError(f"Unknown combo_prior_mode: {mode}")


def build_bin_log_prior(sequences, seq_names, center, scale, n_bins, alpha=1.0):
    seq_set = set(seq_names)
    center_cpu = center.detach().cpu()
    scale_cpu = scale.detach().cpu().clamp_min(1e-6)
    counts = torch.full((23, 3, n_bins), float(alpha), dtype=torch.float64)
    for seq in sequences:
        if seq.name not in seq_set:
            continue
        body = seq.gt_pose[:, 1:24].detach().cpu()
        normed = ((body - center_cpu[1:24].reshape(1, 23, 3)) / scale_cpu[1:24].reshape(1, 23, 3)).clamp(-1.0, 1.0)
        ids = torch.round((normed + 1.0) * 0.5 * float(n_bins - 1)).long().clamp(0, n_bins - 1)
        ones = torch.ones(ids.shape[0], dtype=counts.dtype)
        for joint in range(23):
            for axis in range(3):
                counts[joint, axis].scatter_add_(0, ids[:, joint, axis], ones)
    probs = counts / counts.sum(dim=-1, keepdim=True)
    return probs.float().log()


def bin_prior_energy_per_item(bin_weights, log_bin_prior):
    if bin_weights is None or log_bin_prior is None:
        return None
    view = (1,) * (bin_weights.ndim - 3) + tuple(log_bin_prior.shape)
    nll = -(bin_weights * log_bin_prior.reshape(view)).sum(dim=-1)
    return nll.mean(dim=tuple(range(1, nll.ndim)))


def build_motion_prior_stats(sequences, seq_names, eps=1e-4):
    seq_set = set(seq_names)
    vel_chunks = []
    accel_chunks = []
    for seq in sequences:
        if seq.name not in seq_set:
            continue
        body = seq.gt_pose[:, 1:24].detach().cpu()
        if body.shape[0] >= 2:
            vel_chunks.append((body[1:] - body[:-1]).reshape(-1, 23, 3))
        if body.shape[0] >= 3:
            accel_chunks.append((body[2:] - 2.0 * body[1:-1] + body[:-2]).reshape(-1, 23, 3))
    if not vel_chunks:
        raise ValueError("Cannot build motion prior without at least two frames in the training split")
    vel = torch.cat(vel_chunks, dim=0)
    vel_mean = vel.mean(dim=0)
    vel_std = vel.std(dim=0, unbiased=False).clamp_min(eps)
    if accel_chunks:
        accel = torch.cat(accel_chunks, dim=0)
        accel_mean = accel.mean(dim=0)
        accel_std = accel.std(dim=0, unbiased=False).clamp_min(eps)
    else:
        accel_mean = torch.zeros_like(vel_mean)
        accel_std = torch.ones_like(vel_std)
    return {
        "vel_mean": vel_mean.float(),
        "vel_std": vel_std.float(),
        "accel_mean": accel_mean.float(),
        "accel_std": accel_std.float(),
    }


def move_motion_prior_to_device(motion_prior, device):
    if motion_prior is None:
        return None
    return {key: value.to(device) for key, value in motion_prior.items()}


def motion_prior_energy_per_item(pose_axis_angle, motion_prior):
    flat = pose_axis_angle.reshape(pose_axis_angle.shape[0], -1, 24, 3)
    if motion_prior is None:
        zeros = flat.new_zeros(flat.shape[0])
        return zeros, zeros
    body = flat[:, :, 1:24]
    if body.shape[1] < 2:
        vel_energy = flat.new_zeros(flat.shape[0])
    else:
        vel = body[:, 1:] - body[:, :-1]
        vel_mean = motion_prior["vel_mean"].reshape(1, 1, 23, 3)
        vel_std = motion_prior["vel_std"].reshape(1, 1, 23, 3)
        vel_energy = 0.5 * (((vel - vel_mean) / vel_std) ** 2).mean(dim=(1, 2, 3))
    if body.shape[1] < 3:
        accel_energy = flat.new_zeros(flat.shape[0])
    else:
        accel = body[:, 2:] - 2.0 * body[:, 1:-1] + body[:, :-2]
        accel_mean = motion_prior["accel_mean"].reshape(1, 1, 23, 3)
        accel_std = motion_prior["accel_std"].reshape(1, 1, 23, 3)
        accel_energy = 0.5 * (((accel - accel_mean) / accel_std) ** 2).mean(dim=(1, 2, 3))
    return vel_energy, accel_energy


def sensor_orientation_energy_per_item(
    pose_axis_angle,
    target_ori,
    c_s,
    sensor_object_motion=None,
    sensor_object_place_logits=None,
    placement_scope="none",
):
    err = sensor_orientation_error_tensor(
        pose_axis_angle,
        target_ori,
        c_s,
        sensor_object_motion=sensor_object_motion,
        sensor_object_place_logits=sensor_object_place_logits,
        placement_scope=placement_scope,
    )
    return err.mean(dim=(1, 2))


def total_energy_per_item(
    pose_axis_angle,
    target_ori,
    target_acc,
    c_s,
    lower,
    upper,
    hinge_axis_rows,
    combo_prior,
    motion_prior,
    bin_weights,
    log_bin_prior,
    args,
    lambda_acc=0.0,
    acc_comp_mid=None,
    sensor_object_motion=None,
    sensor_object_place_logits=None,
    force_sensor_object_place_orientation=False,
):
    use_place_for_ori = bool(getattr(args, "sensor_object_place_affects_orientation", False)) or bool(force_sensor_object_place_orientation)
    e_ori, e_ori_direct, e_ori_multiview = sensor_orientation_energy_direct_and_multiview(
        pose_axis_angle,
        target_ori,
        c_s,
        args,
        sensor_object_motion=sensor_object_motion,
        sensor_object_place_logits=sensor_object_place_logits if use_place_for_ori else None,
    )
    e_acc = acceleration_energy_per_item(
        pose_axis_angle,
        target_acc,
        c_s=c_s,
        acc_comp_mid=acc_comp_mid,
        fps=args.fps,
        clip=args.acc_clip,
        delta=args.acc_huber_delta,
        acc_frame=args.acc_frame,
        gravity_vector=parse_vector3(args.gravity_vector, pose_axis_angle.device, pose_axis_angle.dtype),
        sensor_object_motion=sensor_object_motion,
        sensor_object_place_logits=sensor_object_place_logits,
        placement_scope=getattr(args, "sensor_object_candidate_scope", "none"),
    )
    e_range = range_energy_per_item(pose_axis_angle, lower, upper)
    e_hinge = hinge_energy_per_item(pose_axis_angle, hinge_axis_rows)
    e_combo = combo_energy_per_item(pose_axis_angle, combo_prior)
    e_combo_gate = combo_gate_from_ori(e_ori, args)
    e_temp = temporal_energy_per_item(pose_axis_angle)
    e_vel_prior, e_pose_accel_prior = motion_prior_energy_per_item(pose_axis_angle, motion_prior)
    e_bin_prior = bin_prior_energy_per_item(bin_weights, log_bin_prior)
    if e_bin_prior is None:
        e_bin_prior = pose_axis_angle.new_zeros(pose_axis_angle.shape[0])
    total = (
        args.lambda_ori * e_ori
        + float(lambda_acc) * e_acc
        + args.lambda_range * e_range
        + args.lambda_hinge * e_hinge
        + args.lambda_combo * e_combo_gate * e_combo
        + args.lambda_temp * e_temp
        + args.lambda_bin_prior * e_bin_prior
        + args.lambda_vel_prior * e_vel_prior
        + args.lambda_pose_accel_prior * e_pose_accel_prior
    )
    return total, {
        "e_ori": e_ori,
        "e_ori_direct": e_ori_direct,
        "e_ori_multiview": e_ori_multiview,
        "e_acc": e_acc,
        "e_range": e_range,
        "e_hinge": e_hinge,
        "e_combo": e_combo,
        "e_combo_gate": e_combo_gate,
        "e_combo_effective": e_combo_gate * e_combo,
        "e_temp": e_temp,
        "e_bin_prior": e_bin_prior,
        "e_vel_prior": e_vel_prior,
        "e_pose_accel_prior": e_pose_accel_prior,
    }



def parse_mount_limit_degs(default_deg, sensor_limit_degs):
    if sensor_limit_degs:
        vals = [float(x.strip()) for x in sensor_limit_degs.split(",") if x.strip()]
        if len(vals) == 1:
            per_sensor = vals * 6
        elif len(vals) == 6:
            per_sensor = vals
        else:
            raise ValueError("--mount_sensor_limit_degs must contain either 1 value or 6 comma-separated values")
    else:
        per_sensor = [float(default_deg)] * 6
    limits = torch.deg2rad(torch.as_tensor(per_sensor, dtype=torch.float32)).reshape(6, 1).expand(6, 3).clone()
    return limits


class GlobalSensorMountingHead(nn.Module):
    def __init__(self, limit_rad):
        super().__init__()
        self.register_buffer("limit_rad", limit_rad.reshape(6, 3).clone())
        self.raw_delta = nn.Parameter(torch.zeros(6, 3))

    def delta_axis_angle(self):
        return self.limit_rad * torch.tanh(self.raw_delta)

    def delta_matrix(self):
        return axis_angle_to_matrix(self.delta_axis_angle())

    def forward(self, base_c_s):
        delta = self.delta_matrix().to(device=base_c_s.device, dtype=base_c_s.dtype)
        return base_c_s @ delta

    def prior_loss(self):
        denom = self.limit_rad.clamp_min(1e-6)
        return ((self.delta_axis_angle() / denom) ** 2).mean()

    def summary_rows(self):
        delta = self.delta_axis_angle().detach().cpu()
        delta_deg = torch.rad2deg(delta)
        limit_deg = torch.rad2deg(self.limit_rad.detach().cpu())
        rows = []
        for sensor_idx, sensor_name in enumerate(SENSORS):
            rows.append(
                {
                    "sensor": sensor_name,
                    "delta_x_deg": float(delta_deg[sensor_idx, 0]),
                    "delta_y_deg": float(delta_deg[sensor_idx, 1]),
                    "delta_z_deg": float(delta_deg[sensor_idx, 2]),
                    "delta_norm_deg": float(delta_deg[sensor_idx].norm()),
                    "limit_x_deg": float(limit_deg[sensor_idx, 0]),
                    "limit_y_deg": float(limit_deg[sensor_idx, 1]),
                    "limit_z_deg": float(limit_deg[sensor_idx, 2]),
                }
            )
        return rows


class DistributionalIMUViT(nn.Module):
    def __init__(
        self,
        seq_len,
        input_dim,
        center,
        scale,
        n_bins=31,
        d_model=128,
        depth=4,
        nhead=4,
        dropout=0.0,
        mount_limit_rad=None,
        pose_downsample_factor=1,
        sensor_object_highfreq=False,
        sensor_object_limit_deg=3.0,
        sensor_object_disentangle=False,
        sensor_object_rot_limit_deg=10.0,
        sensor_object_trans_limit_m=0.005,
        sensor_object_candidate_scope="none",
        sensor_object_place_init_default_logit=0.0,
        acc_compensation=False,
        acc_comp_limit=3.0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.n_bins = n_bins
        self.pose_downsample_factor = int(max(1, pose_downsample_factor))
        self.sensor_object_highfreq = bool(sensor_object_highfreq)
        self.sensor_object_disentangle = bool(sensor_object_disentangle)
        self.sensor_object_candidate_scope = sensor_object_candidate_scope
        self.sensor_object_place_init_default_logit = float(sensor_object_place_init_default_logit)
        self.acc_compensation = bool(acc_compensation)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        self.root_head = nn.Linear(d_model, 3)
        self.body_head = nn.Linear(d_model, 23 * 3 * n_bins)
        self.sensor_object_head = nn.Linear(d_model, 23 * 3)
        self.sensor_object_motion_head = nn.Linear(d_model, 6 * 6)
        self.sensor_object_place_sensor_names = sensor_object_active_sensor_names(sensor_object_candidate_scope)
        self.sensor_object_place_num_candidates = sensor_object_max_candidates(sensor_object_candidate_scope)
        self.sensor_object_place_head = nn.Linear(
            d_model,
            max(1, len(self.sensor_object_place_sensor_names)) * self.sensor_object_place_num_candidates,
        )
        self.acc_comp_head = nn.Linear(d_model, 6 * 3)
        self.mount_head = GlobalSensorMountingHead(mount_limit_rad) if mount_limit_rad is not None else None
        self.register_buffer("sensor_object_limit_rad", torch.tensor(math.radians(float(sensor_object_limit_deg)), dtype=center.dtype))
        self.register_buffer("sensor_object_rot_limit_rad", torch.tensor(math.radians(float(sensor_object_rot_limit_deg)), dtype=center.dtype))
        self.register_buffer("sensor_object_trans_limit_m", torch.tensor(float(sensor_object_trans_limit_m), dtype=center.dtype))
        self.register_buffer("acc_comp_limit", torch.tensor(float(acc_comp_limit), dtype=center.dtype))
        grid = torch.linspace(-1.0, 1.0, n_bins, dtype=center.dtype, device=center.device)
        bin_centers = center[1:, :, None] + scale[1:, :, None] * grid.reshape(1, 1, n_bins)
        self.register_buffer("root_center", center[0].reshape(1, 1, 1, 3))
        self.register_buffer("root_scale", scale[0].reshape(1, 1, 1, 3))
        self.register_buffer("bin_centers", bin_centers)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.root_head.weight)
        nn.init.zeros_(self.root_head.bias)
        nn.init.zeros_(self.body_head.weight)
        nn.init.zeros_(self.body_head.bias)
        nn.init.zeros_(self.sensor_object_head.weight)
        nn.init.zeros_(self.sensor_object_head.bias)
        nn.init.zeros_(self.sensor_object_motion_head.weight)
        nn.init.zeros_(self.sensor_object_motion_head.bias)
        nn.init.zeros_(self.sensor_object_place_head.weight)
        nn.init.zeros_(self.sensor_object_place_head.bias)
        self.init_sensor_object_place_bias()
        nn.init.zeros_(self.acc_comp_head.weight)
        nn.init.zeros_(self.acc_comp_head.bias)

    def init_sensor_object_place_bias(self):
        if (
            self.sensor_object_candidate_scope == "none"
            or not self.sensor_object_place_sensor_names
            or self.sensor_object_place_init_default_logit == 0.0
        ):
            return
        with torch.no_grad():
            bias = self.sensor_object_place_head.bias.reshape(
                len(self.sensor_object_place_sensor_names), self.sensor_object_place_num_candidates
            )
            if self.sensor_object_candidate_scope == "hands_pelvis":
                for idx in range(min(bias.shape[0], bias.shape[1])):
                    bias[idx, idx] = self.sensor_object_place_init_default_logit
            else:
                bias[:, 0] = self.sensor_object_place_init_default_logit


    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.shape[1] != self.seq_len:
            raise ValueError(f"Expected sequence length {self.seq_len}, got {x.shape[1]}")
        h = self.input_proj(x) + self.pos_embed
        h = self.encoder(h)
        h = self.norm(h)
        sensor_object_residual = self.sensor_object_residual(h)
        sensor_object_motion = self.sensor_object_motion(h)
        sensor_object_place_logits = self.sensor_object_place_logits(h)
        acc_comp = self.acc_compensation_residual(h)
        h_pose = temporal_downsample_hidden(h, self.pose_downsample_factor)
        root_raw = self.root_head(h_pose).reshape(x.shape[0], h_pose.shape[1], 1, 3)
        root_pose = self.root_center + self.root_scale * torch.tanh(root_raw)
        body_logits = self.body_head(h_pose).reshape(x.shape[0], h_pose.shape[1], 23, 3, self.n_bins)
        root_pose = temporal_interpolate_tensor(root_pose, x.shape[1])
        body_logits = temporal_interpolate_tensor(body_logits, x.shape[1])
        return root_pose, body_logits, sensor_object_residual, sensor_object_motion, sensor_object_place_logits, acc_comp

    def sensor_object_residual(self, h):
        if not self.sensor_object_highfreq:
            return h.new_zeros(h.shape[0], h.shape[1], 24, 3)
        raw = self.sensor_object_head(h).reshape(h.shape[0], h.shape[1], 23, 3)
        body = self.sensor_object_limit_rad * torch.tanh(raw)
        root = body.new_zeros(body.shape[0], body.shape[1], 1, 3)
        residual = torch.cat([root, body], dim=2)
        if self.pose_downsample_factor > 1:
            residual = temporal_highpass_pose(residual, self.pose_downsample_factor)
        body = residual[:, :, 1:]
        norm = body.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = (self.sensor_object_limit_rad / norm).clamp(max=1.0)
        residual = torch.cat([residual[:, :, :1], body * scale], dim=2)
        return residual

    def sensor_object_motion(self, h):
        if not self.sensor_object_disentangle:
            return h.new_zeros(h.shape[0], h.shape[1], len(SENSORS), 6)
        pooled = h.mean(dim=1)
        raw = self.sensor_object_motion_head(pooled).reshape(h.shape[0], 1, len(SENSORS), 6)
        rot_unit = torch.tanh(raw[..., :3])
        rot_norm = rot_unit.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        rot = self.sensor_object_rot_limit_rad * rot_unit * (1.0 / rot_norm).clamp(max=1.0)
        trans = self.sensor_object_trans_limit_m * torch.tanh(raw[..., 3:6])
        return torch.cat([rot, trans], dim=-1).expand(-1, h.shape[1], -1, -1)

    def sensor_object_place_logits(self, h):
        if self.sensor_object_candidate_scope == "none" or not self.sensor_object_place_sensor_names:
            return None
        pooled = h.mean(dim=1)
        raw_active = self.sensor_object_place_head(pooled).reshape(
            h.shape[0], len(self.sensor_object_place_sensor_names), self.sensor_object_place_num_candidates
        )
        logits = h.new_zeros(h.shape[0], len(SENSORS), self.sensor_object_place_num_candidates)
        active_ids = sensor_object_active_sensor_ids(device=h.device, scope=self.sensor_object_candidate_scope)
        logits[:, active_ids] = raw_active
        _, candidate_mask = sensor_object_placement_tensors(self.sensor_object_candidate_scope, device=h.device)
        if not bool(candidate_mask.any()):
            return None
        return logits.masked_fill(~candidate_mask.reshape(1, len(SENSORS), self.sensor_object_place_num_candidates), -1e9)


    def compose_pose(self, pose, sensor_object_residual):
        if sensor_object_residual is None:
            return pose
        if pose.ndim == 5:
            return pose + sensor_object_residual.unsqueeze(1)
        return pose + sensor_object_residual

    def sensor_object_prior_loss(self, sensor_object_residual, sensor_object_motion=None):
        losses = []
        if self.sensor_object_highfreq:
            denom = self.sensor_object_limit_rad.clamp_min(1e-6)
            losses.append(((sensor_object_residual[:, :, 1:] / denom) ** 2).mean())
        if self.sensor_object_disentangle and sensor_object_motion is not None:
            rot, trans = sensor_object_motion_components(sensor_object_motion)
            rot_denom = self.sensor_object_rot_limit_rad.clamp_min(1e-6)
            trans_denom = self.sensor_object_trans_limit_m.clamp_min(1e-9)
            losses.append(0.5 * ((rot / rot_denom) ** 2).mean() + 0.5 * ((trans / trans_denom) ** 2).mean())
        if not losses:
            return sensor_object_residual.new_tensor(0.0)
        return torch.stack([loss.reshape(()) for loss in losses]).sum()

    def sensor_object_motion_prior_loss(self, sensor_object_motion=None):
        if not self.sensor_object_disentangle or sensor_object_motion is None:
            return self.sensor_object_rot_limit_rad.new_tensor(0.0)
        rot, trans = sensor_object_motion_components(sensor_object_motion)
        rot_denom = self.sensor_object_rot_limit_rad.clamp_min(1e-6)
        trans_denom = self.sensor_object_trans_limit_m.clamp_min(1e-9)
        return 0.5 * ((rot / rot_denom) ** 2).mean() + 0.5 * ((trans / trans_denom) ** 2).mean()

    def sensor_object_summary(self, sensor_object_residual, sensor_object_motion=None):
        out = {
            "sensor_object_residual_mean_deg": 0.0,
            "sensor_object_residual_p95_deg": 0.0,
            "sensor_object_residual_max_deg": 0.0,
            "sensor_object_delta_rot_mean_deg": 0.0,
            "sensor_object_delta_rot_p95_deg": 0.0,
            "sensor_object_delta_rot_max_deg": 0.0,
            "sensor_object_delta_trans_mean_cm": 0.0,
            "sensor_object_delta_trans_p95_cm": 0.0,
            "sensor_object_delta_trans_max_cm": 0.0,
        }
        if self.sensor_object_highfreq:
            deg = torch.rad2deg(sensor_object_residual[:, :, 1:].detach().norm(dim=-1))
            out.update({
                "sensor_object_residual_mean_deg": float(deg.mean()),
                "sensor_object_residual_p95_deg": float(torch.quantile(deg.reshape(-1).float(), 0.95)),
                "sensor_object_residual_max_deg": float(deg.max()),
            })
        if self.sensor_object_disentangle and sensor_object_motion is not None:
            rot, trans = sensor_object_motion_components(sensor_object_motion.detach())
            rot_deg = torch.rad2deg(rot.norm(dim=-1))
            trans_cm = 100.0 * trans.norm(dim=-1)
            out.update({
                "sensor_object_delta_rot_mean_deg": float(rot_deg.mean()),
                "sensor_object_delta_rot_p95_deg": float(torch.quantile(rot_deg.reshape(-1).float(), 0.95)),
                "sensor_object_delta_rot_max_deg": float(rot_deg.max()),
                "sensor_object_delta_trans_mean_cm": float(trans_cm.mean()),
                "sensor_object_delta_trans_p95_cm": float(torch.quantile(trans_cm.reshape(-1).float(), 0.95)),
                "sensor_object_delta_trans_max_cm": float(trans_cm.max()),
            })
        return out

    def sensor_object_placement_summary(self, sensor_object_place_logits):
        out = {
            "sensor_object_place_entropy_mean": 0.0,
            "sensor_object_place_max_prob_mean": 0.0,
        }
        probs, _, candidate_mask = sensor_object_place_probs(sensor_object_place_logits, self.sensor_object_candidate_scope)
        if probs is None:
            return out
        active = candidate_mask.any(dim=-1)
        active_count = int(active.sum().item())
        active_probs = probs[:, active].detach()
        active_mask = candidate_mask[active].reshape(1, active_count, probs.shape[-1])
        entropy = -(active_probs * active_probs.clamp_min(1e-8).log()).sum(dim=-1)
        denom = active_mask.to(active_probs.dtype).sum(dim=-1).clamp_min(2.0).log()
        entropy = entropy / denom
        out["sensor_object_place_entropy_mean"] = float(entropy.mean())
        out["sensor_object_place_max_prob_mean"] = float(active_probs.max(dim=-1).values.mean())
        return out

    def acc_compensation_residual(self, h):
        if not self.acc_compensation:
            return h.new_zeros(h.shape[0], h.shape[1], 6, 3)
        raw = self.acc_comp_head(h).reshape(h.shape[0], h.shape[1], 6, 3)
        comp = self.acc_comp_limit * torch.tanh(raw)
        if self.pose_downsample_factor > 1:
            comp = temporal_highpass_pose(comp, self.pose_downsample_factor)
        norm = comp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = (self.acc_comp_limit / norm).clamp(max=1.0)
        return comp * scale

    def acc_comp_prior_loss(self, acc_comp):
        if not self.acc_compensation:
            return acc_comp.new_tensor(0.0)
        denom = self.acc_comp_limit.clamp_min(1e-6)
        return ((acc_comp / denom) ** 2).mean()

    def acc_comp_barrier_loss(self, acc_comp, start_ratio=0.5, tail_fraction=0.01):
        if not self.acc_compensation:
            return acc_comp.new_tensor(0.0)
        denom = self.acc_comp_limit.clamp_min(1e-6)
        rel_norm = (acc_comp.norm(dim=-1) / denom).reshape(acc_comp.shape[0], -1)
        k = max(1, int(math.ceil(rel_norm.shape[1] * float(tail_fraction))))
        tail = torch.topk(rel_norm, k=k, dim=1).values
        excess = torch.relu(tail - float(start_ratio))
        return (excess * excess).mean()

    def acc_comp_summary(self, acc_comp):
        if not self.acc_compensation:
            return {
                "acc_comp_mean": 0.0,
                "acc_comp_p95": 0.0,
                "acc_comp_max": 0.0,
            }
        norm = acc_comp.detach().norm(dim=-1)
        return {
            "acc_comp_mean": float(norm.mean()),
            "acc_comp_p95": float(torch.quantile(norm.reshape(-1).float(), 0.95)),
            "acc_comp_max": float(norm.max()),
        }

    def body_from_weights(self, weights):
        return (weights * self.bin_centers.reshape(1, 1, 23, 3, self.n_bins)).sum(dim=-1)

    def expectation_pose(self, root_pose, body_logits):
        prob = torch.softmax(body_logits, dim=-1)
        body = self.body_from_weights(prob)
        return torch.cat([root_pose, body], dim=2), prob

    def mode_pose(self, root_pose, body_logits):
        ids = body_logits.argmax(dim=-1)
        centers = self.bin_centers.reshape(1, 1, 23, 3, self.n_bins).expand(*ids.shape, self.n_bins)
        body = torch.gather(centers, dim=-1, index=ids.unsqueeze(-1)).squeeze(-1)
        return torch.cat([root_pose, body], dim=2)

    def sample_poses(self, root_pose, body_logits, n_samples, tau_gumbel):
        logits = body_logits.unsqueeze(1).expand(-1, n_samples, -1, -1, -1, -1)
        weights = F.gumbel_softmax(logits, tau=tau_gumbel, hard=False, dim=-1)
        centers = self.bin_centers.reshape(1, 1, 1, 23, 3, self.n_bins)
        body = (weights * centers).sum(dim=-1)
        root = root_pose.unsqueeze(1).expand(-1, n_samples, -1, -1, -1)
        return torch.cat([root, body], dim=3), weights

    def effective_c_s(self, base_c_s):
        if self.mount_head is None:
            zero = base_c_s.new_tensor(0.0)
            return base_c_s, zero
        return self.mount_head(base_c_s), self.mount_head.prior_loss()


def distribution_entropy(prob):
    entropy = -(prob * prob.clamp_min(1e-8).log()).sum(dim=-1)
    return entropy / math.log(prob.shape[-1])


def scalar_entropy(prob):
    if prob is None:
        return 0.0
    return scalar_mean(distribution_entropy(prob))


def stage_for_epoch(epoch_1based, args):
    if epoch_1based <= args.stage_a_epochs:
        return "A_expectation", 0, args.tau_gumbel_start, args.tau_E_start
    if epoch_1based <= args.stage_a_epochs + args.stage_b_epochs:
        return "B_k4", 4, 1.0, args.tau_E_start
    if epoch_1based <= args.stage_a_epochs + args.stage_b_epochs + args.stage_c_epochs:
        return "C_k8", 8, 1.0, args.tau_E_start
    denom = max(1, args.epochs - args.stage_a_epochs - args.stage_b_epochs - args.stage_c_epochs)
    idx = epoch_1based - args.stage_a_epochs - args.stage_b_epochs - args.stage_c_epochs
    frac = min(1.0, max(0.0, idx / denom))
    tau_g = args.tau_gumbel_start + frac * (args.tau_gumbel_end - args.tau_gumbel_start)
    tau_e = args.tau_E_start + frac * (args.tau_E_end - args.tau_E_start)
    return "D_anneal", args.stage_d_samples, tau_g, tau_e


def softmin_loss(energy, tau_E):
    return (-float(tau_E) * torch.logsumexp(-energy / float(tau_E), dim=1)).mean()


def sample_select_loss(physics_energy, prior_energy, tau_E, prior_weight):
    select_energy = physics_energy.detach() + float(prior_weight) * prior_energy.detach()
    sample_weight = torch.softmax(-select_energy / float(tau_E), dim=1).detach()
    return (sample_weight * physics_energy).sum(dim=1).mean(), sample_weight


def combo_regularizer_weight(epoch_1based, args):
    if getattr(args, "combo_prior_mode", "additive") not in {"regularizer", "robust_regularizer", "anatomical_regularizer"}:
        return 0.0
    if float(getattr(args, "lambda_combo", 0.0)) == 0.0:
        return 0.0
    start = max(1, int(getattr(args, "combo_regularizer_start_epoch", 1)))
    if epoch_1based < start:
        return 0.0
    warmup = int(getattr(args, "combo_regularizer_warmup_epochs", 1))
    if warmup <= 0:
        return 1.0
    return min(1.0, max(0.0, float(epoch_1based - start + 1) / float(warmup)))


def train_epoch(model, loader, opt, device, c_s, seq_c_s_map, lower, upper, hinge_axis_rows, combo_prior, motion_prior, log_bin_prior, args, epoch_1based):
    model.train()
    stage, n_samples, tau_gumbel, tau_E = stage_for_epoch(epoch_1based, args)
    totals = defaultdict(float)
    counts = defaultdict(float)
    first_params = list(model.input_proj.parameters())
    last_params = (
        list(model.body_head.parameters())
        + list(model.root_head.parameters())
        + list(model.sensor_object_head.parameters())
        + list(model.sensor_object_motion_head.parameters())
        + list(model.sensor_object_place_head.parameters())
        + list(model.acc_comp_head.parameters())
    )
    current_lambda_acc = acc_lambda_for_epoch(epoch_1based, args.lambda_acc, args.acc_zero_epochs, args.acc_warmup_epochs)

    for batch_idx, batch in enumerate(loader, start=1):
        x = batch["features"].to(device)
        target_ori = batch["target_ori"].to(device)
        target_acc = batch["target_acc"].to(device)
        batch_size = x.shape[0]
        opt.zero_grad(set_to_none=True)
        root_pose, logits, sensor_object_residual, sensor_object_motion, sensor_object_place_logits, acc_comp = model(x)
        c_s_eff, mount_prior = effective_c_s_for_batch(model, c_s, batch, seq_c_s_map, device)
        expect_pose, prob = model.expectation_pose(root_pose, logits)
        expect_pose = model.compose_pose(expect_pose, sensor_object_residual)
        expect_pose.retain_grad()
        sensor_object_prior = model.sensor_object_prior_loss(sensor_object_residual, sensor_object_motion)
        sensor_object_motion_prior = model.sensor_object_motion_prior_loss(sensor_object_motion)
        sensor_object_place_summary = model.sensor_object_placement_summary(sensor_object_place_logits)
        acc_comp_prior = model.acc_comp_prior_loss(acc_comp)
        acc_comp_barrier = model.acc_comp_barrier_loss(
            acc_comp,
            start_ratio=args.acc_comp_barrier_start,
            tail_fraction=args.acc_comp_barrier_tail_fraction,
        )
        acc_comp_mid = acc_comp[:, 1:-1]

        if n_samples <= 0:
            energy, parts = total_energy_per_item(
                expect_pose,
                target_ori,
                target_acc,
                c_s_eff,
                lower,
                upper,
                hinge_axis_rows,
                combo_prior,
                motion_prior,
                prob,
                log_bin_prior,
                args,
                lambda_acc=current_lambda_acc,
                acc_comp_mid=acc_comp_mid,
                sensor_object_motion=sensor_object_motion,
                sensor_object_place_logits=sensor_object_place_logits,
            )
            loss = energy.mean()
            sample_select_weight_mean = 0.0
            sample_select_weight_max = 0.0
        else:
            samples, weights = model.sample_poses(root_pose, logits, n_samples=n_samples, tau_gumbel=tau_gumbel)
            samples = model.compose_pose(samples, sensor_object_residual)
            flat_samples = samples.reshape(batch_size * n_samples, samples.shape[2], 24, 3)
            flat_weights = weights.reshape(batch_size * n_samples, weights.shape[2], 23, 3, args.n_bins)
            target_rep = target_ori.repeat_interleave(n_samples, dim=0)
            target_acc_rep = target_acc.repeat_interleave(n_samples, dim=0)
            acc_comp_mid_rep = acc_comp_mid.repeat_interleave(n_samples, dim=0)
            c_s_eff_rep = c_s_eff.repeat_interleave(n_samples, dim=0) if c_s_eff.ndim == 4 else c_s_eff
            energy, parts = total_energy_per_item(
                flat_samples,
                target_rep,
                target_acc_rep,
                c_s_eff_rep,
                lower,
                upper,
                hinge_axis_rows,
                combo_prior,
                motion_prior,
                flat_weights,
                log_bin_prior,
                args,
                lambda_acc=current_lambda_acc,
                acc_comp_mid=acc_comp_mid_rep,
                sensor_object_motion=sensor_object_motion.repeat_interleave(n_samples, dim=0),
                sensor_object_place_logits=None if sensor_object_place_logits is None else sensor_object_place_logits.repeat_interleave(n_samples, dim=0),
            )
            energy_by_sample = energy.reshape(batch_size, n_samples)
            if args.combo_prior_mode == "sample_select" and args.lambda_combo != 0.0:
                combo_by_sample = parts["e_combo"].reshape(batch_size, n_samples)
                loss, sample_weight = sample_select_loss(
                    energy_by_sample,
                    combo_by_sample,
                    tau_E=tau_E,
                    prior_weight=args.lambda_combo,
                )
                sample_select_weight_mean = float(sample_weight.mean())
                sample_select_weight_max = float(sample_weight.max(dim=1).values.mean())
            else:
                loss = softmin_loss(energy_by_sample, tau_E)
                sample_select_weight_mean = 1.0 / float(max(1, n_samples))
                sample_select_weight_max = float("nan")
        combo_reg_weight = combo_regularizer_weight(epoch_1based, args)
        combo_regularizer = combo_regularizer_energy_per_item(expect_pose, combo_prior, args)
        combo_regularizer_loss = combo_regularizer.mean()
        combo_regularizer_effective_loss = (
            float(args.lambda_combo) * float(combo_reg_weight) * combo_regularizer_loss
        )
        if combo_reg_weight > 0:
            loss = loss + combo_regularizer_effective_loss
        if args.lambda_mount_prior > 0:
            loss = loss + args.lambda_mount_prior * mount_prior
        if args.lambda_sensor_object_prior > 0:
            loss = loss + args.lambda_sensor_object_prior * sensor_object_prior
        if args.lambda_sensor_object_motion_prior > 0:
            loss = loss + args.lambda_sensor_object_motion_prior * sensor_object_motion_prior
        if args.lambda_acc_comp_prior > 0:
            loss = loss + args.lambda_acc_comp_prior * acc_comp_prior
        if args.lambda_acc_comp_barrier > 0:
            loss = loss + args.lambda_acc_comp_barrier * acc_comp_barrier

        loss.backward()
        pose_grad = 0.0 if expect_pose.grad is None else float(expect_pose.grad.detach().norm())
        first_grad = grad_norm(first_params)
        last_grad = grad_norm(last_params)
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        totals["loss_total"] += float(loss.detach()) * batch_size
        counts["loss_total"] += batch_size
        totals["entropy"] += scalar_entropy(prob) * batch_size
        counts["entropy"] += batch_size
        totals["pred_pose_grad_norm"] += pose_grad * batch_size
        counts["pred_pose_grad_norm"] += batch_size
        totals["first_layer_grad_norm"] += first_grad * batch_size
        counts["first_layer_grad_norm"] += batch_size
        totals["last_layer_grad_norm"] += last_grad * batch_size
        counts["last_layer_grad_norm"] += batch_size
        totals["e_mount_prior"] += float(mount_prior.detach()) * batch_size
        counts["e_mount_prior"] += batch_size
        totals["e_sensor_object_prior"] += float(sensor_object_prior.detach()) * batch_size
        counts["e_sensor_object_prior"] += batch_size
        totals["e_sensor_object_motion_prior"] += float(sensor_object_motion_prior.detach()) * batch_size
        counts["e_sensor_object_motion_prior"] += batch_size
        totals["lambda_acc"] += float(current_lambda_acc) * batch_size
        counts["lambda_acc"] += batch_size
        totals["e_acc_comp_prior"] += float(acc_comp_prior.detach()) * batch_size
        counts["e_acc_comp_prior"] += batch_size
        totals["e_acc_comp_barrier"] += float(acc_comp_barrier.detach()) * batch_size
        counts["e_acc_comp_barrier"] += batch_size
        totals["sample_select_weight_mean"] += sample_select_weight_mean * batch_size
        counts["sample_select_weight_mean"] += batch_size
        totals["sample_select_weight_max"] += sample_select_weight_max * batch_size
        counts["sample_select_weight_max"] += batch_size
        totals["combo_regularizer_weight"] += float(combo_reg_weight) * batch_size
        counts["combo_regularizer_weight"] += batch_size
        totals["combo_regularizer_loss"] += float(combo_regularizer_loss.detach()) * batch_size
        counts["combo_regularizer_loss"] += batch_size
        totals["combo_regularizer_effective_loss"] += float(combo_regularizer_effective_loss.detach()) * batch_size
        counts["combo_regularizer_effective_loss"] += batch_size
        for key, value in model.sensor_object_summary(sensor_object_residual, sensor_object_motion).items():
            totals[key] += value * batch_size
            counts[key] += batch_size
        for key, value in sensor_object_place_summary.items():
            totals[key] += value * batch_size
            counts[key] += batch_size
        for key, value in model.acc_comp_summary(acc_comp).items():
            totals[key] += value * batch_size
            counts[key] += batch_size
        if model.mount_head is not None:
            delta_norm = torch.rad2deg(model.mount_head.delta_axis_angle().detach().norm(dim=-1)).mean()
            totals["mount_delta_norm_deg"] += float(delta_norm) * batch_size
            counts["mount_delta_norm_deg"] += batch_size
        for key, value in parts.items():
            totals[key] += scalar_mean(value) * batch_size
            counts[key] += batch_size

        if args.progress_every > 0 and (batch_idx == 1 or batch_idx % args.progress_every == 0 or batch_idx == len(loader)):
            print(
                f"  train epoch={epoch_1based:03d} batch={batch_idx}/{len(loader)} "
                f"stage={stage} K={n_samples} loss={float(loss.detach()):.5f} "
                f"ori={scalar_mean(parts['e_ori']):.5f} acc={scalar_mean(parts['e_acc']):.5f} "
                f"lam_acc={current_lambda_acc:.5f} entropy={scalar_entropy(prob):.3f}",
                flush=True,
            )

    row = {key: (totals[key] / counts[key] if counts[key] else float("nan")) for key in totals}
    row.update({"stage": stage, "num_samples": n_samples, "tau_gumbel": tau_gumbel, "tau_E": tau_E})
    return row


def pose_error_vectors(
    pose,
    gt_pose,
    target_ori,
    c_s,
    sensor_object_motion=None,
    sensor_object_place_logits=None,
    placement_scope="none",
):
    metrics = compute_metrics(pose, gt_pose, target_ori, c_s)
    if sensor_object_motion is not None or sensor_object_place_logits is not None:
        sensor_err = torch.rad2deg(
            sensor_orientation_error_tensor(
                pose,
                target_ori,
                c_s,
                sensor_object_motion=sensor_object_motion,
                sensor_object_place_logits=sensor_object_place_logits,
                placement_scope=placement_scope,
            )
        )
        metrics = dict(metrics)
        metrics["sensor_ori_err_deg"] = sensor_err
    local = metrics["local_err_deg"]
    return metrics, {
        "pose": local.mean(dim=(1, 2)),
        "body": local[:, :, 1:].mean(dim=(1, 2)),
        "root": local[:, :, 0].mean(dim=1),
        "sensor_ori": metrics["sensor_ori_err_deg"].mean(dim=(1, 2)),
    }


def evaluate_loader(model, loader, device, c_s, seq_c_s_map, lower, upper, hinge_axis_rows, combo_prior, motion_prior, log_bin_prior, args, eval_samples=None):
    model.eval()
    rows = []
    joint_error_chunks = []
    joint_var_chunks = []
    right_ids = {name: SMPL_JOINT_NAMES.index(name) for name in RIGHT_ARM_JOINTS}
    if eval_samples is None:
        eval_samples = args.eval_samples
    totals = defaultdict(float)
    counts = defaultdict(float)

    with torch.no_grad():
        for batch in loader:
            x = batch["features"].to(device)
            gt_pose = batch["gt_pose"].to(device)
            target_ori = batch["target_ori"].to(device)
            target_acc = batch["target_acc"].to(device)
            batch_size = x.shape[0]
            root_pose, logits, sensor_object_residual, sensor_object_motion, sensor_object_place_logits, acc_comp = model(x)
            c_s_eff, mount_prior = effective_c_s_for_batch(model, c_s, batch, seq_c_s_map, device)
            expect_pose, prob = model.expectation_pose(root_pose, logits)
            mode_pose = model.mode_pose(root_pose, logits)
            expect_pose = model.compose_pose(expect_pose, sensor_object_residual)
            mode_pose = model.compose_pose(mode_pose, sensor_object_residual)
            sensor_object_prior = model.sensor_object_prior_loss(sensor_object_residual, sensor_object_motion)
            sensor_object_motion_prior = model.sensor_object_motion_prior_loss(sensor_object_motion)
            sensor_object_summary = model.sensor_object_summary(sensor_object_residual, sensor_object_motion)
            sensor_object_place_summary = model.sensor_object_placement_summary(sensor_object_place_logits)
            acc_comp_prior = model.acc_comp_prior_loss(acc_comp)
            acc_comp_barrier = model.acc_comp_barrier_loss(
                acc_comp,
                start_ratio=args.acc_comp_barrier_start,
                tail_fraction=args.acc_comp_barrier_tail_fraction,
            )
            acc_comp_summary = model.acc_comp_summary(acc_comp)
            acc_comp_mid = acc_comp[:, 1:-1]
            expect_metrics, expect_vec = pose_error_vectors(expect_pose, gt_pose, target_ori, c_s_eff, sensor_object_motion=sensor_object_motion, sensor_object_place_logits=sensor_object_place_logits if getattr(args, "sensor_object_place_affects_orientation", False) else None, placement_scope=args.sensor_object_candidate_scope)
            mode_metrics, mode_vec = pose_error_vectors(mode_pose, gt_pose, target_ori, c_s_eff, sensor_object_motion=sensor_object_motion, sensor_object_place_logits=sensor_object_place_logits if getattr(args, "sensor_object_place_affects_orientation", False) else None, placement_scope=args.sensor_object_candidate_scope)
            expect_eval_vec = expect_vec
            mode_eval_vec = mode_vec
            expect_eval_local = expect_metrics["local_err_deg"]
            expect_mirror_vec = None
            mode_mirror_vec = None
            expect_use_mirror = torch.zeros(batch_size, device=device, dtype=torch.bool)
            mode_use_mirror = torch.zeros(batch_size, device=device, dtype=torch.bool)
            if getattr(args, "eval_lr_mirror", False):
                expect_mirror_metrics, expect_mirror_vec = mirror_pose_error_vectors(expect_pose, gt_pose)
                _, mode_mirror_vec = mirror_pose_error_vectors(mode_pose, gt_pose)
                expect_use_mirror = expect_mirror_vec["pose"] < expect_vec["pose"]
                mode_use_mirror = mode_mirror_vec["pose"] < mode_vec["pose"]
                if getattr(args, "eval_lr_mirror_best", False):
                    expect_eval_vec = choose_eval_vec(expect_vec, expect_mirror_vec, expect_use_mirror)
                    mode_eval_vec = choose_eval_vec(mode_vec, mode_mirror_vec, mode_use_mirror)
                    selector = expect_use_mirror.reshape(batch_size, 1, 1)
                    expect_eval_local = torch.where(selector, expect_mirror_metrics["local_err_deg"], expect_metrics["local_err_deg"])
                expect_eval_vec["sensor_ori"] = expect_vec["sensor_ori"]
                mode_eval_vec["sensor_ori"] = mode_vec["sensor_ori"]
            target_acc_mid = target_acc[:, 1:-1]
            gravity_vector = parse_vector3(args.gravity_vector, device, expect_pose.dtype)
            expect_acc = acceleration_prediction(expect_pose, c_s=c_s_eff, acc_comp_mid=acc_comp_mid, fps=args.fps, acc_frame=args.acc_frame, gravity_vector=gravity_vector, sensor_object_motion=sensor_object_motion, sensor_object_place_logits=sensor_object_place_logits if getattr(args, "sensor_object_place_affects_orientation", False) else None, placement_scope=args.sensor_object_candidate_scope)
            mode_acc = acceleration_prediction(mode_pose, c_s=c_s_eff, acc_comp_mid=acc_comp_mid, fps=args.fps, acc_frame=args.acc_frame, gravity_vector=gravity_vector, sensor_object_motion=sensor_object_motion, sensor_object_place_logits=sensor_object_place_logits, placement_scope=args.sensor_object_candidate_scope)
            expect_acc_row = acc_metrics(expect_acc, target_acc_mid)
            mode_acc_row = acc_metrics(mode_acc, target_acc_mid)
            expect_acc_items = acc_metric_tensors(expect_acc, target_acc_mid)
            mode_acc_items = acc_metric_tensors(mode_acc, target_acc_mid)
            expect_acc_loss = robust_clipped_huber(expect_acc - target_acc_mid, clip=args.acc_clip, delta=args.acc_huber_delta)
            mode_acc_loss = robust_clipped_huber(mode_acc - target_acc_mid, clip=args.acc_clip, delta=args.acc_huber_delta)
            entropy = torch.zeros(batch_size, device=device) if prob is None else distribution_entropy(prob).mean(dim=(1, 2, 3))
            combo_e = combo_energy_per_item(expect_pose, combo_prior)
            ori_e_for_gate = sensor_orientation_energy_per_item(expect_pose, target_ori, c_s_eff, sensor_object_motion=sensor_object_motion, sensor_object_place_logits=sensor_object_place_logits, placement_scope=args.sensor_object_candidate_scope)
            combo_gate = combo_gate_from_ori(ori_e_for_gate, args)
            combo_effective = combo_gate * combo_e
            vel_prior_e, pose_accel_prior_e = motion_prior_energy_per_item(expect_pose, motion_prior)
            bin_prior_e = bin_prior_energy_per_item(prob, log_bin_prior)
            if bin_prior_e is None:
                bin_prior_e = torch.zeros(batch_size, device=device)

            if eval_samples > 0:
                samples, _ = model.sample_poses(root_pose, logits, n_samples=eval_samples, tau_gumbel=args.eval_tau_gumbel)
                samples = model.compose_pose(samples, sensor_object_residual)
                flat_samples = samples.reshape(batch_size * eval_samples, samples.shape[2], 24, 3)
                gt_rep = gt_pose.repeat_interleave(eval_samples, dim=0)
                ori_rep = target_ori.repeat_interleave(eval_samples, dim=0)
                acc_rep = target_acc.repeat_interleave(eval_samples, dim=0)
                acc_comp_mid_rep = acc_comp_mid.repeat_interleave(eval_samples, dim=0)
                c_s_eff_rep = c_s_eff.repeat_interleave(eval_samples, dim=0) if c_s_eff.ndim == 4 else c_s_eff
                place_rep = None if sensor_object_place_logits is None else sensor_object_place_logits.repeat_interleave(eval_samples, dim=0)
                sample_metrics, sample_vec = pose_error_vectors(flat_samples, gt_rep, ori_rep, c_s_eff_rep, sensor_object_motion=sensor_object_motion.repeat_interleave(eval_samples, dim=0), sensor_object_place_logits=place_rep if getattr(args, "sensor_object_place_affects_orientation", False) else None, placement_scope=args.sensor_object_candidate_scope)
                sample_pose = sample_vec["pose"].reshape(batch_size, eval_samples)
                sample_sensor = sample_vec["sensor_ori"].reshape(batch_size, eval_samples)
                sample_acc_pred = acceleration_prediction(flat_samples, c_s=c_s_eff_rep, acc_comp_mid=acc_comp_mid_rep, fps=args.fps, acc_frame=args.acc_frame, gravity_vector=gravity_vector, sensor_object_motion=sensor_object_motion.repeat_interleave(eval_samples, dim=0), sensor_object_place_logits=place_rep, placement_scope=args.sensor_object_candidate_scope)
                sample_acc_energy = robust_clipped_huber_per_item(
                    sample_acc_pred - acc_rep[:, 1:-1],
                    clip=args.acc_clip,
                    delta=args.acc_huber_delta,
                ).reshape(batch_size, eval_samples)
                best_sample_pose = sample_pose.min(dim=1).values
                mean_sample_pose = sample_pose.mean(dim=1)
                best_sample_sensor = sample_sensor.min(dim=1).values
                best_sample_acc_loss = sample_acc_energy.min(dim=1).values
                sample_var_joint = samples.var(dim=1, unbiased=False).sum(dim=-1).mean(dim=1).sqrt()
                sample_var_mean = sample_var_joint.mean(dim=1)
            else:
                best_sample_pose = expect_eval_vec["pose"]
                mean_sample_pose = expect_eval_vec["pose"]
                best_sample_sensor = expect_vec["sensor_ori"]
                best_sample_acc_loss = robust_clipped_huber_per_item(
                    expect_acc - target_acc_mid,
                    clip=args.acc_clip,
                    delta=args.acc_huber_delta,
                )
                sample_var_joint = torch.zeros(batch_size, 24, device=device)
                sample_var_mean = torch.zeros(batch_size, device=device)

            joint_err = expect_eval_local.mean(dim=1)
            joint_error_chunks.append(joint_err.detach().cpu())
            joint_var_chunks.append(sample_var_joint.detach().cpu())

            for i in range(batch_size):
                row = {
                    "sequence": batch["seq_name"][i],
                    "window_start": int(batch["start"][i]),
                    "window_end": int(batch["end"][i]),
                    "expected_pose_error_deg": float(expect_eval_vec["pose"][i]),
                    "expected_body_error_deg": float(expect_eval_vec["body"][i]),
                    "expected_root_error_deg": float(expect_eval_vec["root"][i]),
                    "expected_pose_error_raw_deg": float(expect_vec["pose"][i]),
                    "expected_lr_mirror_used": int(bool(expect_use_mirror[i])),
                    "mode_pose_error_deg": float(mode_eval_vec["pose"][i]),
                    "best_sample_pose_error_deg": float(best_sample_pose[i]),
                    "mean_sample_pose_error_deg": float(mean_sample_pose[i]),
                    "expected_sensor_ori_error_deg": float(expect_vec["sensor_ori"][i]),
                    "best_sample_sensor_ori_error_deg": float(best_sample_sensor[i]),
                    "expected_acc_loss": float(expect_acc_loss),
                    "mode_acc_loss": float(mode_acc_loss),
                    "best_sample_acc_loss": float(best_sample_acc_loss[i]),
                    "expected_acc_mae": float(expect_acc_items["mae"][i]),
                    "expected_acc_rmse": float(expect_acc_items["rmse"][i]),
                    "expected_acc_max_abs": float(expect_acc_items["max_abs"][i]),
                    "mode_acc_mae": float(mode_acc_items["mae"][i]),
                    "mode_acc_rmse": float(mode_acc_items["rmse"][i]),
                    "combo_prior_loss": float(combo_e[i]),
                    "combo_prior_gate": float(combo_gate[i]),
                    "combo_prior_effective_loss": float(combo_effective[i]),
                    "bin_prior_nll": float(bin_prior_e[i]),
                    "vel_prior_nll": float(vel_prior_e[i]),
                    "pose_accel_prior_nll": float(pose_accel_prior_e[i]),
                    "mount_prior_loss": float(mount_prior),
                    "sensor_object_prior_loss": float(sensor_object_prior),
                    "sensor_object_motion_prior_loss": float(sensor_object_motion_prior),
                    "acc_comp_prior_loss": float(acc_comp_prior),
                    "acc_comp_barrier_loss": float(acc_comp_barrier),
                    "entropy": float(entropy[i]),
                    "sample_variance": float(sample_var_mean[i]),
                }
                for key, value in sensor_object_summary.items():
                    row[key] = value
                for key, value in sensor_object_place_summary.items():
                    row[key] = value
                for key, value in acc_comp_summary.items():
                    row[key] = value
                for name, jid in right_ids.items():
                    row[f"{name}_expected_error_deg"] = float(joint_err[i, jid])
                    row[f"{name}_uncertainty"] = float(sample_var_joint[i, jid])
                if expect_mirror_vec is not None:
                    row["expected_pose_error_mirror_deg"] = float(expect_mirror_vec["pose"][i])
                    row["expected_pose_error_mirror_best_deg"] = float(torch.minimum(expect_vec["pose"][i], expect_mirror_vec["pose"][i]))
                    row["mode_pose_error_raw_deg"] = float(mode_vec["pose"][i])
                    row["mode_pose_error_mirror_deg"] = float(mode_mirror_vec["pose"][i])
                    row["mode_pose_error_mirror_best_deg"] = float(torch.minimum(mode_vec["pose"][i], mode_mirror_vec["pose"][i]))
                    row["mode_lr_mirror_used"] = int(bool(mode_use_mirror[i]))
                rows.append(row)

            for key in [
                ("expected_pose_error_deg", expect_eval_vec["pose"]),
                ("expected_body_error_deg", expect_eval_vec["body"]),
                ("expected_pose_error_raw_deg", expect_vec["pose"]),
                ("expected_lr_mirror_used", expect_use_mirror.float()),
                ("mode_pose_error_deg", mode_eval_vec["pose"]),
                ("best_sample_pose_error_deg", best_sample_pose),
                ("mean_sample_pose_error_deg", mean_sample_pose),
                ("expected_sensor_ori_error_deg", expect_vec["sensor_ori"]),
                ("best_sample_sensor_ori_error_deg", best_sample_sensor),
                ("expected_acc_loss", expect_acc_loss.expand(batch_size)),
                ("mode_acc_loss", mode_acc_loss.expand(batch_size)),
                ("best_sample_acc_loss", best_sample_acc_loss),
                ("expected_acc_mae", torch.as_tensor(expect_acc_row["acc_mae"], device=device).expand(batch_size)),
                ("expected_acc_rmse", torch.as_tensor(expect_acc_row["acc_rmse"], device=device).expand(batch_size)),
                ("expected_acc_max_abs", torch.as_tensor(expect_acc_row["acc_max_abs"], device=device).expand(batch_size)),
                ("mode_acc_mae", torch.as_tensor(mode_acc_row["acc_mae"], device=device).expand(batch_size)),
                ("mode_acc_rmse", torch.as_tensor(mode_acc_row["acc_rmse"], device=device).expand(batch_size)),
                ("combo_prior_loss", combo_e),
                ("combo_prior_gate", combo_gate),
                ("combo_prior_effective_loss", combo_effective),
                ("bin_prior_nll", bin_prior_e),
                ("vel_prior_nll", vel_prior_e),
                ("pose_accel_prior_nll", pose_accel_prior_e),
                ("mount_prior_loss", mount_prior.expand(batch_size)),
                ("sensor_object_prior_loss", sensor_object_prior.expand(batch_size)),
                ("sensor_object_motion_prior_loss", sensor_object_motion_prior.expand(batch_size)),
                ("acc_comp_prior_loss", acc_comp_prior.expand(batch_size)),
                ("acc_comp_barrier_loss", acc_comp_barrier.expand(batch_size)),
                ("entropy", entropy),
                ("sample_variance", sample_var_mean),
            ]:
                totals[key[0]] += float(key[1].mean()) * batch_size
                counts[key[0]] += batch_size
            if expect_mirror_vec is not None:
                mirror_items = [
                    ("expected_pose_error_mirror_deg", expect_mirror_vec["pose"]),
                    ("expected_pose_error_mirror_best_deg", torch.minimum(expect_vec["pose"], expect_mirror_vec["pose"])),
                    ("mode_pose_error_raw_deg", mode_vec["pose"]),
                    ("mode_pose_error_mirror_deg", mode_mirror_vec["pose"]),
                    ("mode_pose_error_mirror_best_deg", torch.minimum(mode_vec["pose"], mode_mirror_vec["pose"])),
                    ("mode_lr_mirror_used", mode_use_mirror.float()),
                ]
                for item_key, item_value in mirror_items:
                    totals[item_key] += float(item_value.mean()) * batch_size
                    counts[item_key] += batch_size
            for key, value in sensor_object_summary.items():
                totals[key] += value * batch_size
                counts[key] += batch_size
            for key, value in sensor_object_place_summary.items():
                totals[key] += value * batch_size
                counts[key] += batch_size
            for key, value in acc_comp_summary.items():
                totals[key] += value * batch_size
                counts[key] += batch_size

    summary = {key: totals[key] / counts[key] for key in totals}
    joint_errors = torch.cat(joint_error_chunks, dim=0)
    joint_vars = torch.cat(joint_var_chunks, dim=0)
    per_joint_rows = []
    for jid, name in enumerate(SMPL_JOINT_NAMES):
        err = joint_errors[:, jid]
        var = joint_vars[:, jid]
        if float(var.std(unbiased=False)) > 1e-8 and float(err.std(unbiased=False)) > 1e-8:
            corr = float(torch.corrcoef(torch.stack([var, err]))[0, 1])
        else:
            corr = float("nan")
        per_joint_rows.append(
            {
                "joint_id": jid,
                "joint_name": name,
                "mean_expected_error_deg": float(err.mean()),
                "mean_sample_uncertainty": float(var.mean()),
                "uncertainty_error_corr": corr,
            }
        )
    return summary, rows, per_joint_rows


def calibration_rows(window_rows, n_bins=5):
    pairs = sorted((r["sample_variance"], r["expected_pose_error_deg"]) for r in window_rows)
    if not pairs:
        return []
    rows = []
    for b in range(n_bins):
        start = int(round(b * len(pairs) / n_bins))
        end = int(round((b + 1) * len(pairs) / n_bins))
        chunk = pairs[start:end]
        if not chunk:
            continue
        rows.append(
            {
                "bin": b,
                "count": len(chunk),
                "uncertainty_min": chunk[0][0],
                "uncertainty_max": chunk[-1][0],
                "mean_uncertainty": sum(x for x, _ in chunk) / len(chunk),
                "mean_expected_pose_error_deg": sum(y for _, y in chunk) / len(chunk),
            }
        )
    return rows


def uncertainty_error_corr(window_rows):
    if len(window_rows) < 2:
        return float("nan")
    x = torch.as_tensor([r["sample_variance"] for r in window_rows], dtype=torch.float32)
    y = torch.as_tensor([r["expected_pose_error_deg"] for r in window_rows], dtype=torch.float32)
    if float(x.std(unbiased=False)) < 1e-8 or float(y.std(unbiased=False)) < 1e-8:
        return float("nan")
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


def build_windows_with_offset(sequences, sequence_names, window_len, stride, offset=0):
    offset = int(max(0, offset))
    if offset == 0:
        return build_windows(sequences, sequence_names, window_len, stride)
    windows = []
    name_to_idx = {seq.name: i for i, seq in enumerate(sequences)}
    for name in sequence_names:
        seq_idx = name_to_idx[name]
        seq = sequences[seq_idx]
        if seq.num_frames < window_len:
            continue
        last_start = seq.num_frames - window_len
        first_start = min(offset, last_start)
        starts = list(range(first_start, last_start + 1, stride))
        if not starts or starts[-1] != last_start:
            starts.append(last_start)
        for start in starts:
            windows.append(WindowSpec(seq_idx=seq_idx, start=start, end=start + window_len))
    return windows


def score_window_gt_decoder_quality(sequences, windows, c_s, device, batch_size):
    loader = DataLoader(
        WindowDataset(sequences, windows),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
    )
    rows = []
    with torch.no_grad():
        for batch in loader:
            gt_pose = batch["gt_pose"].to(device)
            target_ori = batch["target_ori"].to(device)
            pred_imu, _ = pred_imu_from_pose(gt_pose, c_s)
            err = torch.rad2deg(geodesic_rad(pred_imu, target_ori))
            mean_err = err.mean(dim=(1, 2))
            max_sensor_err = err.mean(dim=1).amax(dim=1)
            per_sensor = err.mean(dim=1)
            for i in range(gt_pose.shape[0]):
                row = {
                    "sequence": batch["seq_name"][i],
                    "window_start": int(batch["start"][i]),
                    "window_end": int(batch["end"][i]),
                    "gt_decoder_ori_error_deg": float(mean_err[i]),
                    "gt_decoder_max_sensor_ori_error_deg": float(max_sensor_err[i]),
                }
                for sensor_idx, sensor_name in enumerate(SENSORS):
                    row[f"{sensor_name}_gt_decoder_ori_error_deg"] = float(per_sensor[i, sensor_idx])
                rows.append(row)
    return rows


def filter_windows_by_quality(windows, quality_rows, max_deg=0.0, keep_quantile=1.0):
    if len(windows) != len(quality_rows):
        raise ValueError(f"Window/quality mismatch: {len(windows)} windows vs {len(quality_rows)} rows")
    scores = torch.as_tensor([row["gt_decoder_ori_error_deg"] for row in quality_rows], dtype=torch.float32)
    thresholds = []
    if max_deg and max_deg > 0:
        thresholds.append(float(max_deg))
    if keep_quantile and keep_quantile < 1.0:
        q = min(1.0, max(0.0, float(keep_quantile)))
        thresholds.append(float(torch.quantile(scores, q)))
    threshold = min(thresholds) if thresholds else float("inf")
    kept = [(window, row) for window, row in zip(windows, quality_rows) if row["gt_decoder_ori_error_deg"] <= threshold]
    if not kept:
        best_idx = int(torch.argmin(scores))
        kept = [(windows[best_idx], quality_rows[best_idx])]
    return [item[0] for item in kept], [item[1] for item in kept], threshold


def summarize_quality(rows):
    if not rows:
        return {}
    scores = torch.as_tensor([row["gt_decoder_ori_error_deg"] for row in rows], dtype=torch.float32)
    return {
        "count": len(rows),
        "mean_gt_decoder_ori_error_deg": float(scores.mean()),
        "median_gt_decoder_ori_error_deg": float(scores.median()),
        "p75_gt_decoder_ori_error_deg": float(torch.quantile(scores, 0.75)),
        "p90_gt_decoder_ori_error_deg": float(torch.quantile(scores, 0.90)),
        "max_gt_decoder_ori_error_deg": float(scores.max()),
    }


def percentile_value(x, q):
    if x.numel() == 0:
        return float("nan")
    return float(torch.quantile(x.reshape(-1).float(), float(q)))


def score_window_imu_quality(sequences, windows):
    rows = []
    eye = torch.eye(3, dtype=torch.float32)
    for spec in windows:
        seq = sequences[spec.seq_idx]
        ori = seq.target_ori[spec.start : spec.end].detach().cpu()
        acc = seq.acc[spec.start : spec.end].detach().cpu()
        finite = torch.isfinite(ori).all() and torch.isfinite(acc).all()
        rt_r = ori.transpose(-1, -2) @ ori
        orth = (rt_r - eye.reshape(1, 1, 3, 3)).norm(dim=(-2, -1))
        det_dev = (torch.det(ori) - 1.0).abs()
        if ori.shape[0] > 1:
            ori_jump = torch.rad2deg(geodesic_rad(ori[1:], ori[:-1]))
            acc_jump = (acc[1:] - acc[:-1]).norm(dim=-1)
        else:
            ori_jump = torch.zeros(1, ori.shape[1])
            acc_jump = torch.zeros(1, acc.shape[1])
        if acc.shape[0] > 2:
            acc_jerk = (acc[2:] - 2.0 * acc[1:-1] + acc[:-2]).norm(dim=-1)
        else:
            acc_jerk = torch.zeros(1, acc.shape[1])
        acc_norm = acc.norm(dim=-1)
        row = {
            "sequence": seq.name,
            "window_start": int(spec.start),
            "window_end": int(spec.end),
            "finite": int(bool(finite)),
            "rot_orth_mean": float(orth.mean()),
            "rot_orth_max": float(orth.max()),
            "rot_det_dev_mean": float(det_dev.mean()),
            "rot_det_dev_max": float(det_dev.max()),
            "ori_jump_p95_deg": percentile_value(ori_jump, 0.95),
            "ori_jump_p99_deg": percentile_value(ori_jump, 0.99),
            "ori_jump_max_deg": float(ori_jump.max()),
            "acc_norm_p95": percentile_value(acc_norm, 0.95),
            "acc_norm_p99": percentile_value(acc_norm, 0.99),
            "acc_norm_max": float(acc_norm.max()),
            "acc_jump_p95": percentile_value(acc_jump, 0.95),
            "acc_jump_p99": percentile_value(acc_jump, 0.99),
            "acc_jump_max": float(acc_jump.max()),
            "acc_jerk_p95": percentile_value(acc_jerk, 0.95),
            "acc_jerk_p99": percentile_value(acc_jerk, 0.99),
            "acc_jerk_max": float(acc_jerk.max()),
        }
        sensor_names = list(SENSORS)
        for sensor_idx, sensor_name in enumerate(sensor_names):
            row[f"{sensor_name}_ori_jump_p99"] = percentile_value(ori_jump[:, sensor_idx], 0.99)
            row[f"{sensor_name}_acc_norm_p99"] = percentile_value(acc_norm[:, sensor_idx], 0.99)
            row[f"{sensor_name}_acc_jump_p99"] = percentile_value(acc_jump[:, sensor_idx], 0.99)
        pelvis = ori[:, sensor_names.index("Pelvis")]
        for sensor_idx, sensor_name in enumerate(sensor_names):
            if sensor_name == "Pelvis":
                continue
            rel_angle = torch.rad2deg(geodesic_rad(pelvis, ori[:, sensor_idx]))
            row[f"{sensor_name}_rel_pelvis_ang_mean"] = float(rel_angle.mean())
            row[f"{sensor_name}_rel_pelvis_ang_p95"] = percentile_value(rel_angle, 0.95)
            if ori.shape[0] > 1:
                rel = pelvis.transpose(-1, -2) @ ori[:, sensor_idx]
                rel_jump = torch.rad2deg(geodesic_rad(rel[1:], rel[:-1]))
            else:
                rel_jump = torch.zeros(1)
            row[f"{sensor_name}_rel_pelvis_jump_p99"] = percentile_value(rel_jump, 0.99)
        arm_pair = torch.rad2deg(geodesic_rad(ori[:, sensor_names.index("L_LowArm")], ori[:, sensor_names.index("R_LowArm")]))
        leg_pair = torch.rad2deg(geodesic_rad(ori[:, sensor_names.index("L_LowLeg")], ori[:, sensor_names.index("R_LowLeg")]))
        row["arm_pair_ang_mean"] = float(arm_pair.mean())
        row["arm_pair_ang_p95"] = percentile_value(arm_pair, 0.95)
        row["leg_pair_ang_mean"] = float(leg_pair.mean())
        row["leg_pair_ang_p95"] = percentile_value(leg_pair, 0.95)
        rows.append(row)
    return rows


def attach_imu_quality_scores(rows, reference_rows=None, feature_set="basic"):
    if not rows:
        return rows, {}
    reference_rows = reference_rows or rows
    basic_metrics = [
        "rot_orth_max",
        "rot_det_dev_max",
        "ori_jump_p99_deg",
        "acc_norm_p99",
        "acc_jump_p99",
        "acc_jerk_p99",
    ]
    expanded_metrics = basic_metrics + [
        "Pelvis_ori_jump_p99",
        "Head_rel_pelvis_jump_p99",
        "R_LowArm_acc_norm_p99",
        "R_LowArm_acc_jump_p99",
        "R_LowArm_rel_pelvis_jump_p99",
        "R_LowArm_ori_jump_p99",
        "R_LowLeg_rel_pelvis_jump_p99",
        "L_LowArm_rel_pelvis_jump_p99",
        "L_LowLeg_rel_pelvis_jump_p99",
        "L_LowArm_acc_norm_p99",
        "Pelvis_acc_norm_p99",
        "R_LowLeg_ori_jump_p99",
        "L_LowLeg_ori_jump_p99",
        "Head_acc_norm_p99",
        "L_LowArm_ori_jump_p99",
        "L_LowArm_acc_jump_p99",
        "Pelvis_acc_jump_p99",
    ]
    pelvis_metrics = [
        "Pelvis_ori_jump_p99",
        "Head_rel_pelvis_jump_p99",
        "Pelvis_acc_norm_p99",
        "Pelvis_acc_jump_p99",
        "R_LowArm_rel_pelvis_jump_p99",
        "L_LowArm_rel_pelvis_jump_p99",
    ]
    if feature_set == "expanded":
        metrics = expanded_metrics
    elif feature_set == "pelvis":
        metrics = pelvis_metrics
    else:
        metrics = basic_metrics
    stats = {}
    for key in metrics:
        vals = torch.as_tensor([float(row[key]) for row in reference_rows], dtype=torch.float32)
        med = vals.median()
        mad = (vals - med).abs().median().clamp_min(1e-6)
        stats[key] = {"median": float(med), "mad": float(mad)}
    for row in rows:
        score = 0.0
        for key in metrics:
            med = stats[key]["median"]
            mad = stats[key]["mad"]
            robust_z = max(0.0, (float(row[key]) - med) / (1.4826 * mad + 1e-6))
            score += min(robust_z, 20.0)
        if not row["finite"]:
            score += 1000.0
        row["imu_quality_score"] = score
    return rows, stats


def filter_windows_by_imu_quality(windows, quality_rows, keep_quantile=1.0, max_score=0.0):
    if len(windows) != len(quality_rows):
        raise ValueError(f"Window/IMU quality mismatch: {len(windows)} windows vs {len(quality_rows)} rows")
    scores = torch.as_tensor([row["imu_quality_score"] for row in quality_rows], dtype=torch.float32)
    thresholds = []
    if max_score and max_score > 0:
        thresholds.append(float(max_score))
    if keep_quantile and keep_quantile < 1.0:
        q = min(1.0, max(0.0, float(keep_quantile)))
        thresholds.append(float(torch.quantile(scores, q)))
    threshold = min(thresholds) if thresholds else float("inf")
    kept = [(window, row) for window, row in zip(windows, quality_rows) if row["imu_quality_score"] <= threshold]
    if not kept:
        best_idx = int(torch.argmin(scores))
        kept = [(windows[best_idx], quality_rows[best_idx])]
    return [item[0] for item in kept], [item[1] for item in kept], threshold


def summarize_imu_quality(rows):
    if not rows:
        return {}
    scores = torch.as_tensor([row["imu_quality_score"] for row in rows], dtype=torch.float32)
    return {
        "count": len(rows),
        "mean_imu_quality_score": float(scores.mean()),
        "median_imu_quality_score": float(scores.median()),
        "p75_imu_quality_score": float(torch.quantile(scores, 0.75)),
        "p90_imu_quality_score": float(torch.quantile(scores, 0.90)),
        "max_imu_quality_score": float(scores.max()),
    }


def save_mounting_outputs(out_dir, model, base_c_s):
    with torch.no_grad():
        effective_c_s, mount_prior = model.effective_c_s(base_c_s)
        torch.save(base_c_s.detach().cpu(), out_dir / "base_bone_to_sensor_c_s.pt")
        torch.save(effective_c_s.detach().cpu(), out_dir / "learned_bone_to_sensor_c_s.pt")
        torch.save(effective_c_s.transpose(-1, -2).detach().cpu(), out_dir / "learned_sensor_to_bone_c_s_T.pt")
        if model.mount_head is not None:
            torch.save(model.mount_head.delta_axis_angle().detach().cpu(), out_dir / "learned_mount_delta_axis_angle.pt")
            write_csv(out_dir / "learned_mount_delta_summary.csv", model.mount_head.summary_rows())
            lines = []
            lines.append("# Learned Sensor Mounting")
            lines.append("")
            lines.append("The decoder convention is `R_imu = R_bone @ C_s`, so `C_s` is bone-to-sensor. Sensor-to-bone is `C_s.T`.")
            lines.append("")
            lines.append(f"- mount prior loss: `{float(mount_prior):.8f}`")
            lines.append("")
            for row in model.mount_head.summary_rows():
                lines.append(
                    f"- {row['sensor']}: delta_deg=({row['delta_x_deg']:.4f}, {row['delta_y_deg']:.4f}, {row['delta_z_deg']:.4f}), "
                    f"norm={row['delta_norm_deg']:.4f}, limit=({row['limit_x_deg']:.2f}, {row['limit_y_deg']:.2f}, {row['limit_z_deg']:.2f})"
                )
            (out_dir / "learned_mounting_report.md").write_text("\n".join(lines))


def save_prediction_debug_outputs(out_dir, model, loader, device, c_s, seq_c_s_map=None):
    model.eval()
    try:
        batch = next(iter(loader))
    except StopIteration:
        return {}
    with torch.no_grad():
        x = batch["features"].to(device)
        gt_pose = batch["gt_pose"].to(device)
        target_ori = batch["target_ori"].to(device)
        target_acc = batch["target_acc"].to(device)
        root_pose, logits, sensor_object_residual, sensor_object_motion, sensor_object_place_logits, acc_comp = model(x)
        c_s_eff, _ = effective_c_s_for_batch(model, c_s, batch, seq_c_s_map, device)
        expect_pose, prob = model.expectation_pose(root_pose, logits)
        mode_pose = model.mode_pose(root_pose, logits)
        expect_pose = model.compose_pose(expect_pose, sensor_object_residual)
        mode_pose = model.compose_pose(mode_pose, sensor_object_residual)
        joint_pos, global_rot = smpl_fk_flat(expect_pose)
        idx = torch.as_tensor(SENSOR_JOINT_IDS, dtype=torch.long, device=device)
        pred_bone = global_rot.index_select(-3, idx)
        pred_imu = apply_sensor_object_motion_to_imu(apply_c_s_to_bone(pred_bone, c_s_eff), sensor_object_motion)
        metrics, _ = pose_error_vectors(expect_pose, gt_pose, target_ori, c_s_eff, sensor_object_motion=sensor_object_motion, sensor_object_place_logits=sensor_object_place_logits if False else None, placement_scope="hands_pelvis")
        payload = {
            "note": "GT pose is included for evaluation/debug only; it is not a training loss target.",
            "sequence": batch["seq_name"],
            "window_start": batch["start"].detach().cpu(),
            "window_end": batch["end"].detach().cpu(),
            "sensor_names": list(SENSORS),
            "sensor_joint_ids": list(SENSOR_JOINT_IDS),
            "sensor_joint_names": list(SENSOR_JOINT_NAMES),
            "smpl_joint_names": list(SMPL_JOINT_NAMES),
            "pred_pose_expectation": expect_pose.detach().cpu(),
            "pred_pose_mode": mode_pose.detach().cpu(),
            "pred_joint_pos": joint_pos.detach().cpu(),
            "pred_global_rot": global_rot.detach().cpu(),
            "pred_sensor_bone_global": pred_bone.detach().cpu(),
            "pred_imu_ori": pred_imu.detach().cpu(),
            "target_imu_ori": target_ori.detach().cpu(),
            "target_acc": target_acc.detach().cpu(),
            "bone_to_sensor_c_s": c_s_eff.detach().cpu(),
            "sensor_object_residual": sensor_object_residual.detach().cpu(),
            "sensor_object_motion": sensor_object_motion.detach().cpu(),
            "sensor_object_place_logits": None if sensor_object_place_logits is None else sensor_object_place_logits.detach().cpu(),
            "sensor_object_place_probs": None if sensor_object_place_logits is None else sensor_object_place_probs(sensor_object_place_logits, "hands_pelvis")[0].detach().cpu(),
            "acc_compensation": acc_comp.detach().cpu(),
            "body_head_output": logits.detach().cpu(),
            "body_prob": None if prob is None else prob.detach().cpu(),
            "gt_pose_eval_only": gt_pose.detach().cpu(),
        }
        path = out_dir / "prediction_debug_first_val_batch.pt"
        torch.save(payload, path)
        rows = []
        for sensor_id, sensor in enumerate(SENSORS):
            rows.append(
                {
                    "sensor": sensor,
                    "sensor_joint_id": SENSOR_JOINT_IDS[sensor_id],
                    "sensor_joint_name": SENSOR_JOINT_NAMES[sensor_id],
                    "imu_ori_error_deg": float(metrics["sensor_ori_err_deg"][..., sensor_id].mean()),
                    "bone_global_error_deg_eval_only": float(metrics["sensor_bone_global_err_deg"][..., sensor_id].mean()),
                }
            )
        write_csv(out_dir / "prediction_debug_first_val_sensor_errors.csv", rows)
        return {"prediction_debug": str(path.name), "prediction_debug_sensor_errors": "prediction_debug_first_val_sensor_errors.csv"}


def main():
    parser = argparse.ArgumentParser(description="TTC uncertainty-aware distributional pose training, no acceleration.")
    parser.add_argument("--dataset_dir", default="/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis")
    parser.add_argument("--c_s_pt", default="configs/constants/dip_sparse6_c_s.json")
    parser.add_argument("--joint_limits_csv", default="configs/constants/joint_angle_limits.csv")
    parser.add_argument("--window_len", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--slice_offset", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--stage_a_epochs", type=int, default=1000000)
    parser.add_argument("--stage_b_epochs", type=int, default=0)
    parser.add_argument("--stage_c_epochs", type=int, default=0)
    parser.add_argument("--stage_d_samples", type=int, default=0)
    parser.add_argument("--n_bins", type=int, default=31)
    parser.add_argument("--eval_samples", type=int, default=0)
    parser.add_argument("--eval_tau_gumbel", type=float, default=0.5)
    parser.add_argument("--tau_gumbel_start", type=float, default=1.0)
    parser.add_argument("--tau_gumbel_end", type=float, default=0.5)
    parser.add_argument("--tau_E_start", type=float, default=0.3)
    parser.add_argument("--tau_E_end", type=float, default=0.1)
    parser.add_argument("--lambda_ori", type=float, default=1.0)
    parser.add_argument("--lambda_range", type=float, default=0.05)
    parser.add_argument("--lambda_hinge", type=float, default=0.05)
    parser.add_argument("--lambda_combo", type=float, default=1.0)
    parser.add_argument(
        "--combo_prior_mode",
        choices=["additive", "ori_gated", "ori_hard_gated", "sample_select", "regularizer", "robust_regularizer", "anatomical_regularizer"],
        default="additive",
    )
    parser.add_argument("--combo_prior_ori_gate_deg", type=float, default=5.0)
    parser.add_argument("--combo_prior_ori_gate_softness_deg", type=float, default=1.0)
    parser.add_argument("--combo_regularizer_start_epoch", type=int, default=1)
    parser.add_argument("--combo_regularizer_warmup_epochs", type=int, default=1)
    parser.add_argument("--combo_regularizer_margin", type=float, default=2.0)
    parser.add_argument("--combo_regularizer_huber_delta", type=float, default=1.0)
    parser.add_argument("--anatomical_regularizer_margin_deg", type=float, default=60.0)
    parser.add_argument("--anatomical_regularizer_huber_delta_deg", type=float, default=20.0)
    parser.add_argument("--lambda_temp", type=float, default=0.001)
    parser.add_argument("--lambda_bin_prior", type=float, default=0.1)
    parser.add_argument("--lambda_vel_prior", type=float, default=0.01)
    parser.add_argument("--lambda_pose_accel_prior", type=float, default=0.001)
    parser.add_argument("--lambda_acc", type=float, default=0.0)
    parser.add_argument("--acc_zero_epochs", type=int, default=2)
    parser.add_argument("--acc_warmup_epochs", type=int, default=6)
    parser.add_argument("--acc_clip", type=float, default=20.0)
    parser.add_argument("--acc_huber_delta", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument(
        "--acc_frame",
        choices=["world", "world_minus_gravity", "world_plus_gravity", "sensor", "sensor_minus_gravity", "sensor_plus_gravity"],
        default="world",
        help="Acceleration decoder frame/convention. Sensor variants use R_WS.T @ acceleration.",
    )
    parser.add_argument("--gravity_vector", default="0,-9.81,0", help="World-frame gravity vector used by gravity acceleration conventions.")
    parser.add_argument("--acc_compensation", action="store_true")
    parser.add_argument("--acc_comp_limit", type=float, default=3.0)
    parser.add_argument("--lambda_acc_comp_prior", type=float, default=0.01)
    parser.add_argument("--lambda_acc_comp_barrier", type=float, default=0.0)
    parser.add_argument("--acc_comp_barrier_start", type=float, default=0.5)
    parser.add_argument("--acc_comp_barrier_tail_fraction", type=float, default=0.01)
    parser.add_argument("--learn_sensor_mounting", action="store_true")
    parser.add_argument("--mount_limit_deg", type=float, default=10.0)
    parser.add_argument("--mount_sensor_limit_degs", default="")
    parser.add_argument("--lambda_mount_prior", type=float, default=0.01)
    parser.add_argument("--pose_downsample_factor", type=int, default=1)
    parser.add_argument("--sensor_object_highfreq", action="store_true")
    parser.add_argument("--sensor_object_limit_deg", type=float, default=3.0)
    parser.add_argument("--lambda_sensor_object_prior", type=float, default=0.01)
    parser.add_argument("--lambda_sensor_object_motion_prior", type=float, default=0.0)
    parser.add_argument("--sensor_object_candidate_scope", choices=["none", "hands_pelvis", "custom"], default="none")
    parser.add_argument(
        "--sensor_object_candidate_joints",
        default="",
        help="Custom position candidates, e.g. sensor0:left_wrist,right_wrist,pelvis;sensor1:left_wrist,right_wrist.",
    )
    parser.add_argument(
        "--sensor_object_orientation_candidate_joints",
        default="",
        help="Optional custom orientation candidates with the same sensor keys/counts as --sensor_object_candidate_joints.",
    )
    parser.add_argument("--sensor_object_assignment_mode", choices=["auto", "per_sensor", "sinkhorn"], default="auto")
    parser.add_argument("--sensor_object_disentangle", action="store_true")
    parser.add_argument("--sensor_object_rot_limit_deg", type=float, default=10.0)
    parser.add_argument("--sensor_object_trans_limit_m", type=float, default=0.005)
    parser.add_argument("--sensor_object_place_init_default_logit", type=float, default=0.0)
    parser.add_argument("--sensor_object_place_affects_orientation", action="store_true")
    parser.add_argument("--eval_lr_mirror", action="store_true", help="Also evaluate left/right mirrored predicted pose against GT pose.")
    parser.add_argument("--eval_lr_mirror_best", action="store_true", help="Use min(raw, mirrored) pose error as the primary reported pose error.")
    parser.add_argument("--multi_view_kinematic", action="store_true")
    parser.add_argument("--multi_view_weight", type=float, default=1.0)
    parser.add_argument("--multi_view_max_splits", type=int, default=0)
    parser.add_argument("--bin_prior_alpha", type=float, default=1.0)
    parser.add_argument("--combo_prior_reg", type=float, default=1e-3)
    parser.add_argument("--combo_prior_groups", default="right_upper,left_upper,right_lower,left_lower,spine")
    parser.add_argument("--combo_prior_fit_split", choices=["train", "all"], default="train")
    parser.add_argument("--combo_prior_source_dir", default="", help="Optional external .pkl/.npz directory for combo/motion prior fitting.")
    parser.add_argument("--combo_prior_max_sequences", type=int, default=0, help="Optional cap for external prior sequences; 0 uses all.")
    parser.add_argument("--combo_prior_frame_stride", type=int, default=1, help="Frame stride when loading external prior poses.")
    parser.add_argument("--combo_prior_max_frames_per_sequence", type=int, default=0, help="Optional uniform frame cap per external prior sequence; 0 uses all.")
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--init_state", default="")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--print_every", type=int, default=1)
    parser.add_argument("--progress_every", type=int, default=25)
    parser.add_argument("--center_mode", default="zero_maxabs")
    parser.add_argument("--hinge_axis_mode", default="maxabs")
    parser.add_argument("--offaxis_deg", type=float, default=1.0)
    parser.add_argument("--tight_wrist_ankle_scale", type=float, default=0.5)
    parser.add_argument("--range_scale", type=float, default=0.5)
    parser.add_argument("--quality_filter", action="store_true")
    parser.add_argument("--quality_keep_quantile", type=float, default=1.0)
    parser.add_argument("--quality_max_gt_ori_deg", type=float, default=0.0)
    parser.add_argument("--quality_score_batch_size", type=int, default=8)
    parser.add_argument("--quality_only", action="store_true")
    parser.add_argument("--imu_clean_mode", choices=["none", "basic", "expanded", "strict"], default="none", help="No-GT IMU-only cleanup preset. basic/expanded/strict maps to IMU quality filtering options.")
    parser.add_argument("--imu_quality_filter", action="store_true")
    parser.add_argument("--imu_quality_keep_quantile", type=float, default=1.0)
    parser.add_argument("--imu_quality_max_score", type=float, default=0.0)
    parser.add_argument("--imu_quality_filter_scope", choices=["train_only", "all"], default="train_only")
    parser.add_argument("--imu_quality_feature_set", choices=["basic", "pelvis", "expanded"], default="basic")
    parser.add_argument("--imu_quality_only", action="store_true")
    parser.add_argument("--out_dir", default="outputs/uncertainty_full_dataset_1024w")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    configure_sensor_object_candidates(
        args.sensor_object_candidate_joints,
        args.sensor_object_orientation_candidate_joints,
    )
    configure_sensor_object_assignment_mode(args.sensor_object_assignment_mode)
    if args.sensor_object_candidate_scope == "custom" and not sensor_object_active_sensor_names("custom"):
        raise ValueError("--sensor_object_candidate_scope custom requires --sensor_object_candidate_joints.")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.imu_clean_mode == "basic":
        args.imu_quality_filter = True
        args.imu_quality_feature_set = "basic"
        args.imu_quality_filter_scope = "train_only"
        args.imu_quality_keep_quantile = min(0.95, args.imu_quality_keep_quantile)
    elif args.imu_clean_mode == "expanded":
        args.imu_quality_filter = True
        args.imu_quality_feature_set = "expanded"
        args.imu_quality_filter_scope = "train_only"
        args.imu_quality_keep_quantile = min(0.90, args.imu_quality_keep_quantile)
    elif args.imu_clean_mode == "strict":
        args.imu_quality_filter = True
        args.imu_quality_feature_set = "expanded"
        args.imu_quality_filter_scope = "all"
        args.imu_quality_keep_quantile = min(0.90, args.imu_quality_keep_quantile)
        args.imu_quality_max_score = 8.0 if args.imu_quality_max_score <= 0.0 else args.imu_quality_max_score
    write_csv(out_dir / "multi_view_chain_config.csv", multi_view_chain_rows())
    candidate_rows = sensor_object_candidate_rows(args.sensor_object_candidate_scope)
    if candidate_rows:
        write_csv(out_dir / "sensor_object_candidate_config.csv", candidate_rows)

    pkl_paths = sorted(Path(args.dataset_dir).glob("*.pkl"))
    if not pkl_paths:
        raise FileNotFoundError(f"No pkl files found in {args.dataset_dir}")
    sequences = [load_sequence_cache(path) for path in pkl_paths]
    train_names, val_names = split_sequences([seq.name for seq in sequences], args.val_ratio, args.seed)
    normalizer = normalize_sequences(sequences, train_names)
    torch.save(normalizer, out_dir / "imu_feature_normalizer.pt")

    group_names = parse_combo_prior_groups(args.combo_prior_groups)
    combo_fit_names = train_names if args.combo_prior_fit_split == "train" else [seq.name for seq in sequences]
    prior_sequences = sequences
    prior_fit_names = combo_fit_names
    if args.combo_prior_source_dir:
        prior_paths = list_prior_pose_paths(
            args.combo_prior_source_dir,
            max_sequences=args.combo_prior_max_sequences,
            seed=args.seed,
        )
        prior_sequences = [
            load_prior_pose_cache(
                path,
                frame_stride=args.combo_prior_frame_stride,
                max_frames_per_sequence=args.combo_prior_max_frames_per_sequence,
            )
            for path in prior_paths
        ]
        prior_fit_names = [seq.name for seq in prior_sequences]
    needs_dataset_combo_prior = (
        float(args.lambda_combo) != 0.0
        and args.combo_prior_mode not in {"anatomical_regularizer"}
    )
    if needs_dataset_combo_prior:
        combo_stats = fit_combo_prior_stats(prior_sequences, prior_fit_names, group_names, reg=args.combo_prior_reg)
        combo_prior = ComboPosePrior(combo_stats).to(device)
        combo_stats["source_dir"] = args.combo_prior_source_dir or args.dataset_dir
        combo_stats["source_role"] = "external" if args.combo_prior_source_dir else "training_dataset"
        torch.save(combo_stats, out_dir / "combo_prior_stats.pt")
    else:
        combo_prior = None
        (out_dir / "combo_prior_disabled.json").write_text(
            json.dumps(
                {
                    "reason": "No dataset-fitted combo prior was built for this run.",
                    "combo_prior_mode": args.combo_prior_mode,
                    "lambda_combo": args.lambda_combo,
                },
                indent=2,
            )
        )
    needs_motion_prior = float(args.lambda_vel_prior) != 0.0 or float(args.lambda_pose_accel_prior) != 0.0
    if needs_motion_prior:
        motion_prior_cpu = build_motion_prior_stats(prior_sequences, prior_fit_names)
        torch.save(motion_prior_cpu, out_dir / "motion_prior_stats.pt")
        motion_prior = move_motion_prior_to_device(motion_prior_cpu, device)
    else:
        motion_prior_cpu = None
        motion_prior = None
        (out_dir / "motion_prior_disabled.json").write_text(
            json.dumps({"reason": "Motion priors were disabled by zero weights."}, indent=2)
        )

    train_windows = build_windows_with_offset(sequences, train_names, args.window_len, args.stride, args.slice_offset)
    val_windows = build_windows_with_offset(sequences, val_names, args.window_len, args.stride, args.slice_offset)
    full_windows = build_windows_with_offset(sequences, [seq.name for seq in sequences], args.window_len, args.stride, args.slice_offset)

    c_s = load_fixed_c_s(args.c_s_pt, device)
    seq_c_s_map = None
    base_lower, base_upper = load_joint_limits_csv(args.joint_limits_csv, device)
    cfg = SweepConfig(
        name="uncertainty_bounds",
        center_mode=args.center_mode,
        hinge=True,
        hinge_axis_mode=args.hinge_axis_mode,
        offaxis_deg=args.offaxis_deg,
        tight_wrist_ankle_scale=args.tight_wrist_ankle_scale,
        lambda_limit=args.lambda_range,
        range_scale=args.range_scale,
    )
    variant_lower, variant_upper, hinge_axis_rows = make_variant_limits(base_lower, base_upper, cfg)
    center, scale = center_and_scale(variant_lower, variant_upper, cfg.center_mode, cfg.range_scale)
    prior_rows = []
    if float(args.lambda_bin_prior) != 0.0:
        log_bin_prior = build_bin_log_prior(sequences, train_names, center, scale, args.n_bins, alpha=args.bin_prior_alpha).to(device)
        torch.save(log_bin_prior.detach().cpu(), out_dir / "bin_log_prior.pt")
        prior_probs = log_bin_prior.detach().cpu().exp()
        for joint in range(23):
            for axis in range(3):
                probs = prior_probs[joint, axis]
                prior_rows.append(
                    {
                        "joint_id": joint + 1,
                        "joint_name": SMPL_JOINT_NAMES[joint + 1],
                        "axis": ["x", "y", "z"][axis],
                        "max_bin_prob": float(probs.max()),
                        "entropy": float(-(probs * probs.clamp_min(1e-8).log()).sum() / math.log(args.n_bins)),
                    }
                )
    else:
        log_bin_prior = None
        (out_dir / "bin_prior_disabled.json").write_text(
            json.dumps({"reason": "Bin prior was disabled by zero weight."}, indent=2)
        )
    motion_prior_rows = []
    if motion_prior_cpu is not None:
        for joint in range(23):
            for axis in range(3):
                motion_prior_rows.append(
                    {
                        "joint_id": joint + 1,
                        "joint_name": SMPL_JOINT_NAMES[joint + 1],
                        "axis": ["x", "y", "z"][axis],
                        "vel_mean": float(motion_prior_cpu["vel_mean"][joint, axis]),
                        "vel_std": float(motion_prior_cpu["vel_std"][joint, axis]),
                        "pose_accel_mean": float(motion_prior_cpu["accel_mean"][joint, axis]),
                        "pose_accel_std": float(motion_prior_cpu["accel_std"][joint, axis]),
                    }
                )
    write_csv(out_dir / "hinge_axis_config.csv", hinge_axis_rows)
    write_csv(out_dir / "bin_prior_summary.csv", prior_rows)
    write_csv(out_dir / "motion_prior_summary.csv", motion_prior_rows)

    quality_summary = {}
    imu_quality_summary = {}
    if args.quality_filter:
        raw_counts = {"train": len(train_windows), "val": len(val_windows), "full": len(full_windows)}
        train_quality = score_window_gt_decoder_quality(sequences, train_windows, c_s, device, args.quality_score_batch_size)
        val_quality = score_window_gt_decoder_quality(sequences, val_windows, c_s, device, args.quality_score_batch_size)
        full_quality = score_window_gt_decoder_quality(sequences, full_windows, c_s, device, args.quality_score_batch_size)
        write_csv(out_dir / "window_quality_train_raw.csv", train_quality)
        write_csv(out_dir / "window_quality_val_raw.csv", val_quality)
        write_csv(out_dir / "window_quality_full_raw.csv", full_quality)
        train_windows, train_quality_kept, train_threshold = filter_windows_by_quality(
            train_windows,
            train_quality,
            max_deg=args.quality_max_gt_ori_deg,
            keep_quantile=args.quality_keep_quantile,
        )
        val_windows, val_quality_kept, val_threshold = filter_windows_by_quality(
            val_windows,
            val_quality,
            max_deg=args.quality_max_gt_ori_deg,
            keep_quantile=args.quality_keep_quantile,
        )
        full_windows, full_quality_kept, full_threshold = filter_windows_by_quality(
            full_windows,
            full_quality,
            max_deg=args.quality_max_gt_ori_deg,
            keep_quantile=args.quality_keep_quantile,
        )
        write_csv(out_dir / "window_quality_train_kept.csv", train_quality_kept)
        write_csv(out_dir / "window_quality_val_kept.csv", val_quality_kept)
        write_csv(out_dir / "window_quality_full_kept.csv", full_quality_kept)
        quality_summary = {
            "raw_counts": raw_counts,
            "kept_counts": {"train": len(train_windows), "val": len(val_windows), "full": len(full_windows)},
            "thresholds": {"train": train_threshold, "val": val_threshold, "full": full_threshold},
            "raw_train": summarize_quality(train_quality),
            "raw_val": summarize_quality(val_quality),
            "raw_full": summarize_quality(full_quality),
            "kept_train": summarize_quality(train_quality_kept),
            "kept_val": summarize_quality(val_quality_kept),
            "kept_full": summarize_quality(full_quality_kept),
        }
        (out_dir / "window_quality_summary.json").write_text(json.dumps(quality_summary, indent=2))

    if args.imu_quality_filter or args.imu_quality_only:
        raw_counts = {"train": len(train_windows), "val": len(val_windows), "full": len(full_windows)}
        train_imu_quality = score_window_imu_quality(sequences, train_windows)
        val_imu_quality = score_window_imu_quality(sequences, val_windows)
        full_imu_quality = score_window_imu_quality(sequences, full_windows)
        train_imu_quality, imu_quality_stats = attach_imu_quality_scores(train_imu_quality, train_imu_quality, feature_set=args.imu_quality_feature_set)
        val_imu_quality, _ = attach_imu_quality_scores(val_imu_quality, train_imu_quality, feature_set=args.imu_quality_feature_set)
        full_imu_quality, _ = attach_imu_quality_scores(full_imu_quality, train_imu_quality, feature_set=args.imu_quality_feature_set)
        write_csv(out_dir / "imu_quality_train_raw.csv", train_imu_quality)
        write_csv(out_dir / "imu_quality_val_raw.csv", val_imu_quality)
        write_csv(out_dir / "imu_quality_full_raw.csv", full_imu_quality)
        train_windows, train_imu_quality_kept, train_imu_threshold = filter_windows_by_imu_quality(
            train_windows,
            train_imu_quality,
            keep_quantile=args.imu_quality_keep_quantile,
            max_score=args.imu_quality_max_score,
        )
        if args.imu_quality_filter_scope == "all":
            val_windows, val_imu_quality_kept, val_imu_threshold = filter_windows_by_imu_quality(
                val_windows,
                val_imu_quality,
                keep_quantile=args.imu_quality_keep_quantile,
                max_score=args.imu_quality_max_score,
            )
            full_windows, full_imu_quality_kept, full_imu_threshold = filter_windows_by_imu_quality(
                full_windows,
                full_imu_quality,
                keep_quantile=args.imu_quality_keep_quantile,
                max_score=args.imu_quality_max_score,
            )
        else:
            val_imu_quality_kept = val_imu_quality
            full_imu_quality_kept = full_imu_quality
            val_imu_threshold = float("inf")
            full_imu_threshold = float("inf")
        write_csv(out_dir / "imu_quality_train_kept.csv", train_imu_quality_kept)
        write_csv(out_dir / "imu_quality_val_kept.csv", val_imu_quality_kept)
        write_csv(out_dir / "imu_quality_full_kept.csv", full_imu_quality_kept)
        imu_quality_summary = {
            "scope": args.imu_quality_filter_scope,
            "feature_set": args.imu_quality_feature_set,
            "score_stats_reference": imu_quality_stats,
            "raw_counts": raw_counts,
            "kept_counts": {"train": len(train_windows), "val": len(val_windows), "full": len(full_windows)},
            "thresholds": {"train": train_imu_threshold, "val": val_imu_threshold, "full": full_imu_threshold},
            "raw_train": summarize_imu_quality(train_imu_quality),
            "raw_val": summarize_imu_quality(val_imu_quality),
            "raw_full": summarize_imu_quality(full_imu_quality),
            "kept_train": summarize_imu_quality(train_imu_quality_kept),
            "kept_val": summarize_imu_quality(val_imu_quality_kept),
            "kept_full": summarize_imu_quality(full_imu_quality_kept),
        }
        (out_dir / "imu_quality_summary.json").write_text(json.dumps(imu_quality_summary, indent=2))

    train_ds = WindowDataset(sequences, train_windows)
    val_ds = WindowDataset(sequences, val_windows)
    full_ds = WindowDataset(sequences, full_windows)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=collate_batch)
    full_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=collate_batch)
    (out_dir / "split.json").write_text(json.dumps({"train_sequences": train_names, "val_sequences": val_names}, indent=2))

    if args.quality_only or args.imu_quality_only:
        if not args.quality_filter and not args.imu_quality_filter and not args.imu_quality_only:
            quality_summary = {
                "raw_counts": {"train": len(train_windows), "val": len(val_windows), "full": len(full_windows)},
                "note": "quality_only was set without a quality filter, so no scores were computed.",
            }
            (out_dir / "window_quality_summary.json").write_text(json.dumps(quality_summary, indent=2))
        print("OUT_DIR", out_dir)
        print("QUALITY_SUMMARY", json.dumps(quality_summary, indent=2))
        print("IMU_QUALITY_SUMMARY", json.dumps(imu_quality_summary, indent=2))
        return

    mount_limit_rad = None
    if args.learn_sensor_mounting:
        mount_limit_rad = parse_mount_limit_degs(args.mount_limit_deg, args.mount_sensor_limit_degs).to(device)
        write_csv(
            out_dir / "mount_limit_config.csv",
            [
                {
                    "sensor": sensor_name,
                    "limit_x_deg": float(torch.rad2deg(mount_limit_rad.detach().cpu())[sensor_idx, 0]),
                    "limit_y_deg": float(torch.rad2deg(mount_limit_rad.detach().cpu())[sensor_idx, 1]),
                    "limit_z_deg": float(torch.rad2deg(mount_limit_rad.detach().cpu())[sensor_idx, 2]),
                }
                for sensor_idx, sensor_name in enumerate(SENSORS)
            ],
        )

    model = DistributionalIMUViT(
        seq_len=args.window_len,
        input_dim=train_ds[0]["features"].shape[-1],
        center=center,
        scale=scale,
        n_bins=args.n_bins,
        d_model=args.d_model,
        depth=args.depth,
        nhead=args.nhead,
        dropout=args.dropout,
        mount_limit_rad=mount_limit_rad,
        pose_downsample_factor=args.pose_downsample_factor,
        sensor_object_highfreq=args.sensor_object_highfreq,
        sensor_object_limit_deg=args.sensor_object_limit_deg,
        sensor_object_disentangle=args.sensor_object_disentangle,
        sensor_object_rot_limit_deg=args.sensor_object_rot_limit_deg,
        sensor_object_trans_limit_m=args.sensor_object_trans_limit_m,
        sensor_object_candidate_scope=args.sensor_object_candidate_scope,
        sensor_object_place_init_default_logit=args.sensor_object_place_init_default_logit,
        acc_compensation=args.acc_compensation,
        acc_comp_limit=args.acc_comp_limit,
    ).to(device)
    init_state_info = {"path": args.init_state, "loaded": False, "missing_keys": [], "unexpected_keys": []}
    if args.init_state:
        state = torch.load(args.init_state, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        incompatible = model.load_state_dict(state, strict=False)
        init_state_info = {
            "path": args.init_state,
            "loaded": True,
            "missing_keys": list(incompatible.missing_keys),
            "unexpected_keys": list(incompatible.unexpected_keys),
        }
        (out_dir / "init_state_load.json").write_text(json.dumps(init_state_info, indent=2))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_log = []
    best_state = None
    best_epoch = None
    best_val = None
    for epoch in range(args.epochs):
        epoch_1based = epoch + 1
        lr = lr_for_epoch(epoch, args.epochs, args.lr, args.warmup_epochs)
        for group in opt.param_groups:
            group["lr"] = lr
        train_energy = train_epoch(model, train_loader, opt, device, c_s, seq_c_s_map, variant_lower, variant_upper, hinge_axis_rows, combo_prior, motion_prior, log_bin_prior, args, epoch_1based)
        train_summary, _, _ = evaluate_loader(model, train_loader, device, c_s, seq_c_s_map, variant_lower, variant_upper, hinge_axis_rows, combo_prior, motion_prior, log_bin_prior, args)
        val_summary, _, _ = evaluate_loader(model, val_loader, device, c_s, seq_c_s_map, variant_lower, variant_upper, hinge_axis_rows, combo_prior, motion_prior, log_bin_prior, args)
        row = {"epoch": epoch_1based, "lr": lr}
        for key, value in train_energy.items():
            row[f"train_energy_{key}"] = value
        for key, value in train_summary.items():
            row[f"train_{key}"] = value
        for key, value in val_summary.items():
            row[f"val_{key}"] = value
        train_log.append(row)
        if best_val is None or val_summary["expected_pose_error_deg"] < best_val:
            best_val = val_summary["expected_pose_error_deg"]
            best_epoch = epoch_1based
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if args.print_every and epoch_1based % args.print_every == 0:
            print(
                f"epoch={epoch_1based:03d} stage={train_energy['stage']} K={train_energy['num_samples']} "
                f"train_exp={train_summary['expected_pose_error_deg']:.2f} val_exp={val_summary['expected_pose_error_deg']:.2f} "
                f"val_mode={val_summary['mode_pose_error_deg']:.2f} val_best={val_summary['best_sample_pose_error_deg']:.2f} "
                f"val_ori={val_summary['expected_sensor_ori_error_deg']:.2f} val_acc={val_summary['expected_acc_mae']:.2f} "
                f"lam_acc={train_energy['lambda_acc']:.5f} acc_comp={val_summary['acc_comp_max']:.2f} "
                f"entropy={val_summary['entropy']:.3f} var={val_summary['sample_variance']:.4f}",
                flush=True,
            )

    if best_state is not None:
        torch.save(best_state, out_dir / "uncertainty_best_state.pt")
    torch.save(model.state_dict(), out_dir / "uncertainty_final_state.pt")
    save_mounting_outputs(out_dir, model, c_s)
    prediction_debug_outputs = save_prediction_debug_outputs(out_dir, model, val_loader, device, c_s, seq_c_s_map=seq_c_s_map)

    final_train, _, _ = evaluate_loader(model, train_loader, device, c_s, seq_c_s_map, variant_lower, variant_upper, hinge_axis_rows, combo_prior, motion_prior, log_bin_prior, args)
    final_val, val_rows, per_joint_rows = evaluate_loader(model, val_loader, device, c_s, seq_c_s_map, variant_lower, variant_upper, hinge_axis_rows, combo_prior, motion_prior, log_bin_prior, args)
    final_full, full_rows, _ = evaluate_loader(model, full_loader, device, c_s, seq_c_s_map, variant_lower, variant_upper, hinge_axis_rows, combo_prior, motion_prior, log_bin_prior, args)
    full_seq_rows = aggregate_sequence_rows(
        [
            {
                "sequence": r["sequence"],
                "total_pose_error_deg": r["expected_pose_error_deg"],
                "body_joint_error_deg": r["expected_body_error_deg"],
                "root_global_error_deg": r["expected_root_error_deg"],
                "sensor_ori_error_mean_deg": r["expected_sensor_ori_error_deg"],
                "sensor_bone_global_error_mean_deg": r["expected_sensor_ori_error_deg"],
                "right_shoulder_local_error_deg": r["right_shoulder_expected_error_deg"],
                "right_elbow_local_error_deg": r["right_elbow_expected_error_deg"],
                "right_wrist_local_error_deg": r["right_wrist_expected_error_deg"],
            }
            for r in full_rows
        ]
    )
    calib = calibration_rows(val_rows, n_bins=5)
    corr = uncertainty_error_corr(val_rows)

    write_csv(out_dir / "uncertainty_train_log.csv", train_log)
    write_csv(out_dir / "uncertainty_val_metrics.csv", val_rows)
    write_csv(out_dir / "uncertainty_per_joint_variance.csv", per_joint_rows)
    write_csv(out_dir / "uncertainty_error_calibration.csv", calib)
    write_csv(out_dir / "uncertainty_full_dataset_sequence_metrics.csv", full_seq_rows)

    summary = {
        "script": "train_ttc_uncertainty_full_dataset.py",
        "args": vars(args),
        "init_state": init_state_info,
        "num_sequences": len(sequences),
        "num_train_windows": len(train_windows),
        "num_val_windows": len(val_windows),
        "num_full_windows": len(full_windows),
        "slice_offset": args.slice_offset,
        "quality_summary": quality_summary,
        "imu_quality_summary": imu_quality_summary,
        "learn_sensor_mounting": args.learn_sensor_mounting,
        "mount_limit_deg": args.mount_limit_deg,
        "mount_sensor_limit_degs": args.mount_sensor_limit_degs,
        "lambda_mount_prior": args.lambda_mount_prior,
        "combo_prior_mode": args.combo_prior_mode,
        "combo_prior_source_dir": args.combo_prior_source_dir,
        "combo_prior_max_sequences": args.combo_prior_max_sequences,
        "combo_prior_frame_stride": args.combo_prior_frame_stride,
        "combo_prior_max_frames_per_sequence": args.combo_prior_max_frames_per_sequence,
        "joint_limits_csv": args.joint_limits_csv,
        "combo_prior_ori_gate_deg": args.combo_prior_ori_gate_deg,
        "combo_prior_ori_gate_softness_deg": args.combo_prior_ori_gate_softness_deg,
        "combo_regularizer_start_epoch": args.combo_regularizer_start_epoch,
        "combo_regularizer_warmup_epochs": args.combo_regularizer_warmup_epochs,
        "combo_regularizer_margin": args.combo_regularizer_margin,
        "combo_regularizer_huber_delta": args.combo_regularizer_huber_delta,
        "anatomical_regularizer_margin_deg": args.anatomical_regularizer_margin_deg,
        "anatomical_regularizer_huber_delta_deg": args.anatomical_regularizer_huber_delta_deg,
        "uses_target_dataset_combo_prior": needs_dataset_combo_prior and not bool(args.combo_prior_source_dir),
        "uses_external_combo_prior": bool(args.combo_prior_source_dir) and needs_dataset_combo_prior,
        "uses_dataset_bin_prior": float(args.lambda_bin_prior) != 0.0,
        "uses_dataset_motion_prior": needs_motion_prior,
        "pose_downsample_factor": args.pose_downsample_factor,
        "sensor_object_highfreq": args.sensor_object_highfreq,
        "sensor_object_limit_deg": args.sensor_object_limit_deg,
        "lambda_sensor_object_prior": args.lambda_sensor_object_prior,
        "lambda_sensor_object_motion_prior": args.lambda_sensor_object_motion_prior,
        "sensor_object_candidate_scope": args.sensor_object_candidate_scope,
        "sensor_object_candidate_joints": args.sensor_object_candidate_joints,
        "sensor_object_orientation_candidate_joints": args.sensor_object_orientation_candidate_joints,
        "sensor_object_assignment_mode": args.sensor_object_assignment_mode,
        "sensor_object_candidate_note": (
            "preset placement classification is active for L_LowArm/R_LowArm/Pelvis"
            if args.sensor_object_candidate_scope == "hands_pelvis"
            else (
                "custom sensor_id/name -> candidate joints; each active sensor uses masked softmax"
                if args.sensor_object_candidate_scope == "custom"
                else "disabled"
            )
        ),
        "sensor_object_disentangle": args.sensor_object_disentangle,
        "sensor_object_rot_limit_deg": args.sensor_object_rot_limit_deg,
        "sensor_object_trans_limit_m": args.sensor_object_trans_limit_m,
        "sensor_object_place_init_default_logit": args.sensor_object_place_init_default_logit,
        "sensor_object_place_affects_orientation": args.sensor_object_place_affects_orientation,
        "eval_lr_mirror": args.eval_lr_mirror,
        "eval_lr_mirror_best": args.eval_lr_mirror_best,
        "eval_lr_mirror_note": "primary pose metric uses min(raw, mirrored)" if args.eval_lr_mirror_best else "raw pose metric remains primary",
        "multi_view_kinematic": args.multi_view_kinematic,
        "multi_view_weight": args.multi_view_weight,
        "multi_view_max_splits": args.multi_view_max_splits,
        "acc_loss": {
            "enabled": args.lambda_acc > 0,
            "lambda_acc": args.lambda_acc,
            "zero_epochs": args.acc_zero_epochs,
            "warmup_epochs": args.acc_warmup_epochs,
            "fps": args.fps,
            "frame": args.acc_frame,
            "gravity_vector": args.gravity_vector,
            "clip": args.acc_clip,
            "huber_delta": args.acc_huber_delta,
            "target": "DIP reference acceleration from dataset loader",
            "decoder": "SMPL FK sensor-joint position second difference, optionally transformed by R_WS.T for sensor-frame conventions, no root translation",
        },
        "acc_compensation": args.acc_compensation,
        "acc_comp_limit": args.acc_comp_limit,
        "lambda_acc_comp_prior": args.lambda_acc_comp_prior,
        "lambda_acc_comp_barrier": args.lambda_acc_comp_barrier,
        "acc_comp_barrier_start": args.acc_comp_barrier_start,
        "acc_comp_barrier_tail_fraction": args.acc_comp_barrier_tail_fraction,
        "best_epoch": best_epoch,
        "best_val_expected_pose_error_deg": best_val,
        "final_train": final_train,
        "final_val": final_val,
        "final_full": final_full,
        "uncertainty_error_corr": corr,
        "outputs": {
            "train_log": "uncertainty_train_log.csv",
            "val_metrics": "uncertainty_val_metrics.csv",
            "per_joint_variance": "uncertainty_per_joint_variance.csv",
            "calibration": "uncertainty_error_calibration.csv",
            "bin_prior": "bin_log_prior.pt",
            "bin_prior_summary": "bin_prior_summary.csv",
            "motion_prior": "motion_prior_stats.pt",
            "motion_prior_summary": "motion_prior_summary.csv",
            "learned_bone_to_sensor_c_s": "learned_bone_to_sensor_c_s.pt",
            "learned_sensor_to_bone_c_s_T": "learned_sensor_to_bone_c_s_T.pt",
            **prediction_debug_outputs,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    report = [
        "# TTC Uncertainty-Aware Full-Dataset Run",
        "",
        "The model predicts deterministic root rotation and a discrete distribution over every body-joint axis-angle component.",
        "",
        "## Setup",
        "",
        f"- bins: `{args.n_bins}`",
        "- rotation representation: `axis_angle_bins`",
        f"- train windows: `{len(train_windows)}`",
        f"- val windows: `{len(val_windows)}`",
        f"- full windows: `{len(full_windows)}`",
        f"- slice offset: `{args.slice_offset}`",
        f"- stage A epochs: `{args.stage_a_epochs}`",
        f"- stage B epochs: `{args.stage_b_epochs}`",
        f"- stage C epochs: `{args.stage_c_epochs}`",
        f"- lambdas: ori `{args.lambda_ori}`, range `{args.lambda_range}`, hinge `{args.lambda_hinge}`, combo `{args.lambda_combo}`, bin_prior `{args.lambda_bin_prior}`, vel_prior `{args.lambda_vel_prior}`, pose_accel_prior `{args.lambda_pose_accel_prior}`, temp `{args.lambda_temp}`",
        f"- combo prior mode: `{args.combo_prior_mode}`, ori gate `{args.combo_prior_ori_gate_deg}` deg, softness `{args.combo_prior_ori_gate_softness_deg}` deg, regularizer start `{args.combo_regularizer_start_epoch}`, regularizer warmup `{args.combo_regularizer_warmup_epochs}`",
        f"- target-dataset fitted priors used: combo `{needs_dataset_combo_prior and not bool(args.combo_prior_source_dir)}`, bin `{float(args.lambda_bin_prior) != 0.0}`, motion `{needs_motion_prior and not bool(args.combo_prior_source_dir)}`",
        f"- external prior source dir: `{args.combo_prior_source_dir}`",
        f"- external prior loading: max sequences `{args.combo_prior_max_sequences}`, frame stride `{args.combo_prior_frame_stride}`, max frames/sequence `{args.combo_prior_max_frames_per_sequence}`",
        f"- anatomical regularizer: margin `{args.anatomical_regularizer_margin_deg}` deg, Huber delta `{args.anatomical_regularizer_huber_delta_deg}` deg",
        f"- acceleration loss: enabled `{args.lambda_acc > 0}`, lambda `{args.lambda_acc}`, zero epochs `{args.acc_zero_epochs}`, warmup epochs `{args.acc_warmup_epochs}`, fps `{args.fps}`",
        f"- acceleration decoder: SMPL FK sensor-joint positions, second difference, frame `{args.acc_frame}`, gravity vector `{args.gravity_vector}`, no root translation",
        f"- acceleration compensation: `{args.acc_compensation}`, limit `{args.acc_comp_limit}` m/s^2, lambda prior `{args.lambda_acc_comp_prior}`, lambda barrier `{args.lambda_acc_comp_barrier}`, barrier start `{args.acc_comp_barrier_start}`, barrier tail fraction `{args.acc_comp_barrier_tail_fraction}`",
        f"- learned sensor mounting: `{args.learn_sensor_mounting}`, limit deg `{args.mount_limit_deg}`, per-sensor limits `{args.mount_sensor_limit_degs}`, lambda mount prior `{args.lambda_mount_prior}`",
        "- calibration mode: fixed global C_s, optionally refined by learned global sensor mounting",
        f"- pose downsample factor: `{args.pose_downsample_factor}` (pose head predicts `T/factor` steps, then linearly interpolates back to `T`)",
        f"- sensor-object high-frequency residual: `{args.sensor_object_highfreq}`, limit deg `{args.sensor_object_limit_deg}`, lambda prior `{args.lambda_sensor_object_prior}`",
        f"- sensor-object motion prior: lambda `{args.lambda_sensor_object_motion_prior}`",
        f"- sensor-object disentangling: `{args.sensor_object_disentangle}`, placement scope `{args.sensor_object_candidate_scope}`, rot limit `{args.sensor_object_rot_limit_deg}` deg, trans limit `{args.sensor_object_trans_limit_m}` m, default-anchor logit `{args.sensor_object_place_init_default_logit}`, affects orientation `{args.sensor_object_place_affects_orientation}`",
        f"- sensor-object candidate joints: `{args.sensor_object_candidate_joints}`",
        f"- sensor-object orientation candidate joints: `{args.sensor_object_orientation_candidate_joints}`",
        f"- sensor-object assignment mode: `{args.sensor_object_assignment_mode}`",
        f"- multi-view kinematic tree: `{args.multi_view_kinematic}`, blend weight `{args.multi_view_weight}`, max upstream splits `{args.multi_view_max_splits}`",
        f"- bin prior: empirical train-set joint/axis histogram with alpha `{args.bin_prior_alpha}`",
        "- motion prior: empirical train-set Gaussian negative log probability for body-pose first and second differences",
        f"- quality filter: `{args.quality_filter}`",
        f"- IMU-only quality filter: `{args.imu_quality_filter}`, scope `{args.imu_quality_filter_scope}`, feature set `{args.imu_quality_feature_set}`",
        "",
        "## Final Metrics",
        "",
        "| split | expected pose | mode pose | best sample pose | expected ori | expected acc MAE | acc comp max | entropy | sample variance |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| train | {final_train['expected_pose_error_deg']:.4f} | {final_train['mode_pose_error_deg']:.4f} | {final_train['best_sample_pose_error_deg']:.4f} | {final_train['expected_sensor_ori_error_deg']:.4f} | {final_train['expected_acc_mae']:.4f} | {final_train['acc_comp_max']:.4f} | {final_train['entropy']:.4f} | {final_train['sample_variance']:.6f} |",
        f"| val | {final_val['expected_pose_error_deg']:.4f} | {final_val['mode_pose_error_deg']:.4f} | {final_val['best_sample_pose_error_deg']:.4f} | {final_val['expected_sensor_ori_error_deg']:.4f} | {final_val['expected_acc_mae']:.4f} | {final_val['acc_comp_max']:.4f} | {final_val['entropy']:.4f} | {final_val['sample_variance']:.6f} |",
        f"| full | {final_full['expected_pose_error_deg']:.4f} | {final_full['mode_pose_error_deg']:.4f} | {final_full['best_sample_pose_error_deg']:.4f} | {final_full['expected_sensor_ori_error_deg']:.4f} | {final_full['expected_acc_mae']:.4f} | {final_full['acc_comp_max']:.4f} | {final_full['entropy']:.4f} | {final_full['sample_variance']:.6f} |",
        "",
        "## Calibration",
        "",
        f"- uncertainty-error correlation on val windows: `{corr:.6f}`",
        "",
        "## Interpretation",
        "",
        "Expectation and mode are the official inference outputs. Best-sample pose is diagnostic only.",
        "If best-sample improves while expectation/mode do not, the model is representing useful alternatives but inference/aggregation needs more work.",
    ]
    (out_dir / "uncertainty_full_dataset_report.md").write_text("\n".join(report))

    print("OUT_DIR", out_dir)
    print("BEST_EPOCH", best_epoch)
    print("BEST_VAL_EXPECTED_POSE", best_val)
    print("FINAL_TRAIN", final_train)
    print("FINAL_VAL", final_val)
    print("FINAL_FULL", final_full)
    print("UNCERTAINTY_ERROR_CORR", corr)


if __name__ == "__main__":
    main()
