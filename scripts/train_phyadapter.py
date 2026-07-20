import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from models.imuproj import freeze_module, latent_smooth_l1, load_imu_proj_checkpoint  # noqa: E402
from physics.rotations import axis_angle_to_matrix  # noqa: E402
from physics.skeleton import default_smpl_offsets  # noqa: E402
from physics.smpl_fk import forward_kinematics  # noqa: E402
from scripts.joint_limit_utils import (  # noqa: E402
    SweepConfig,
    center_and_scale,
    load_fixed_c_s,
    load_joint_limits_csv,
    make_variant_limits,
    write_csv,
)
from scripts.train_ttc_orientation_only_full_dataset import (  # noqa: E402
    ComboPosePrior,
    WindowDataset,
    acc_lambda_for_epoch,
    build_raw_imu_features,
    collate_batch,
    fit_combo_prior_stats,
    load_sequence_cache,
    normalize_sequences,
    parse_combo_prior_groups,
    split_sequences,
)
from scripts.train_ttc_uncertainty_full_dataset import (  # noqa: E402
    DistributionalIMUViT,
    SENSOR_JOINT_IDS,
    SENSORS,
    acc_metric_tensors,
    attach_imu_quality_scores,
    apply_c_s_to_bone,
    apply_sensor_object_motion_to_imu,
    build_windows_with_offset,
    combo_regularizer_energy_per_item,
    combo_regularizer_weight,
    configure_sensor_object_candidates,
    effective_c_s_for_batch,
    evaluate_loader,
    filter_windows_by_imu_quality,
    parse_vector3,
    pred_imu_from_pose,
    robust_clipped_huber,
    robust_clipped_huber_per_item,
    scalar_entropy,
    scalar_mean,
    score_window_imu_quality,
    second_difference_mid,
    sensor_anchor_positions,
    sensor_object_motion_components,
    summarize_imu_quality,
    total_energy_per_item,
)


def load_combo_prior_stats(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        rows_by_group = {}
        import csv

        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                group_name = row["group"]
                group = rows_by_group.setdefault(
                    group_name,
                    {
                        "joint_ids": [int(value) for value in row["joint_ids"].split()],
                        "joint_names": row["joint_names"].split("|"),
                        "dim": int(row["dim"]),
                        "count": int(row["count"]),
                        "mean": [],
                        "precision_rows": {},
                    },
                )
                if row["stat"] == "mean":
                    group["mean"].append(float(row["value"]))
                elif row["stat"] == "precision":
                    r = int(row["row"])
                    c = int(row["col"])
                    group["precision_rows"].setdefault(r, {})[c] = float(row["value"])
        stats = {"group_names": list(rows_by_group.keys()), "groups": {}, "source_role": "external", "source_name": "frozen_csv"}
        for group_name, group in rows_by_group.items():
            dim = group["dim"]
            precision = [
                [group["precision_rows"].get(r, {}).get(c, 0.0) for c in range(dim)]
                for r in range(dim)
            ]
            stats["groups"][group_name] = {
                "joint_ids": group["joint_ids"],
                "joint_names": group["joint_names"],
                "dim": dim,
                "count": group["count"],
                "mean": group["mean"],
                "precision": precision,
            }
        return stats
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return torch.load(path, map_location="cpu")


def skeleton_beta_basis(device, dtype):
    """Group-wise bone-length basis for the fixed 24-joint skeleton.

    This is intentionally skeleton-only: no SMPL mesh, no shapedirs, no
    fat/thin body surface. beta changes parent-child offsets used by FK, so it
    affects joint centers and acceleration while leaving local/global rotations
    unchanged.
    """

    basis = torch.zeros(10, 24, 3, device=device, dtype=dtype)
    all_non_root = torch.arange(1, 24, device=device)
    left_leg = torch.as_tensor([4, 7, 10], device=device)
    right_leg = torch.as_tensor([5, 8, 11], device=device)
    left_arm = torch.as_tensor([16, 18, 20, 22], device=device)
    right_arm = torch.as_tensor([17, 19, 21, 23], device=device)
    torso = torch.as_tensor([3, 6, 9, 12, 15], device=device)
    shoulders = torch.as_tensor([13, 14, 16, 17], device=device)
    hips = torch.as_tensor([1, 2], device=device)

    basis[0, all_non_root, :] = 1.0
    basis[1, torch.cat([left_leg, right_leg]), :] = 1.0
    basis[2, torch.cat([left_arm, right_arm]), :] = 1.0
    basis[3, torso, :] = 1.0
    basis[4, shoulders, 0] = 1.0
    basis[5, hips, 0] = 1.0
    basis[6, left_arm, :] = 1.0
    basis[7, right_arm, :] = 1.0
    basis[8, left_leg, :] = 1.0
    basis[9, right_leg, :] = 1.0
    return basis


def skeleton_beta_to_offsets(beta, max_scale=0.20):
    base = default_smpl_offsets(beta.device, beta.dtype)
    if beta is None:
        return base
    basis = skeleton_beta_basis(beta.device, beta.dtype)
    if beta.shape[-1] < basis.shape[0]:
        pad = beta.new_zeros(*beta.shape[:-1], basis.shape[0] - beta.shape[-1])
        beta = torch.cat([beta, pad], dim=-1)
    beta = beta[..., : basis.shape[0]]
    raw_delta = torch.einsum("bd,djc->bjc", beta, basis)
    scale = 1.0 + float(max_scale) * torch.tanh(raw_delta)
    scale[:, 0] = 1.0
    return base.reshape(1, 24, 3) * scale


def smpl_fk_flat_skeleton_beta(pose_axis_angle, beta=None, max_scale=0.20):
    local_rot = axis_angle_to_matrix(pose_axis_angle)
    offsets = skeleton_beta_to_offsets(beta, max_scale=max_scale) if beta is not None else None
    return forward_kinematics(local_rot, offsets=offsets)


def skeleton_beta_acceleration_prediction(
    pose_axis_angle,
    beta=None,
    c_s=None,
    acc_comp_mid=None,
    fps=60.0,
    acc_frame="world",
    gravity_vector=None,
    sensor_object_motion=None,
    sensor_object_place_logits=None,
    placement_scope="none",
    beta_max_scale=0.20,
):
    joint_pos, joint_rot = smpl_fk_flat_skeleton_beta(pose_axis_angle, beta=beta, max_scale=beta_max_scale)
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


def skeleton_beta_acceleration_energy_per_item(
    pose_axis_angle,
    beta,
    target_acc,
    c_s,
    acc_comp_mid,
    args,
    sensor_object_motion=None,
    sensor_object_place_logits=None,
):
    pred_acc = skeleton_beta_acceleration_prediction(
        pose_axis_angle,
        beta=beta,
        c_s=c_s,
        acc_comp_mid=acc_comp_mid,
        fps=args.fps,
        acc_frame=args.acc_frame,
        gravity_vector=parse_vector3(args.gravity_vector, pose_axis_angle.device, pose_axis_angle.dtype),
        sensor_object_motion=sensor_object_motion,
        sensor_object_place_logits=sensor_object_place_logits,
        placement_scope=getattr(args, "sensor_object_candidate_scope", "none"),
        beta_max_scale=getattr(args, "skeleton_beta_max_scale", 0.20),
    )
    return robust_clipped_huber_per_item(pred_acc - target_acc[:, 1:-1], clip=args.acc_clip, delta=args.acc_huber_delta), pred_acc


class HybridDistributionalIMUViT(nn.Module):
    """Frozen IMUProj + trainable PhyAdapter with the existing pose/env heads."""

    def __init__(self, imu_proj, seq_len, center, scale, args, mount_limit_rad=None):
        super().__init__()
        self.imu_proj = freeze_module(imu_proj)
        self.latent_mode = str(args.imu_proj_latent_mode)
        if self.latent_mode == "mean":
            adapter_input_dim = imu_proj.d_model
        elif self.latent_mode == "sensor_flat":
            adapter_input_dim = imu_proj.d_model * imu_proj.sensor_count
        else:
            raise ValueError(f"Unsupported imu_proj_latent_mode={self.latent_mode}")
        self.adapter = DistributionalIMUViT(
            seq_len=seq_len,
            input_dim=adapter_input_dim,
            center=center,
            scale=scale,
            n_bins=args.n_bins,
            d_model=args.adapter_d_model,
            depth=args.adapter_depth,
            nhead=args.adapter_nhead,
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
        )
        self.skeleton_beta_enabled = not bool(args.disable_skeleton_beta)
        self.skeleton_beta_dim = int(args.skeleton_beta_dim)
        self.skeleton_beta_limit = float(args.skeleton_beta_limit)
        self.skeleton_beta_max_scale = float(args.skeleton_beta_max_scale)
        self.skeleton_beta_head = nn.Sequential(
            nn.LayerNorm(adapter_input_dim),
            nn.Linear(adapter_input_dim, self.skeleton_beta_dim),
        )
        nn.init.zeros_(self.skeleton_beta_head[-1].weight)
        nn.init.zeros_(self.skeleton_beta_head[-1].bias)

    def adapter_features(self, x):
        with torch.no_grad():
            if self.latent_mode == "mean":
                return self.imu_proj.encode(x)
            z_sensor = self.imu_proj.encode(x, return_sensor_tokens=True)
            return z_sensor.reshape(z_sensor.shape[0], z_sensor.shape[1], -1)

    @property
    def input_proj(self):
        return self.adapter.input_proj

    @property
    def body_head(self):
        return self.adapter.body_head

    @property
    def root_head(self):
        return self.adapter.root_head

    @property
    def sensor_object_head(self):
        return self.adapter.sensor_object_head

    @property
    def sensor_object_motion_head(self):
        return self.adapter.sensor_object_motion_head

    @property
    def sensor_object_place_head(self):
        return self.adapter.sensor_object_place_head

    @property
    def acc_comp_head(self):
        return self.adapter.acc_comp_head

    @property
    def mount_head(self):
        return self.adapter.mount_head

    def encode_target(self, x):
        return self.adapter_features(x)

    def encode_reconstruction(self, x_hat):
        if self.latent_mode == "mean":
            return self.imu_proj.encode(x_hat)
        z_sensor = self.imu_proj.encode(x_hat, return_sensor_tokens=True)
        return z_sensor.reshape(z_sensor.shape[0], z_sensor.shape[1], -1)

    def forward(self, x):
        return self.adapter(self.adapter_features(x))

    def trainable_parameters(self):
        params = list(self.adapter.parameters())
        if self.skeleton_beta_enabled:
            params += list(self.skeleton_beta_head.parameters())
        return params

    def skeleton_beta_from_features(self, features):
        if not self.skeleton_beta_enabled:
            return features.new_zeros(features.shape[0], self.skeleton_beta_dim)
        pooled = features.mean(dim=1)
        raw = self.skeleton_beta_head(pooled)
        return self.skeleton_beta_limit * torch.tanh(raw)

    def forward_with_beta(self, x):
        features = self.adapter_features(x)
        outputs = self.adapter(features)
        beta = self.skeleton_beta_from_features(features)
        return (*outputs, beta)

    def skeleton_beta_prior_loss(self, beta, sigma=1.0):
        if not self.skeleton_beta_enabled:
            return beta.new_tensor(0.0)
        return ((beta / max(float(sigma), 1e-6)) ** 2).mean()

    def skeleton_beta_summary(self, beta):
        if beta is None:
            return {
                "skeleton_beta_mean_abs": 0.0,
                "skeleton_beta_rms": 0.0,
                "skeleton_beta_max_abs": 0.0,
                "skeleton_beta_offset_scale_mean_abs": 0.0,
                "skeleton_beta_offset_scale_max_abs": 0.0,
            }
        beta_detached = beta.detach()
        offsets = skeleton_beta_to_offsets(beta_detached, max_scale=self.skeleton_beta_max_scale)
        base = default_smpl_offsets(beta_detached.device, beta_detached.dtype).reshape(1, 24, 3)
        denom = base.abs().clamp_min(1e-8)
        active = base.abs() > 1e-8
        rel = torch.zeros_like(offsets)
        rel[active.expand_as(offsets)] = (offsets[active.expand_as(offsets)] - base.expand_as(offsets)[active.expand_as(offsets)]) / denom.expand_as(offsets)[active.expand_as(offsets)]
        return {
            "skeleton_beta_mean_abs": float(beta_detached.abs().mean()),
            "skeleton_beta_rms": float(torch.sqrt((beta_detached * beta_detached).mean())),
            "skeleton_beta_max_abs": float(beta_detached.abs().max()),
            "skeleton_beta_offset_scale_mean_abs": float(rel.abs().mean()),
            "skeleton_beta_offset_scale_max_abs": float(rel.abs().max()),
        }

    def expectation_pose(self, *args, **kwargs):
        return self.adapter.expectation_pose(*args, **kwargs)

    def mode_pose(self, *args, **kwargs):
        return self.adapter.mode_pose(*args, **kwargs)

    def sample_poses(self, *args, **kwargs):
        return self.adapter.sample_poses(*args, **kwargs)

    def compose_pose(self, *args, **kwargs):
        return self.adapter.compose_pose(*args, **kwargs)

    def sensor_object_prior_loss(self, *args, **kwargs):
        return self.adapter.sensor_object_prior_loss(*args, **kwargs)

    def sensor_object_summary(self, *args, **kwargs):
        return self.adapter.sensor_object_summary(*args, **kwargs)

    def sensor_object_placement_summary(self, *args, **kwargs):
        return self.adapter.sensor_object_placement_summary(*args, **kwargs)

    def acc_compensation_residual(self, *args, **kwargs):
        return self.adapter.acc_compensation_residual(*args, **kwargs)

    def acc_comp_prior_loss(self, *args, **kwargs):
        return self.adapter.acc_comp_prior_loss(*args, **kwargs)

    def acc_comp_barrier_loss(self, *args, **kwargs):
        return self.adapter.acc_comp_barrier_loss(*args, **kwargs)

    def acc_comp_summary(self, *args, **kwargs):
        return self.adapter.acc_comp_summary(*args, **kwargs)

    def effective_c_s(self, *args, **kwargs):
        return self.adapter.effective_c_s(*args, **kwargs)


def apply_imu_clean_preset(args):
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


def pad_mid_acc_to_window(pred_mid, target_like):
    if pred_mid.shape[1] == target_like.shape[1]:
        return pred_mid
    if pred_mid.shape[1] != target_like.shape[1] - 2:
        raise ValueError(f"Cannot pad mid acceleration length {pred_mid.shape[1]} to window {target_like.shape[1]}")
    acc = pred_mid.new_zeros(target_like.shape)
    acc[:, 1:-1] = pred_mid
    acc[:, 0] = pred_mid[:, 0]
    acc[:, -1] = pred_mid[:, -1]
    return acc


def weighted_mean(value, weight):
    return float(weight) * value.mean()


def sum_loss_terms(loss_terms, reference):
    total = reference.new_tensor(0.0)
    for value in loss_terms.values():
        total = total + value
    return total


def normalized_reconstructed_features(
    model,
    pose,
    batch,
    c_s_eff,
    sensor_object_motion,
    sensor_object_place_logits,
    acc_comp_mid,
    skeleton_beta,
    normalizer,
    args,
):
    target_acc = batch["target_acc"].to(pose.device)
    if args.latent_recon_acc_source == "input":
        acc = target_acc
    elif args.latent_recon_acc_source == "zero":
        acc = torch.zeros_like(target_acc)
    elif args.latent_recon_acc_source == "decoder":
        pred_mid = skeleton_beta_acceleration_prediction(
            pose,
            beta=skeleton_beta,
            c_s=c_s_eff,
            acc_comp_mid=acc_comp_mid,
            fps=args.fps,
            acc_frame=args.acc_frame,
            gravity_vector=parse_vector3(args.gravity_vector, pose.device, pose.dtype),
            sensor_object_motion=sensor_object_motion,
            sensor_object_place_logits=sensor_object_place_logits,
            placement_scope=getattr(args, "sensor_object_candidate_scope", "none"),
            beta_max_scale=getattr(args, "skeleton_beta_max_scale", 0.20),
        )
        acc = pad_mid_acc_to_window(pred_mid, target_acc)
    else:
        raise ValueError(f"Unknown latent_recon_acc_source={args.latent_recon_acc_source!r}")
    pred_imu, _ = pred_imu_from_pose(pose, c_s_eff, sensor_object_motion=sensor_object_motion)
    raw = build_raw_imu_features(acc.reshape(-1, acc.shape[-2], acc.shape[-1]), pred_imu.reshape(-1, pred_imu.shape[-3], 3, 3))
    raw = raw.reshape(pose.shape[0], pose.shape[1], -1)
    mean = normalizer["mean"].to(device=pose.device, dtype=raw.dtype).reshape(1, 1, -1)
    std = normalizer["std"].to(device=pose.device, dtype=raw.dtype).reshape(1, 1, -1)
    return (raw - mean) / std


def train_epoch_hybrid(model, loader, opt, device, c_s, lower, upper, hinge_axis_rows, combo_prior, normalizer, args, epoch):
    model.train()
    model.imu_proj.eval()
    totals = defaultdict(float)
    counts = defaultdict(float)
    current_lambda_acc = acc_lambda_for_epoch(epoch, args.lambda_acc, args.acc_zero_epochs, args.acc_warmup_epochs)
    for batch_idx, batch in enumerate(loader, start=1):
        x = batch["features"].to(device)
        target_ori = batch["target_ori"].to(device)
        target_acc = batch["target_acc"].to(device)
        batch_size = x.shape[0]

        opt.zero_grad(set_to_none=True)
        root_pose, logits, sensor_object_residual, sensor_object_motion, sensor_object_place_logits, acc_comp, skeleton_beta = model.forward_with_beta(x)
        c_s_eff, mount_prior = effective_c_s_for_batch(model, c_s, batch, None, device)
        expect_pose, prob = model.expectation_pose(root_pose, logits)
        expect_pose = model.compose_pose(expect_pose, sensor_object_residual)
        acc_comp_mid = acc_comp[:, 1:-1]

        _, parts = total_energy_per_item(
            expect_pose,
            target_ori,
            target_acc,
            c_s_eff,
            lower,
            upper,
            hinge_axis_rows,
            combo_prior,
            None,
            prob,
            None,
            args,
            lambda_acc=0.0,
            acc_comp_mid=None,
            sensor_object_motion=sensor_object_motion,
            sensor_object_place_logits=sensor_object_place_logits,
        )
        e_acc_beta, _ = skeleton_beta_acceleration_energy_per_item(
            expect_pose,
            skeleton_beta,
            target_acc,
            c_s_eff,
            acc_comp_mid,
            args,
            sensor_object_motion=sensor_object_motion,
            sensor_object_place_logits=sensor_object_place_logits,
        )
        parts["e_acc_fixed_offsets"] = parts["e_acc"]
        parts["e_acc"] = e_acc_beta

        combo_reg_weight = combo_regularizer_weight(epoch, args)
        combo_regularizer = combo_regularizer_energy_per_item(expect_pose, combo_prior, args).mean()

        sensor_object_prior = model.sensor_object_prior_loss(sensor_object_residual, sensor_object_motion)
        skeleton_beta_prior = model.skeleton_beta_prior_loss(skeleton_beta, sigma=args.skeleton_beta_prior_sigma)
        acc_comp_prior = model.acc_comp_prior_loss(acc_comp)
        acc_comp_barrier = model.acc_comp_barrier_loss(
            acc_comp,
            start_ratio=args.acc_comp_barrier_start,
            tail_fraction=args.acc_comp_barrier_tail_fraction,
        )

        latent_loss = x.new_tensor(0.0)
        if args.lambda_latent > 0:
            z_target = model.encode_target(x)
            x_hat = normalized_reconstructed_features(
                model,
                expect_pose,
                batch,
                c_s_eff,
                sensor_object_motion,
                sensor_object_place_logits,
                acc_comp_mid,
                skeleton_beta,
                normalizer,
                args,
            )
            z_hat = model.encode_reconstruction(x_hat)
            latent_loss = latent_smooth_l1(z_hat, z_target)

        include_raw_recon = args.objective_mode == "raw_plus_latent"
        zero = x.new_tensor(0.0)
        loss_terms = {
            "loss_raw_ori": weighted_mean(parts["e_ori"], args.lambda_ori) if include_raw_recon else zero,
            "loss_raw_acc": weighted_mean(e_acc_beta, current_lambda_acc) if include_raw_recon else zero,
            "loss_raw_combo_gated": weighted_mean(parts["e_combo_gate"] * parts["e_combo"], args.lambda_combo)
            if include_raw_recon
            else zero,
            "loss_constraint_range": weighted_mean(parts["e_range"], args.lambda_range),
            "loss_constraint_hinge": weighted_mean(parts["e_hinge"], args.lambda_hinge),
            "loss_constraint_temp": weighted_mean(parts["e_temp"], args.lambda_temp),
            "loss_combo_regularizer": float(args.lambda_combo) * float(combo_reg_weight) * combo_regularizer,
            "loss_sensor_object_prior": float(args.lambda_sensor_object_prior) * sensor_object_prior,
            "loss_mount_prior": float(args.lambda_mount_prior) * mount_prior,
            "loss_skeleton_beta_prior": float(args.lambda_skeleton_beta_prior) * skeleton_beta_prior,
            "loss_acc_comp_prior": float(args.lambda_acc_comp_prior) * acc_comp_prior,
            "loss_acc_comp_barrier": float(args.lambda_acc_comp_barrier) * acc_comp_barrier,
            "loss_latent": float(args.lambda_latent) * latent_loss,
        }
        loss_groups = {
            "loss_group_raw_recon": loss_terms["loss_raw_ori"] + loss_terms["loss_raw_acc"],
            "loss_group_constraints": loss_terms["loss_constraint_range"]
            + loss_terms["loss_constraint_hinge"]
            + loss_terms["loss_constraint_temp"],
            "loss_group_regularizers": loss_terms["loss_raw_combo_gated"]
            + loss_terms["loss_combo_regularizer"]
            + loss_terms["loss_sensor_object_prior"]
            + loss_terms["loss_mount_prior"]
            + loss_terms["loss_skeleton_beta_prior"]
            + loss_terms["loss_acc_comp_prior"]
            + loss_terms["loss_acc_comp_barrier"],
            "loss_group_latent": loss_terms["loss_latent"],
        }
        loss = sum_loss_terms(loss_terms, x)

        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), args.grad_clip)
        opt.step()

        totals["loss_total"] += float(loss.detach()) * batch_size
        totals["latent_loss"] += float(latent_loss.detach()) * batch_size
        for key, value in loss_terms.items():
            totals[key] += float(value.detach()) * batch_size
        for key, value in loss_groups.items():
            totals[key] += float(value.detach()) * batch_size
        totals["entropy"] += scalar_entropy(prob) * batch_size
        totals["e_sensor_object_prior"] += float(sensor_object_prior.detach()) * batch_size
        totals["e_mount_prior"] += float(mount_prior.detach()) * batch_size
        totals["e_skeleton_beta_prior"] += float(skeleton_beta_prior.detach()) * batch_size
        totals["e_acc_comp_prior"] += float(acc_comp_prior.detach()) * batch_size
        totals["e_acc_comp_barrier"] += float(acc_comp_barrier.detach()) * batch_size
        totals["lambda_acc"] += float(current_lambda_acc) * batch_size
        for key, value in model.skeleton_beta_summary(skeleton_beta).items():
            totals[key] += value * batch_size
        for key, value in model.acc_comp_summary(acc_comp).items():
            totals[key] += value * batch_size
        totals["combo_regularizer_loss"] += float(combo_regularizer.detach()) * batch_size
        totals["combo_regularizer_weight"] += float(combo_reg_weight) * batch_size
        for key, value in parts.items():
            totals[key] += scalar_mean(value) * batch_size
        for key in list(totals):
            counts[key] += batch_size

        if args.progress_every > 0 and (batch_idx == 1 or batch_idx % args.progress_every == 0 or batch_idx == len(loader)):
            print(
                f"  hybrid epoch={epoch:03d} batch={batch_idx}/{len(loader)} "
                f"loss={float(loss.detach()):.5f} ori={scalar_mean(parts['e_ori']):.5f} "
                f"acc={scalar_mean(e_acc_beta):.5f} lam_acc={current_lambda_acc:.5f} "
                f"beta={float(skeleton_beta.abs().mean().detach()):.4f} "
                f"raw={float(loss_groups['loss_group_raw_recon'].detach()):.5f} "
                f"reg={float(loss_groups['loss_group_regularizers'].detach()):.5f} "
                f"latent={float(latent_loss.detach()):.5f} entropy={scalar_entropy(prob):.3f}",
                flush=True,
            )
    return {key: totals[key] / max(1.0, counts[key]) for key in totals}


def evaluate_skeleton_beta_acc_loader(model, loader, device, c_s, args, max_batches=0):
    model.eval()
    totals = defaultdict(float)
    counts = defaultdict(float)
    rows = []
    beta_chunks = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            if max_batches and batch_idx > max_batches:
                break
            x = batch["features"].to(device)
            target_acc = batch["target_acc"].to(device)
            batch_size = x.shape[0]
            root_pose, logits, sensor_object_residual, sensor_object_motion, sensor_object_place_logits, acc_comp, skeleton_beta = model.forward_with_beta(x)
            c_s_eff, _ = effective_c_s_for_batch(model, c_s, batch, None, device)
            expect_pose, _ = model.expectation_pose(root_pose, logits)
            expect_pose = model.compose_pose(expect_pose, sensor_object_residual)
            acc_comp_mid = acc_comp[:, 1:-1]
            pred_acc = skeleton_beta_acceleration_prediction(
                expect_pose,
                beta=skeleton_beta,
                c_s=c_s_eff,
                acc_comp_mid=acc_comp_mid,
                fps=args.fps,
                acc_frame=args.acc_frame,
                gravity_vector=parse_vector3(args.gravity_vector, device, expect_pose.dtype),
                sensor_object_motion=sensor_object_motion,
                sensor_object_place_logits=sensor_object_place_logits,
                placement_scope=getattr(args, "sensor_object_candidate_scope", "none"),
                beta_max_scale=args.skeleton_beta_max_scale,
            )
            target_mid = target_acc[:, 1:-1]
            metric_items = acc_metric_tensors(pred_acc, target_mid)
            loss = robust_clipped_huber(pred_acc - target_mid, clip=args.acc_clip, delta=args.acc_huber_delta)
            beta_prior = model.skeleton_beta_prior_loss(skeleton_beta, sigma=args.skeleton_beta_prior_sigma)
            beta_summary = model.skeleton_beta_summary(skeleton_beta)

            totals["skeleton_beta_acc_mae"] += float(metric_items["mae"].mean()) * batch_size
            totals["skeleton_beta_acc_rmse"] += float(metric_items["rmse"].mean()) * batch_size
            totals["skeleton_beta_acc_max_abs"] += float(metric_items["max_abs"].mean()) * batch_size
            totals["skeleton_beta_acc_loss"] += float(loss.detach()) * batch_size
            totals["skeleton_beta_prior_loss"] += float(beta_prior.detach()) * batch_size
            for key, value in beta_summary.items():
                totals[key] += value * batch_size
            for key in list(totals):
                counts[key] += batch_size

            offsets = skeleton_beta_to_offsets(skeleton_beta, max_scale=args.skeleton_beta_max_scale)
            base = default_smpl_offsets(device, skeleton_beta.dtype).reshape(1, 24, 3)
            rel = torch.zeros_like(offsets)
            active = base.abs() > 1e-8
            rel[active.expand_as(offsets)] = (
                offsets[active.expand_as(offsets)] - base.expand_as(offsets)[active.expand_as(offsets)]
            ) / base.abs().clamp_min(1e-8).expand_as(offsets)[active.expand_as(offsets)]
            beta_chunks.append(skeleton_beta.detach().cpu())
            for i in range(batch_size):
                row = {
                    "sequence": batch["seq_name"][i],
                    "window_start": int(batch["start"][i]),
                    "window_end": int(batch["end"][i]),
                    "skeleton_beta_acc_mae": float(metric_items["mae"][i]),
                    "skeleton_beta_acc_rmse": float(metric_items["rmse"][i]),
                    "skeleton_beta_acc_max_abs": float(metric_items["max_abs"][i]),
                    "skeleton_beta_norm": float(skeleton_beta[i].norm()),
                    "skeleton_beta_mean_abs": float(skeleton_beta[i].abs().mean()),
                    "skeleton_offset_rel_mean_abs": float(rel[i].abs().mean()),
                    "skeleton_offset_rel_max_abs": float(rel[i].abs().max()),
                }
                for beta_id in range(skeleton_beta.shape[1]):
                    row[f"beta_{beta_id:02d}"] = float(skeleton_beta[i, beta_id])
                rows.append(row)
    summary = {key: totals[key] / max(1.0, counts[key]) for key in totals}
    beta_tensor = torch.cat(beta_chunks, dim=0) if beta_chunks else torch.empty(0)
    return summary, rows, beta_tensor


def main():
    parser = argparse.ArgumentParser(description="Train PhyAdapter with the Auto-Adaptive Physics Decoder.")
    parser.add_argument("--dataset_dir", default="/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis")
    parser.add_argument("--imu_proj_ckpt", required=True)
    parser.add_argument("--c_s_pt", default="configs/constants/dip_sparse6_c_s.json")
    parser.add_argument("--joint_limits_csv", default="configs/constants/joint_angle_limits.csv")
    parser.add_argument("--combo_prior_pt", default="configs/constants/combo_prior_stats.csv")
    parser.add_argument("--out_dir", default="outputs/main_mocap/dip/full/six/known/seed_0")
    parser.add_argument("--window_len", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--progress_every", type=int, default=25)
    parser.add_argument("--adapter_d_model", type=int, default=128)
    parser.add_argument("--adapter_depth", type=int, default=4)
    parser.add_argument("--adapter_nhead", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--imu_proj_latent_mode", choices=["mean", "sensor_flat"], default="sensor_flat")
    parser.add_argument("--n_bins", type=int, default=31)
    parser.add_argument("--lambda_ori", type=float, default=10.0)
    parser.add_argument("--lambda_range", type=float, default=0.05)
    parser.add_argument("--lambda_hinge", type=float, default=0.05)
    parser.add_argument("--lambda_combo", type=float, default=1.0)
    parser.add_argument("--lambda_temp", type=float, default=0.001)
    parser.add_argument("--lambda_latent", type=float, default=0.0)
    parser.add_argument("--objective_mode", choices=["raw_plus_latent", "latent"], default="raw_plus_latent")
    parser.add_argument("--latent_recon_acc_source", choices=["input", "zero", "decoder"], default="input")
    parser.add_argument("--combo_prior_mode", choices=["additive", "regularizer", "robust_regularizer", "sample_select", "anatomical_regularizer"], default="regularizer")
    parser.add_argument("--combo_regularizer_start_epoch", type=int, default=3)
    parser.add_argument("--combo_regularizer_warmup_epochs", type=int, default=6)
    parser.add_argument("--combo_regularizer_margin", type=float, default=2.0)
    parser.add_argument("--combo_regularizer_huber_delta", type=float, default=1.0)
    parser.add_argument("--combo_prior_ori_gate_deg", type=float, default=5.0)
    parser.add_argument("--combo_prior_ori_gate_softness_deg", type=float, default=1.0)
    parser.add_argument("--combo_prior_reg", type=float, default=1e-3)
    parser.add_argument("--combo_prior_groups", default="right_upper,left_upper,right_lower,left_lower,spine")
    parser.add_argument("--combo_prior_fit_split", choices=["train", "all"], default="train")
    parser.add_argument("--center_mode", default="zero_maxabs")
    parser.add_argument("--hinge_axis_mode", default="maxabs")
    parser.add_argument("--offaxis_deg", type=float, default=360.0)
    parser.add_argument("--tight_wrist_ankle_scale", type=float, default=1.0)
    parser.add_argument("--range_scale", type=float, default=1.0)
    parser.add_argument("--pose_downsample_factor", type=int, default=2)
    parser.add_argument("--sensor_object_highfreq", action="store_true")
    parser.add_argument("--sensor_object_limit_deg", type=float, default=3.0)
    parser.add_argument("--lambda_sensor_object_prior", type=float, default=0.01)
    parser.add_argument("--sensor_object_candidate_scope", choices=["none", "hands_pelvis", "custom"], default="hands_pelvis")
    parser.add_argument(
        "--sensor_object_candidate_joints",
        default="",
        help="Custom placement candidates, e.g. L_LowArm:20,19,0;R_LowArm:21,19,0;Pelvis:0,1,2.",
    )
    parser.add_argument("--sensor_object_disentangle", action="store_true")
    parser.add_argument("--sensor_object_rot_limit_deg", type=float, default=10.0)
    parser.add_argument("--sensor_object_trans_limit_m", type=float, default=0.005)
    parser.add_argument("--sensor_object_place_init_default_logit", type=float, default=0.0)
    parser.add_argument("--sensor_object_place_affects_orientation", action="store_true")
    parser.add_argument("--disable_skeleton_beta", action="store_true")
    parser.add_argument("--skeleton_beta_dim", type=int, default=10)
    parser.add_argument("--skeleton_beta_limit", type=float, default=1.0)
    parser.add_argument("--skeleton_beta_max_scale", type=float, default=0.20)
    parser.add_argument("--lambda_skeleton_beta_prior", type=float, default=0.001)
    parser.add_argument("--skeleton_beta_prior_sigma", type=float, default=1.0)
    parser.add_argument("--eval_lr_mirror", action="store_true")
    parser.add_argument("--eval_lr_mirror_best", action="store_true")
    parser.add_argument("--multi_view_kinematic", action="store_true")
    parser.add_argument("--multi_view_weight", type=float, default=0.1)
    parser.add_argument("--multi_view_max_splits", type=int, default=0)
    parser.add_argument("--learn_sensor_mounting", action="store_true")
    parser.add_argument("--mount_limit_deg", type=float, default=5.0)
    parser.add_argument("--lambda_mount_prior", type=float, default=0.02)
    parser.add_argument("--acc_compensation", action="store_true")
    parser.add_argument("--acc_comp_limit", type=float, default=3.0)
    parser.add_argument("--lambda_acc", type=float, default=0.0)
    parser.add_argument("--acc_zero_epochs", type=int, default=2)
    parser.add_argument("--acc_warmup_epochs", type=int, default=6)
    parser.add_argument("--acc_clip", type=float, default=5.0)
    parser.add_argument("--acc_huber_delta", type=float, default=1.0)
    parser.add_argument("--acc_frame", default="sensor_minus_gravity")
    parser.add_argument("--lambda_acc_comp_prior", type=float, default=0.01)
    parser.add_argument("--lambda_acc_comp_barrier", type=float, default=0.0)
    parser.add_argument("--acc_comp_barrier_start", type=float, default=0.5)
    parser.add_argument("--acc_comp_barrier_tail_fraction", type=float, default=0.01)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--gravity_vector", default="0,-9.81,0")
    parser.add_argument("--stage_a_epochs", type=int, default=3)
    parser.add_argument("--stage_b_epochs", type=int, default=3)
    parser.add_argument("--stage_c_epochs", type=int, default=2)
    parser.add_argument("--stage_d_samples", type=int, default=8)
    parser.add_argument("--eval_samples", type=int, default=0)
    parser.add_argument("--eval_tau_gumbel", type=float, default=0.5)
    parser.add_argument("--tau_gumbel_start", type=float, default=1.0)
    parser.add_argument("--tau_gumbel_end", type=float, default=0.5)
    parser.add_argument("--tau_E_start", type=float, default=0.3)
    parser.add_argument("--tau_E_end", type=float, default=0.1)
    parser.add_argument("--lambda_bin_prior", type=float, default=0.0)
    parser.add_argument("--lambda_vel_prior", type=float, default=0.0)
    parser.add_argument("--lambda_pose_accel_prior", type=float, default=0.0)
    parser.add_argument("--bin_prior_alpha", type=float, default=1.0)
    parser.add_argument("--anatomical_regularizer_margin_deg", type=float, default=15.0)
    parser.add_argument("--anatomical_regularizer_huber_delta_deg", type=float, default=5.0)
    parser.add_argument("--imu_clean_mode", choices=["none", "basic", "expanded", "strict"], default="basic")
    parser.add_argument("--imu_quality_filter", action="store_true")
    parser.add_argument("--imu_quality_keep_quantile", type=float, default=1.0)
    parser.add_argument("--imu_quality_max_score", type=float, default=0.0)
    parser.add_argument("--imu_quality_filter_scope", choices=["train_only", "all"], default="train_only")
    parser.add_argument("--imu_quality_feature_set", choices=["basic", "pelvis", "expanded"], default="basic")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    configure_sensor_object_candidates(args.sensor_object_candidate_joints)
    apply_imu_clean_preset(args)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    paths = sorted(Path(args.dataset_dir).glob("*.pkl"))
    if not paths:
        raise FileNotFoundError(f"No .pkl files found in {args.dataset_dir}")
    sequences = [load_sequence_cache(path) for path in paths]
    train_names, val_names = split_sequences([seq.name for seq in sequences], args.val_ratio, args.seed)
    normalizer = normalize_sequences(sequences, train_names)
    torch.save(normalizer, out_dir / "imu_feature_normalizer.pt")

    train_windows = build_windows_with_offset(sequences, train_names, args.window_len, args.stride, 0)
    val_windows = build_windows_with_offset(sequences, val_names, args.window_len, args.stride, 0)
    full_windows = build_windows_with_offset(sequences, [seq.name for seq in sequences], args.window_len, args.stride, 0)
    imu_quality_summary = {}
    if args.imu_quality_filter:
        train_q = score_window_imu_quality(sequences, train_windows)
        val_q = score_window_imu_quality(sequences, val_windows)
        train_q, stats = attach_imu_quality_scores(train_q, train_q, feature_set=args.imu_quality_feature_set)
        val_q, _ = attach_imu_quality_scores(val_q, train_q, feature_set=args.imu_quality_feature_set)
        train_windows, kept_train, threshold = filter_windows_by_imu_quality(
            train_windows,
            train_q,
            keep_quantile=args.imu_quality_keep_quantile,
            max_score=args.imu_quality_max_score,
        )
        imu_quality_summary = {
            "threshold": threshold,
            "train_before": len(train_q),
            "train_after": len(train_windows),
            "kept_train": summarize_imu_quality(kept_train),
            "stats": stats,
            "scope": args.imu_quality_filter_scope,
            "feature_set": args.imu_quality_feature_set,
        }
        if args.imu_quality_filter_scope == "all":
            val_windows, kept_val, _ = filter_windows_by_imu_quality(
                val_windows,
                val_q,
                keep_quantile=args.imu_quality_keep_quantile,
                max_score=args.imu_quality_max_score,
            )
            imu_quality_summary["val_after"] = len(val_windows)
            imu_quality_summary["kept_val"] = summarize_imu_quality(kept_val)

    train_loader = DataLoader(WindowDataset(sequences, train_windows), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=collate_batch)
    val_loader = DataLoader(WindowDataset(sequences, val_windows), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=collate_batch)
    full_loader = DataLoader(WindowDataset(sequences, full_windows), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=collate_batch)

    c_s = load_fixed_c_s(args.c_s_pt, device)
    base_lower, base_upper = load_joint_limits_csv(args.joint_limits_csv, device)
    cfg = SweepConfig(
        name="hybrid",
        center_mode=args.center_mode,
        hinge=True,
        hinge_axis_mode=args.hinge_axis_mode,
        offaxis_deg=args.offaxis_deg,
        tight_wrist_ankle_scale=args.tight_wrist_ankle_scale,
        lambda_limit=args.lambda_range,
        range_scale=args.range_scale,
    )
    lower, upper, hinge_axis_rows = make_variant_limits(base_lower, base_upper, cfg)
    center, scale = center_and_scale(lower, upper, cfg.center_mode, cfg.range_scale)

    group_names = parse_combo_prior_groups(args.combo_prior_groups)
    if args.combo_prior_pt:
        combo_path = Path(args.combo_prior_pt)
        if not combo_path.exists():
            raise FileNotFoundError(f"Frozen combo prior file not found: {combo_path}")
        combo_stats = load_combo_prior_stats(combo_path)
    else:
        combo_fit_names = train_names if args.combo_prior_fit_split == "train" else [seq.name for seq in sequences]
        combo_stats = fit_combo_prior_stats(sequences, combo_fit_names, group_names, reg=args.combo_prior_reg)
    combo_prior = ComboPosePrior(combo_stats).to(device)
    torch.save(combo_stats, out_dir / "combo_prior_stats.pt")

    imu_proj, imu_payload = load_imu_proj_checkpoint(args.imu_proj_ckpt, map_location=device)
    imu_proj = imu_proj.to(device)
    mount_limit_rad = None
    if args.learn_sensor_mounting:
        mount_limit_rad = torch.full((6, 3), torch.deg2rad(torch.tensor(float(args.mount_limit_deg))), device=device)
    model = HybridDistributionalIMUViT(imu_proj, args.window_len, center, scale, args, mount_limit_rad=mount_limit_rad).to(device)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_rows = []
    best_val = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        train_energy = train_epoch_hybrid(model, train_loader, opt, device, c_s, lower, upper, hinge_axis_rows, combo_prior, normalizer, args, epoch)
        train_summary, _, _ = evaluate_loader(model, train_loader, device, c_s, None, lower, upper, hinge_axis_rows, combo_prior, None, None, args)
        val_summary, val_rows, per_joint_rows = evaluate_loader(model, val_loader, device, c_s, None, lower, upper, hinge_axis_rows, combo_prior, None, None, args)
        val_beta_summary, val_beta_rows, val_beta_tensor = evaluate_skeleton_beta_acc_loader(model, val_loader, device, c_s, args)
        row = {
            "epoch": epoch,
            **{f"train_energy_{k}": v for k, v in train_energy.items()},
            "train_pose": train_summary["expected_pose_error_deg"],
            "train_ori": train_summary["expected_sensor_ori_error_deg"],
            "val_pose": val_summary["expected_pose_error_deg"],
            "val_ori": val_summary["expected_sensor_ori_error_deg"],
            "val_acc": val_beta_summary.get("skeleton_beta_acc_mae", float("nan")),
            "val_acc_fixed_offsets": val_summary["expected_acc_mae"],
            "latent_loss": train_energy.get("latent_loss", 0.0),
            **{f"val_{k}": v for k, v in val_beta_summary.items()},
        }
        train_rows.append(row)
        write_csv(out_dir / "hybrid_train_log.csv", train_rows)
        write_csv(out_dir / "hybrid_val_metrics.csv", val_rows)
        write_csv(out_dir / "hybrid_final_per_joint_error.csv", per_joint_rows)
        write_csv(out_dir / "hybrid_val_skeleton_beta_predictions.csv", val_beta_rows)
        torch.save(val_beta_tensor, out_dir / "hybrid_val_skeleton_beta_predictions.pt")
        if val_summary["expected_pose_error_deg"] < best_val:
            best_val = val_summary["expected_pose_error_deg"]
            best_epoch = epoch
            torch.save({"model": model.adapter.state_dict(), "args": vars(args), "epoch": epoch}, out_dir / "hybrid_best_adapter.pt")
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out_dir / "hybrid_best_model.pt")
        torch.save({"model": model.adapter.state_dict(), "args": vars(args), "epoch": epoch}, out_dir / "hybrid_final_adapter.pt")
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out_dir / "hybrid_final_model.pt")
        print(
            f"epoch={epoch:03d} train_pose={train_summary['expected_pose_error_deg']:.2f} "
            f"val_pose={val_summary['expected_pose_error_deg']:.2f} val_ori={val_summary['expected_sensor_ori_error_deg']:.2f} "
            f"val_acc={val_beta_summary.get('skeleton_beta_acc_mae', float('nan')):.3f} "
            f"beta={val_beta_summary.get('skeleton_beta_mean_abs', 0.0):.4f} "
            f"latent={train_energy.get('latent_loss', 0.0):.5f}",
            flush=True,
        )

    final_train, _, _ = evaluate_loader(model, train_loader, device, c_s, None, lower, upper, hinge_axis_rows, combo_prior, None, None, args)
    final_val, val_rows, per_joint_rows = evaluate_loader(model, val_loader, device, c_s, None, lower, upper, hinge_axis_rows, combo_prior, None, None, args)
    final_full, _, _ = evaluate_loader(model, full_loader, device, c_s, None, lower, upper, hinge_axis_rows, combo_prior, None, None, args)
    final_val_beta, final_val_beta_rows, final_val_beta_tensor = evaluate_skeleton_beta_acc_loader(model, val_loader, device, c_s, args)
    final_full_beta, final_full_beta_rows, final_full_beta_tensor = evaluate_skeleton_beta_acc_loader(model, full_loader, device, c_s, args)
    write_csv(out_dir / "hybrid_final_val_skeleton_beta_predictions.csv", final_val_beta_rows)
    write_csv(out_dir / "hybrid_final_full_skeleton_beta_predictions.csv", final_full_beta_rows)
    torch.save(final_val_beta_tensor, out_dir / "hybrid_final_val_skeleton_beta_predictions.pt")
    torch.save(final_full_beta_tensor, out_dir / "hybrid_final_full_skeleton_beta_predictions.pt")
    summary = {
        "script": "train_phyadapter.py",
        "args": vars(args),
        "imu_proj_checkpoint": args.imu_proj_ckpt,
        "imu_proj_config": imu_payload.get("config", {}),
        "imu_proj_latent_mode": args.imu_proj_latent_mode,
        "objective_mode": args.objective_mode,
        "num_train_windows": len(train_windows),
        "num_val_windows": len(val_windows),
        "num_full_windows": len(full_windows),
        "imu_quality_summary": imu_quality_summary,
        "best_epoch": best_epoch,
        "best_val_expected_pose_error_deg": best_val,
        "final_train": final_train,
        "final_val": final_val,
        "final_full": final_full,
        "final_val_skeleton_beta_acc": final_val_beta,
        "final_full_skeleton_beta_acc": final_full_beta,
        "method_note": "Frozen IMUProj + DistributionalIMUViT PhyAdapter, skeleton-length beta predicts time-invariant bone-length scales for beta-aware acceleration; latent objective mode reconstructs virtual IMU through frozen IMUProj.",
    }
    (out_dir / "hybrid_summary.json").write_text(json.dumps(summary, indent=2))
    report = [
        "# Hybrid IMU Encoder Physical SSL",
        "",
        f"- frozen IMUProj: `{args.imu_proj_ckpt}`",
        f"- objective_mode: `{args.objective_mode}`",
        f"- lambda_latent: `{args.lambda_latent}`",
        f"- latent_recon_acc_source: `{args.latent_recon_acc_source}`",
        f"- IMU cleaning: `{args.imu_clean_mode}`",
        f"- low-frequency pose factor: `{args.pose_downsample_factor}`",
        f"- sensor-object high-frequency residual: `{args.sensor_object_highfreq}`",
        f"- learned placement: `{args.sensor_object_candidate_scope}`, affects orientation `{args.sensor_object_place_affects_orientation}`",
        f"- skeleton-length beta: `{not args.disable_skeleton_beta}` dim `{args.skeleton_beta_dim}`, max offset scale `{args.skeleton_beta_max_scale}`",
        f"- lambda_acc: `{args.lambda_acc}` with warmup `{args.acc_zero_epochs}+{args.acc_warmup_epochs}`",
        "",
        f"Best val pose: `{best_val:.4f}` at epoch `{best_epoch}`.",
        f"Final val pose: `{final_val['expected_pose_error_deg']:.4f}`, final val ori: `{final_val['expected_sensor_ori_error_deg']:.4f}`.",
        f"Final beta-aware val acc MAE: `{final_val_beta.get('skeleton_beta_acc_mae', float('nan')):.4f}`.",
    ]
    (out_dir / "hybrid_report.md").write_text("\n".join(report))
    print("OUT_DIR", out_dir)
    print("BEST_EPOCH", best_epoch)
    print("BEST_VAL_EXPECTED_POSE", best_val)
    print("FINAL_VAL", final_val)


if __name__ == "__main__":
    main()
