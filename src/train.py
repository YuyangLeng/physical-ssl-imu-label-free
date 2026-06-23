from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from src.data.sensor_sets import public_sensor_status
from src.utils.config import output_dir, resolve_config, write_resolved_config


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def add_flag(cmd: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        cmd.append(flag)


def candidate_joint_spec(placement: dict) -> str:
    candidates = placement.get("candidate_joints") or placement.get("candidates") or {}
    if not candidates:
        return ""
    chunks = []
    for sensor_name, joint_ids in candidates.items():
        if isinstance(joint_ids, (str, int)):
            values = [joint_ids]
        else:
            values = list(joint_ids)
        if not values:
            continue
        chunks.append(f"{sensor_name}:{','.join(str(value) for value in values)}")
    return ";".join(chunks)


def build_backend_command(config: dict, out_dir: Path, allow_unsupported: bool = False) -> list[str]:
    paths = config.get("paths", {})
    train = config.get("train", {})
    model = config.get("model", {})
    physics = config.get("physics", {})
    placement = config.get("placement", {})
    loss = config.get("loss", {})
    features = config.get("features", {})
    uncertainty = config.get("uncertainty", {})

    if config.get("sensor_set", "six") != "six":
        if allow_unsupported:
            return [
                "#",
                "unsupported_backend",
                f"sensor_set={config.get('sensor_set')}",
                f"status={public_sensor_status(config.get('sensor_set'))}",
            ]
        raise NotImplementedError(
            "The current training entrypoint supports the six-sensor DIP path. "
            f"sensor_set={config.get('sensor_set')!r} is marked {public_sensor_status(config.get('sensor_set'))}."
        )

    placement_mode = config.get("placement_mode", placement.get("mode", "known"))
    candidate_spec = candidate_joint_spec(placement)
    candidate_scope = "custom" if placement_mode == "unknown" and candidate_spec else ("hands_pelvis" if placement_mode == "unknown" else "none")
    if placement.get("candidate_scope") not in {None, "", "none"}:
        candidate_scope = placement["candidate_scope"]

    cmd = [
        sys.executable,
        "scripts/train_phyadapter.py",
        "--dataset_dir",
        str(paths.get("dataset_dir")),
        "--imu_proj_ckpt",
        str(paths.get("imu_proj_ckpt")),
        "--c_s_pt",
        str(paths.get("c_s_pt")),
        "--joint_limits_csv",
        str(paths.get("joint_limits_csv")),
        "--out_dir",
        str(out_dir),
        "--window_len",
        str(train.get("window_size", 1024)),
        "--stride",
        str(train.get("stride", 512)),
        "--epochs",
        str(train.get("epochs", 12)),
        "--batch_size",
        str(train.get("batch_size", 4)),
        "--lr",
        str(train.get("lr", 1e-3)),
        "--adapter_d_model",
        str(model.get("adapter_d_model", 128)),
        "--adapter_depth",
        str(model.get("adapter_depth", 4)),
        "--adapter_nhead",
        str(model.get("adapter_heads", 4)),
        "--n_bins",
        str(model.get("n_bins", 31)),
        "--eval_samples",
        str(uncertainty.get("eval_samples", 0 if not uncertainty.get("enabled", True) else 0)),
        "--stage_d_samples",
        str(uncertainty.get("train_samples", 0 if not uncertainty.get("enabled", True) else 8)),
        "--tau_gumbel_start",
        str(uncertainty.get("tau_gumbel", 1.0)),
        "--tau_E_start",
        str(uncertainty.get("tau_energy", 0.3)),
        "--imu_proj_latent_mode",
        str(model.get("imu_proj_latent_mode", "sensor_flat")),
        "--objective_mode",
        str(physics.get("objective_mode", "raw_plus_latent")),
        "--lambda_latent",
        str(loss.get("w_latent", 0.1)),
        "--latent_recon_acc_source",
        str(loss.get("latent_recon_acc_source", "input")),
        "--lambda_ori",
        str(loss.get("w_orientation", 10.0)),
        "--lambda_combo",
        str(loss.get("w_combo", 1.0)),
        "--combo_prior_mode",
        str(loss.get("combo_prior_mode", "regularizer")),
        "--combo_regularizer_start_epoch",
        str(loss.get("combo_regularizer_start_epoch", 3)),
        "--combo_regularizer_warmup_epochs",
        str(loss.get("combo_regularizer_warmup_epochs", 6)),
        "--lambda_range",
        str(loss.get("w_joint_limit", 0.05)),
        "--lambda_hinge",
        str(loss.get("w_hinge", 0.05)),
        "--lambda_temp",
        str(loss.get("w_smooth", 0.001)),
        "--pose_downsample_factor",
        str(physics.get("pose_downsample_factor", 2)),
        "--sensor_object_candidate_scope",
        str(candidate_scope),
        "--lambda_sensor_object_prior",
        str(loss.get("w_sensor_bound", 0.01)),
        "--lambda_acc",
        str(loss.get("w_acc", 0.0)),
        "--acc_zero_epochs",
        str(loss.get("acc_zero_epochs", 0)),
        "--acc_warmup_epochs",
        str(loss.get("acc_warmup_epochs", 1)),
        "--acc_frame",
        str(physics.get("acc_frame", "sensor_minus_gravity")),
        "--acc_clip",
        str(loss.get("acc_clip", 5.0)),
        "--acc_huber_delta",
        str(loss.get("acc_huber_delta", 1.0)),
        "--gravity_vector",
        str(physics.get("gravity_vector", "0,-9.81,0")),
        "--acc_comp_limit",
        str(features.get("acc_comp_limit", 3.0)),
        "--lambda_acc_comp_prior",
        str(loss.get("w_acc_comp_prior", 0.01)),
        "--lambda_acc_comp_barrier",
        str(loss.get("w_acc_comp_barrier", 0.0)),
        "--acc_comp_barrier_start",
        str(features.get("acc_comp_barrier_start", 0.7)),
        "--skeleton_beta_dim",
        str(model.get("skeleton_beta_dim", 10)),
        "--skeleton_beta_max_scale",
        str(model.get("skeleton_beta_max_scale", 0.10)),
        "--lambda_skeleton_beta_prior",
        str(loss.get("w_skeleton_beta_prior", 0.01)),
        "--imu_clean_mode",
        str(features.get("imu_clean_mode", "basic")),
        "--progress_every",
        str(train.get("progress_every", 25)),
    ]
    combo_prior_pt = paths.get("combo_prior_pt")
    if combo_prior_pt:
        cmd += ["--combo_prior_pt", str(combo_prior_pt)]
    if candidate_scope == "custom":
        if not candidate_spec:
            raise ValueError("placement.candidate_joints is required when sensor_object_candidate_scope=custom.")
        cmd += ["--sensor_object_candidate_joints", candidate_spec]
    add_flag(cmd, "--multi_view_kinematic", bool(physics.get("use_multiview_tree", False)))
    if bool(physics.get("use_multiview_tree", False)):
        cmd += ["--multi_view_weight", str(physics.get("multi_view_weight", 0.03))]
    add_flag(cmd, "--sensor_object_highfreq", bool(physics.get("use_sensor_relative_motion", True)))
    add_flag(cmd, "--sensor_object_disentangle", bool(features.get("sensor_object_disentangle", True)))
    add_flag(cmd, "--acc_compensation", bool(features.get("acc_compensation", True)))
    if not bool(model.get("use_skeleton_beta", True)):
        cmd.append("--disable_skeleton_beta")
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Public training entrypoint for physical SSL IMU MoCap.")
    parser.add_argument("--config", default="configs/mocap_dip.yaml")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--sensor_set", default=None)
    parser.add_argument("--placement_mode", choices=["known", "unknown"], default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--dry_run", action="store_true", help="Write resolved config and backend command without training.")
    args = parser.parse_args()

    config = resolve_config(
        args.config,
        variant=args.variant,
        experiment=args.experiment,
        sensor_set=args.sensor_set,
        placement_mode=args.placement_mode,
        split=args.split,
        seed=args.seed,
        overrides=args.override,
    )
    out_dir = output_dir(config)
    write_resolved_config(config, out_dir)
    dry_run = args.dry_run or os.environ.get("PHYS_SSL_DRY_RUN") == "1"
    cmd = build_backend_command(config, out_dir, allow_unsupported=dry_run)
    (out_dir / "backend_command.json").write_text(json.dumps(cmd, indent=2), encoding="utf-8")
    (out_dir / "train_log.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    if dry_run:
        print("DRY_RUN", " ".join(cmd))
        return 0
    return subprocess.call(cmd, cwd=repo_root())


if __name__ == "__main__":
    raise SystemExit(main())
