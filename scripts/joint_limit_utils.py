import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.pose_constraint_utils import (  # noqa: E402
    HINGE_JOINTS,
    RIGHT_ARM_IDS,
    RIGHT_ARM_JOINTS,
    SENSOR_JOINT_NAMES,
    SENSORS,
    SMPL_JOINT_NAMES,
    build_imu_features,
    decoder_metrics,
    final_per_joint_rows,
    final_sensor_rows,
    geodesic_rad,
    grad_norm,
    joint_limit_loss,
    load_dip_sequence,
    load_fixed_c_s,
    load_joint_limits_csv,
    lr_for_epoch,
    save_plots,
    write_csv,
)


@dataclass
class SweepConfig:
    name: str
    center_mode: str
    hinge: bool
    hinge_axis_mode: str = "range"
    offaxis_deg: float = 3.0
    tight_wrist_ankle_scale: float = 0.5
    lambda_limit: float = 0.05
    range_scale: float = 1.0


def choose_hinge_axis(joint_id, lower, upper, mode):
    if mode == "x_all":
        return 0
    if mode == "y_all":
        return 1
    if mode == "z_all":
        return 2
    if mode == "maxabs":
        return int(torch.argmax(torch.maximum(lower[joint_id].abs(), upper[joint_id].abs())).item())
    return int(torch.argmax(upper[joint_id] - lower[joint_id]).item())


def make_variant_limits(base_lower, base_upper, cfg):
    lower = base_lower.clone()
    upper = base_upper.clone()
    rows = []
    if cfg.hinge:
        off = math.radians(cfg.offaxis_deg)
        for joint_name in HINGE_JOINTS:
            jid = SMPL_JOINT_NAMES.index(joint_name)
            main_axis = choose_hinge_axis(jid, lower, upper, cfg.hinge_axis_mode)
            for axis in range(3):
                if axis != main_axis:
                    lower[jid, axis] = -off
                    upper[jid, axis] = off
            rows.append(
                {
                    "joint": joint_name,
                    "joint_id": jid,
                    "kept_axis": ["x", "y", "z"][main_axis],
                    "axis_mode": cfg.hinge_axis_mode,
                    "offaxis_deg": cfg.offaxis_deg,
                }
            )
    for joint_name in ["left_wrist", "right_wrist", "left_ankle", "right_ankle"]:
        jid = SMPL_JOINT_NAMES.index(joint_name)
        mid = 0.5 * (lower[jid] + upper[jid])
        half = 0.5 * (upper[jid] - lower[jid]) * cfg.tight_wrist_ankle_scale
        lower[jid] = mid - half
        upper[jid] = mid + half
    return lower, upper, rows


def center_and_scale(lower, upper, mode, range_scale):
    if mode == "scaled_minmax":
        scaled_lower = lower * range_scale
        scaled_upper = upper * range_scale
        center = 0.5 * (scaled_lower + scaled_upper)
        scale = 0.5 * (scaled_upper - scaled_lower)
    elif mode == "mid_range":
        center = 0.5 * (lower + upper)
        scale = 0.5 * (upper - lower)
    elif mode == "zero_minabs":
        center = torch.zeros_like(lower)
        scale = torch.minimum(lower.abs(), upper.abs()).clamp_min(math.radians(1.0))
    else:
        center = torch.zeros_like(lower)
        scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(math.radians(1.0))
    if mode != "scaled_minmax":
        scale[1:] = scale[1:] * range_scale
    center[0] = 0.0
    scale[0] = math.pi
    return center, scale


class BoundedIMUViT(nn.Module):
    def __init__(self, seq_len, input_dim, center, scale, d_model=128, depth=4, nhead=4, dropout=0.0):
        super().__init__()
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
        self.head = nn.Linear(d_model, 24 * 3)
        self.register_buffer("center", center.reshape(1, 1, 24, 3))
        self.register_buffer("scale", scale.reshape(1, 1, 24, 3))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(0)
        h = self.input_proj(x) + self.pos_embed
        h = self.encoder(h)
        raw = self.head(self.norm(h)).reshape(x.shape[0], x.shape[1], 24, 3)
        return (self.center + self.scale * torch.tanh(raw)).squeeze(0)


def make_row(cfg, epoch, lr, loss, loss_ori_imu, loss_ori_bone, limit_loss, limit_violation, metrics, pose_grad, first_grad, last_grad):
    row = {
        "experiment": cfg.name,
        "epoch": epoch,
        "lr": lr,
        "loss_total": float(loss.detach()),
        "loss_ori_imu_deg": float(torch.rad2deg(loss_ori_imu.detach())),
        "loss_ori_bone_deg": float(torch.rad2deg(loss_ori_bone.detach())),
        "loss_ori_abs_diff_rad": float((loss_ori_imu - loss_ori_bone).abs().detach()),
        "joint_limit_loss": float(limit_loss.detach()),
        "joint_limit_max_violation_rad": float(limit_violation.detach()),
        "total_pose_error_deg": float(metrics["total_pose_error_deg"]),
        "root_global_error_deg": float(metrics["root_global_error_deg"]),
        "body_joint_error_deg": float(metrics["body_joint_error_deg"]),
        "sensor_ori_error_mean_deg": float(metrics["sensor_ori_err_deg"].mean()),
        "sensor_bone_global_error_mean_deg": float(metrics["sensor_bone_global_err_deg"].mean()),
        "pred_pose_grad_norm": pose_grad,
        "first_layer_grad_norm": first_grad,
        "last_layer_grad_norm": last_grad,
    }
    for name, jid in zip(RIGHT_ARM_JOINTS, RIGHT_ARM_IDS):
        row[f"{name}_local_error_deg"] = float(metrics["local_err_deg"][:, jid].mean())
    for sensor_id, sensor in enumerate(SENSORS):
        row[f"{sensor}_imu_ori_error_deg"] = float(metrics["sensor_ori_err_deg"][:, sensor_id].mean())
        row[f"{sensor}_bone_global_error_deg"] = float(metrics["sensor_bone_global_err_deg"][:, sensor_id].mean())
    return row


def run_one(cfg, args, tensors, base_lower, base_upper):
    variant_lower, variant_upper, axis_rows = make_variant_limits(base_lower, base_upper, cfg)
    center, scale = center_and_scale(variant_lower, variant_upper, cfg.center_mode, cfg.range_scale)
    torch.manual_seed(args.seed)
    model = BoundedIMUViT(
        seq_len=tensors["features"].shape[0],
        input_dim=tensors["features"].shape[1],
        center=center,
        scale=scale,
        d_model=args.d_model,
        depth=args.depth,
        nhead=args.nhead,
        dropout=args.dropout,
    ).to(tensors["features"].device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    input_batch = tensors["features"].unsqueeze(0)
    first_params = list(model.input_proj.parameters())
    last_params = list(model.head.parameters())
    exp_dir = Path(args.out_dir) / cfg.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    write_csv(exp_dir / "hinge_axis_config.csv", axis_rows)
    epoch_rows = []
    best_pose = None
    best_state = None
    best_loss = None

    for epoch in range(args.epochs):
        lr = lr_for_epoch(epoch, args.epochs, args.lr, args.warmup_epochs)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        pred_pose = model(input_batch)
        pred_pose.retain_grad()
        metrics = decoder_metrics(pred_pose, tensors["gt_pose"], tensors["target_ori"], tensors["c_s"])
        loss_ori_imu = geodesic_rad(metrics["pred_imu"], tensors["target_ori"]).mean()
        loss_ori_bone = geodesic_rad(metrics["pred_bone"], metrics["bone_target"]).mean()
        limit_loss, limit_violation = joint_limit_loss(pred_pose, base_lower, base_upper)
        loss = loss_ori_bone + cfg.lambda_limit * limit_loss
        loss.backward()
        pose_grad = 0.0 if pred_pose.grad is None else float(pred_pose.grad.detach().norm())
        first_grad = grad_norm(first_params)
        last_grad = grad_norm(last_params)
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        with torch.no_grad():
            pred_eval = model(input_batch)
            metrics_eval = decoder_metrics(pred_eval, tensors["gt_pose"], tensors["target_ori"], tensors["c_s"])
            limit_eval, violation_eval = joint_limit_loss(pred_eval, base_lower, base_upper)
            row = make_row(cfg, epoch + 1, lr, loss, loss_ori_imu, loss_ori_bone, limit_eval, violation_eval, metrics_eval, pose_grad, first_grad, last_grad)
            epoch_rows.append(row)
            if best_loss is None or float(loss.detach()) < best_loss:
                best_loss = float(loss.detach())
                best_pose = pred_eval.detach().clone()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if args.print_every and (epoch + 1) % args.print_every == 0:
            print(
                f"{cfg.name} epoch={epoch+1:04d} pose={row['total_pose_error_deg']:.2f} "
                f"body={row['body_joint_error_deg']:.2f} ori={row['sensor_ori_error_mean_deg']:.3f} "
                f"rsho={row['right_shoulder_local_error_deg']:.2f} relb={row['right_elbow_local_error_deg']:.2f} "
                f"viol={row['joint_limit_max_violation_rad']:.3f}"
            )

    with torch.no_grad():
        final_pose = model(input_batch).detach()
        final_metrics = decoder_metrics(final_pose, tensors["gt_pose"], tensors["target_ori"], tensors["c_s"])
    write_csv(exp_dir / "network_orientation_only_epoch_log.csv", epoch_rows)
    write_csv(exp_dir / "network_orientation_only_final_per_joint_error.csv", final_per_joint_rows(cfg.name, final_metrics))
    write_csv(exp_dir / "network_orientation_only_final_sensor_errors.csv", final_sensor_rows(cfg.name, final_metrics))
    torch.save(final_pose.cpu(), exp_dir / "pred_pose_final.pt")
    torch.save(best_pose.cpu(), exp_dir / "pred_pose_best.pt")
    torch.save(best_state, exp_dir / "simple_vit_best_state.pt")
    save_plots(exp_dir, tensors["gt_pose"], final_metrics, epoch_rows)
    (exp_dir / "summary.json").write_text(json.dumps({"config": cfg.__dict__, "final": epoch_rows[-1]}, indent=2))
    return epoch_rows[-1]


def main():
    parser = argparse.ArgumentParser(description="Joint-limit constraint sweep for orientation-only adapter training.")
    parser.add_argument("--dip_pkl", default="/workspace/datasets/dip_totalcapture_smpl/TotalCapture_Real_60FPS/s1_walking2.pkl")
    parser.add_argument("--c_s_pt", default="configs/constants/dip_sparse6_c_s.json")
    parser.add_argument("--joint_limits_csv", default="configs/constants/joint_angle_limits.csv")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--warmup_epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--range_scale", type=float, default=1.0)
    parser.add_argument("--config_set", choices=["default", "strict_scaled_minmax"], default="default")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--out_dir", default="outputs/joint_limit_sweep")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_pose, target_ori, target_acc, _ = load_dip_sequence(args.dip_pkl, args.start, args.frames, device)
    c_s = load_fixed_c_s(args.c_s_pt, device)
    lower, upper = load_joint_limits_csv(args.joint_limits_csv, device)
    features, normalizer = build_imu_features(target_acc, target_ori)
    torch.save(normalizer, out_dir / "imu_feature_normalizer.pt")
    tensors = {"gt_pose": gt_pose, "target_ori": target_ori, "c_s": c_s, "features": features}
    if args.config_set == "strict_scaled_minmax":
        configs = [
            SweepConfig("scaled_minmax_no_hinge", "scaled_minmax", False, range_scale=args.range_scale),
            SweepConfig("scaled_minmax_hinge_range_off3", "scaled_minmax", True, "range", 3.0, 0.5, range_scale=args.range_scale),
            SweepConfig("scaled_minmax_hinge_range_off1", "scaled_minmax", True, "range", 1.0, 0.35, range_scale=args.range_scale),
            SweepConfig("scaled_minmax_hinge_maxabs_off1", "scaled_minmax", True, "maxabs", 1.0, 0.35, range_scale=args.range_scale),
            SweepConfig("scaled_minmax_hinge_xall_off1", "scaled_minmax", True, "x_all", 1.0, 0.35, range_scale=args.range_scale),
        ]
    else:
        configs = [
            SweepConfig("mid_range_no_hinge", "mid_range", False, range_scale=args.range_scale),
            SweepConfig("zero_maxabs_no_hinge", "zero_maxabs", False, range_scale=args.range_scale),
            SweepConfig("zero_maxabs_hinge_range_off3", "zero_maxabs", True, "range", 3.0, 0.5, range_scale=args.range_scale),
            SweepConfig("zero_maxabs_hinge_range_off1", "zero_maxabs", True, "range", 1.0, 0.35, range_scale=args.range_scale),
            SweepConfig("zero_maxabs_hinge_maxabs_off1", "zero_maxabs", True, "maxabs", 1.0, 0.35, range_scale=args.range_scale),
            SweepConfig("zero_maxabs_hinge_xall_off1", "zero_maxabs", True, "x_all", 1.0, 0.35, range_scale=args.range_scale),
            SweepConfig("zero_minabs_hinge_range_off1", "zero_minabs", True, "range", 1.0, 0.35, range_scale=args.range_scale),
        ]
    final_rows = []
    for cfg in configs:
        final_rows.append(run_one(cfg, args, tensors, lower, upper))
    write_csv(out_dir / "no_acc_constraint_sweep_summary.csv", final_rows)
    with (out_dir / "no_acc_constraint_sweep_report.md").open("w") as f:
        f.write("# Joint-Limit Constraint Sweep\n\n")
        f.write("No acceleration loss, no pose supervision, no SMPL/VPoser/AMASS prior.\n\n")
        f.write(f"Non-root joint output range scale: `{args.range_scale}`.\n\n")
        f.write("| experiment | pose | body | sensor ori | bone global | r shoulder | r elbow | r wrist | violation rad | ori diff |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in final_rows:
            f.write(
                f"| {r['experiment']} | {r['total_pose_error_deg']:.4f} | {r['body_joint_error_deg']:.4f} | "
                f"{r['sensor_ori_error_mean_deg']:.4f} | {r['sensor_bone_global_error_mean_deg']:.4f} | "
                f"{r['right_shoulder_local_error_deg']:.4f} | {r['right_elbow_local_error_deg']:.4f} | "
                f"{r['right_wrist_local_error_deg']:.4f} | {r['joint_limit_max_violation_rad']:.4f} | "
                f"{r['loss_ori_abs_diff_rad']:.8f} |\n"
            )
    print("OUT_DIR", out_dir)
    for r in final_rows:
        print(
            r["experiment"],
            "pose", r["total_pose_error_deg"],
            "body", r["body_joint_error_deg"],
            "ori", r["sensor_ori_error_mean_deg"],
            "rsho", r["right_shoulder_local_error_deg"],
            "relb", r["right_elbow_local_error_deg"],
            "rwrist", r["right_wrist_local_error_deg"],
            "viol", r["joint_limit_max_violation_rad"],
        )


if __name__ == "__main__":
    main()
