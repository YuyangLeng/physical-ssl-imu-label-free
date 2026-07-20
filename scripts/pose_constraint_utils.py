import argparse
import csv
import json
import math
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).resolve().parents[1]))

from physics.rotations import axis_angle_to_matrix  # noqa: E402
from physics.skeleton import SMPL_JOINT_NAMES  # noqa: E402
from physics.smpl_fk import smpl_axis_angle_fk  # noqa: E402


SENSORS = ["L_LowArm", "R_LowArm", "L_LowLeg", "R_LowLeg", "Head", "Pelvis"]
SENSOR_JOINT_IDS = [18, 19, 4, 5, 15, 0]
SENSOR_JOINT_NAMES = ["left_elbow", "right_elbow", "left_knee", "right_knee", "head", "pelvis"]
RIGHT_ARM_JOINTS = ["right_shoulder", "right_elbow", "right_wrist"]
RIGHT_ARM_IDS = [SMPL_JOINT_NAMES.index(name) for name in RIGHT_ARM_JOINTS]
HINGE_JOINTS = ["left_elbow", "right_elbow", "left_knee", "right_knee"]
TIGHT_JOINTS = ["left_wrist", "right_wrist", "left_ankle", "right_ankle"]


def geodesic_rad(pred, target):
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
    return torch.atan2(sin, cos)


def geodesic_deg(pred, target):
    return torch.rad2deg(geodesic_rad(pred, target))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_dip_sequence(path, start, frames, device):
    with Path(path).open("rb") as f:
        data = pickle.load(f, encoding="latin1")
    gt_pose = torch.as_tensor(data["gt"], dtype=torch.float32, device=device).reshape(-1, 24, 3)
    target_ori = torch.as_tensor(data["ori"], dtype=torch.float32, device=device)
    acc = torch.as_tensor(data["acc"], dtype=torch.float32, device=device)
    end = min(start + frames, gt_pose.shape[0], target_ori.shape[0], acc.shape[0])
    return gt_pose[start:end], target_ori[start:end], acc[start:end], sorted(data.keys())


def load_fixed_c_s(path, device):
    path = Path(path)
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if "c_s" in obj:
            return torch.as_tensor(obj["c_s"], device=device, dtype=torch.float32)
        raise KeyError(f"Could not find key 'c_s' in {path}")
    obj = torch.load(path, map_location=device)
    if isinstance(obj, dict) and "c_s" in obj:
        return obj["c_s"].to(device=device, dtype=torch.float32)
    raise KeyError(f"Could not find key 'c_s' in {path}")


def load_joint_limits_csv(path, device):
    lower = torch.zeros(24, 3, dtype=torch.float32)
    upper = torch.zeros(24, 3, dtype=torch.float32)
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        jid = int(row["joint_id"])
        for axis, axis_name in enumerate(["x", "y", "z"]):
            lower[jid, axis] = float(row[f"min_{axis_name}_rad"])
            upper[jid, axis] = float(row[f"max_{axis_name}_rad"])
    lower[0] = -math.pi
    upper[0] = math.pi
    return lower.to(device), upper.to(device)


def make_hinge_limits(lower, upper, tight_off_axis_deg=3.0, tight_wrist_ankle_scale=0.5):
    hinge_lower = lower.clone()
    hinge_upper = upper.clone()
    off = math.radians(tight_off_axis_deg)
    axis_rows = []
    for joint_name in HINGE_JOINTS:
        jid = SMPL_JOINT_NAMES.index(joint_name)
        ranges = upper[jid] - lower[jid]
        main_axis = int(torch.argmax(ranges).item())
        for axis in range(3):
            if axis == main_axis:
                continue
            hinge_lower[jid, axis] = -off
            hinge_upper[jid, axis] = off
        axis_rows.append(
            {
                "joint": joint_name,
                "joint_id": jid,
                "kept_axis": ["x", "y", "z"][main_axis],
                "kept_axis_range_deg": float(torch.rad2deg(ranges[main_axis])),
                "off_axis_bound_deg": tight_off_axis_deg,
            }
        )
    for joint_name in TIGHT_JOINTS:
        jid = SMPL_JOINT_NAMES.index(joint_name)
        mid = 0.5 * (hinge_lower[jid] + hinge_upper[jid])
        half = 0.5 * (hinge_upper[jid] - hinge_lower[jid]) * tight_wrist_ankle_scale
        hinge_lower[jid] = mid - half
        hinge_upper[jid] = mid + half
    return hinge_lower, hinge_upper, axis_rows


def build_imu_features(acc, ori):
    feat = torch.cat([acc.reshape(acc.shape[0], -1) / 30.0, ori.reshape(ori.shape[0], -1)], dim=-1)
    mean = feat.mean(dim=0, keepdim=True)
    std = feat.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5)
    return (feat - mean) / std, {"mean": mean.detach().cpu(), "std": std.detach().cpu()}


class SimpleIMUViT(nn.Module):
    def __init__(
        self,
        seq_len,
        input_dim,
        lower,
        upper,
        output_mode,
        d_model=128,
        depth=4,
        nhead=4,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.output_mode = output_mode
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=int(d_model * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 24 * 3)
        self.register_buffer("lower", lower.reshape(1, 1, 24, 3))
        self.register_buffer("upper", upper.reshape(1, 1, 24, 3))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(0)
        h = self.input_proj(x) + self.pos_embed
        h = self.encoder(h)
        raw = self.head(self.norm(h)).reshape(x.shape[0], x.shape[1], 24, 3)
        if self.output_mode == "soft":
            return raw.squeeze(0)
        mid = 0.5 * (self.lower + self.upper)
        half = 0.5 * (self.upper - self.lower)
        return (mid + half * torch.tanh(raw)).squeeze(0)


def joint_limit_loss(pose_axis_angle, lower, upper):
    below = torch.relu(lower.reshape(1, 24, 3) - pose_axis_angle)
    above = torch.relu(pose_axis_angle - upper.reshape(1, 24, 3))
    violation = below + above
    violation = violation.clone()
    violation[:, 0] = 0.0
    return (violation * violation).mean(), violation.abs().amax()


def second_difference_mid(pos, fps):
    return (pos[2:] + pos[:-2] - 2.0 * pos[1:-1]) / ((1.0 / float(fps)) ** 2)


def robust_clipped_huber(diff, clip=20.0, delta=1.0):
    diff = diff.clamp(-clip, clip)
    abs_diff = diff.abs()
    return torch.where(abs_diff <= delta, 0.5 * abs_diff * abs_diff / delta, abs_diff - 0.5 * delta).mean()


def acc_metrics(pred_acc, target_acc):
    diff = pred_acc - target_acc
    return {
        "acc_mae": float(diff.abs().mean()),
        "acc_rmse": float(torch.sqrt((diff * diff).mean())),
        "acc_max_abs": float(diff.abs().max()),
    }


def decoder_metrics(pred_pose, gt_pose, target_ori, c_s):
    pred_local = axis_angle_to_matrix(pred_pose)
    gt_local = axis_angle_to_matrix(gt_pose)
    local_err = geodesic_deg(pred_local, gt_local)
    pred_joint_pos, pred_global = smpl_axis_angle_fk(pred_pose)
    gt_joint_pos, gt_global = smpl_axis_angle_fk(gt_pose)
    pred_bone = pred_global[:, SENSOR_JOINT_IDS]
    gt_bone = gt_global[:, SENSOR_JOINT_IDS]
    pred_imu = pred_bone @ c_s.reshape(1, -1, 3, 3)
    sensor_ori_err = geodesic_deg(pred_imu, target_ori)
    sensor_bone_global_err = geodesic_deg(pred_bone, gt_bone)
    bone_target = target_ori @ c_s.transpose(-1, -2).reshape(1, -1, 3, 3)
    return {
        "local_err_deg": local_err,
        "pred_joint_pos": pred_joint_pos,
        "gt_joint_pos": gt_joint_pos,
        "pred_global": pred_global,
        "gt_global": gt_global,
        "pred_bone": pred_bone,
        "gt_bone": gt_bone,
        "pred_imu": pred_imu,
        "bone_target": bone_target,
        "sensor_ori_err_deg": sensor_ori_err,
        "sensor_bone_global_err_deg": sensor_bone_global_err,
        "total_pose_error_deg": local_err.mean(),
        "root_global_error_deg": local_err[:, 0].mean(),
        "body_joint_error_deg": local_err[:, 1:].mean(),
    }


def grad_norm(params):
    vals = []
    for param in params:
        if param.grad is not None:
            vals.append(param.grad.detach().norm())
    if not vals:
        return 0.0
    return float(torch.linalg.norm(torch.stack(vals)))


def lr_for_epoch(epoch, epochs, base_lr, warmup_epochs):
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(warmup_epochs)
    progress = float(epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * max(0.0, progress)))


@dataclass
class ExperimentConfig:
    name: str
    output_mode: str
    loss_space: str
    use_hinge_limits: bool = False
    lambda_acc: float = 0.0
    lambda_limit: float = 0.05


def make_epoch_row(exp, epoch, lr, loss, loss_ori_imu, loss_ori_bone, limit_loss, limit_violation, metrics, pose_grad, first_grad, last_grad, acc_row):
    row = {
        "experiment": exp.name,
        "epoch": epoch,
        "lr": lr,
        "loss_total": float(loss.detach()),
        "loss_ori_imu_rad": float(loss_ori_imu.detach()),
        "loss_ori_bone_rad": float(loss_ori_bone.detach()),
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
        "lambda_acc": exp.lambda_acc,
        "acc_loss": acc_row.get("acc_loss", 0.0),
        "acc_mae": acc_row.get("acc_mae", ""),
        "acc_rmse": acc_row.get("acc_rmse", ""),
        "acc_max_abs": acc_row.get("acc_max_abs", ""),
    }
    for name, jid in zip(RIGHT_ARM_JOINTS, RIGHT_ARM_IDS):
        row[f"{name}_local_error_deg"] = float(metrics["local_err_deg"][:, jid].mean())
    for sensor_id, sensor in enumerate(SENSORS):
        row[f"{sensor}_imu_ori_error_deg"] = float(metrics["sensor_ori_err_deg"][:, sensor_id].mean())
        row[f"{sensor}_bone_global_error_deg"] = float(metrics["sensor_bone_global_err_deg"][:, sensor_id].mean())
    return row


def final_per_joint_rows(exp_name, metrics):
    err = metrics["local_err_deg"]
    return [
        {
            "experiment": exp_name,
            "joint_id": jid,
            "joint_name": name,
            "mean_local_error_deg": float(err[:, jid].mean()),
            "std_local_error_deg": float(err[:, jid].std(unbiased=False)),
            "max_local_error_deg": float(err[:, jid].max()),
        }
        for jid, name in enumerate(SMPL_JOINT_NAMES)
    ]


def final_sensor_rows(exp_name, metrics):
    ori = metrics["sensor_ori_err_deg"]
    bone = metrics["sensor_bone_global_err_deg"]
    return [
        {
            "experiment": exp_name,
            "sensor": sensor,
            "bone_name": SENSOR_JOINT_NAMES[sid],
            "bone_id": SENSOR_JOINT_IDS[sid],
            "imu_ori_mean_error_deg": float(ori[:, sid].mean()),
            "imu_ori_max_error_deg": float(ori[:, sid].max()),
            "bone_global_mean_error_deg": float(bone[:, sid].mean()),
            "bone_global_max_error_deg": float(bone[:, sid].max()),
        }
        for sid, sensor in enumerate(SENSORS)
    ]


def save_plots(out_dir, gt_pose, final_metrics, epoch_rows):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return [f"matplotlib_unavailable: {exc}"]
    paths = []
    x = torch.arange(gt_pose.shape[0]).cpu().numpy()
    joint_err = final_metrics["local_err_deg"].mean(dim=0).detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(SMPL_JOINT_NAMES)), joint_err)
    ax.set_xticks(range(len(SMPL_JOINT_NAMES)))
    ax.set_xticklabels(SMPL_JOINT_NAMES, rotation=60, ha="right")
    ax.set_ylabel("mean local rotation error (deg)")
    ax.set_title("Final per-joint local pose error")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "per_joint_error_epoch_final.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))

    fig, ax = plt.subplots(figsize=(14, 4))
    for name, jid in zip(RIGHT_ARM_JOINTS, RIGHT_ARM_IDS):
        ax.plot(x, final_metrics["local_err_deg"][:, jid].detach().cpu().numpy(), label=name)
    ax.set_xlabel("frame")
    ax.set_ylabel("local rotation error (deg)")
    ax.set_title("Right-arm local error over time")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "right_arm_local_error_over_time.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))

    fig, ax = plt.subplots(figsize=(14, 4))
    for sid, sensor in enumerate(SENSORS):
        ax.plot(x, final_metrics["sensor_ori_err_deg"][:, sid].detach().cpu().numpy(), label=sensor)
    ax.set_xlabel("frame")
    ax.set_ylabel("IMU orientation error (deg)")
    ax.set_title("Sensor IMU orientation reconstruction error over time")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3)
    fig.tight_layout()
    path = out_dir / "sensor_ori_error_over_time.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))

    fig, ax = plt.subplots(figsize=(14, 4))
    for sid, sensor in enumerate(SENSORS):
        ax.plot(x, final_metrics["sensor_bone_global_err_deg"][:, sid].detach().cpu().numpy(), label=f"{sensor}->{SENSOR_JOINT_NAMES[sid]}")
    ax.set_xlabel("frame")
    ax.set_ylabel("bone global orientation error (deg)")
    ax.set_title("Sensor-attached bone global orientation error over time")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    path = out_dir / "sensor_bone_global_error_over_time.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))

    fig, ax = plt.subplots(figsize=(12, 4))
    epochs = [r["epoch"] for r in epoch_rows]
    ax.plot(epochs, [r["total_pose_error_deg"] for r in epoch_rows], label="pose error")
    ax.plot(epochs, [r["sensor_ori_error_mean_deg"] for r in epoch_rows], label="sensor ori error")
    if "acc_mae" in epoch_rows[-1] and epoch_rows[-1]["acc_mae"] != "":
        ax.plot(epochs, [float(r["acc_mae"]) if r["acc_mae"] != "" else float("nan") for r in epoch_rows], label="acc MAE")
    ax.set_xlabel("epoch")
    ax.set_ylabel("deg or m/s^2")
    ax.set_title("Overfit curves")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "overfit_error_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))
    return paths


def run_experiment(exp, args, tensors, base_lower, base_upper, hinge_lower, hinge_upper):
    device = tensors["features"].device
    torch.manual_seed(args.seed)
    lower, upper = (hinge_lower, hinge_upper) if exp.use_hinge_limits else (base_lower, base_upper)
    model = SimpleIMUViT(
        seq_len=tensors["features"].shape[0],
        input_dim=tensors["features"].shape[1],
        lower=lower,
        upper=upper,
        output_mode=exp.output_mode,
        d_model=args.d_model,
        depth=args.depth,
        nhead=args.nhead,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    input_batch = tensors["features"].unsqueeze(0)
    first_params = list(model.input_proj.parameters())
    last_params = list(model.head.parameters())
    exp_dir = Path(args.out_dir) / exp.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    epoch_rows = []
    best_pose = None
    best_state = None
    best_loss = None

    for epoch in range(args.epochs):
        lr = lr_for_epoch(epoch, args.epochs, args.lr, args.warmup_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        pred_pose = model(input_batch)
        pred_pose.retain_grad()
        metrics = decoder_metrics(pred_pose, tensors["gt_pose"], tensors["target_ori"], tensors["c_s"])
        loss_ori_imu = geodesic_rad(metrics["pred_imu"], tensors["target_ori"]).mean()
        loss_ori_bone = geodesic_rad(metrics["pred_bone"], metrics["bone_target"]).mean()
        loss_ori = loss_ori_bone if exp.loss_space == "bone" else loss_ori_imu
        limit_loss, limit_violation = joint_limit_loss(pred_pose, lower, upper)
        acc_row = {}
        acc_loss = pred_pose.new_tensor(0.0)
        if exp.lambda_acc > 0:
            pred_acc = second_difference_mid(metrics["pred_joint_pos"][:, SENSOR_JOINT_IDS], fps=args.fps)
            target_acc = tensors["target_acc"][1:-1]
            acc_diff = pred_acc - target_acc
            acc_loss = robust_clipped_huber(acc_diff, clip=args.acc_clip, delta=args.acc_huber_delta)
            acc_row = acc_metrics(pred_acc.detach(), target_acc.detach())
            acc_row["acc_loss"] = float(acc_loss.detach())
        loss = loss_ori + exp.lambda_limit * limit_loss + exp.lambda_acc * acc_loss
        loss.backward()
        pose_grad = 0.0 if pred_pose.grad is None else float(pred_pose.grad.detach().norm())
        first_grad = grad_norm(first_params)
        last_grad = grad_norm(last_params)
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        with torch.no_grad():
            pred_eval = model(input_batch)
            metrics_eval = decoder_metrics(pred_eval, tensors["gt_pose"], tensors["target_ori"], tensors["c_s"])
            limit_eval, limit_violation_eval = joint_limit_loss(pred_eval, lower, upper)
            eval_acc_row = {}
            if exp.lambda_acc > 0:
                pred_acc_eval = second_difference_mid(metrics_eval["pred_joint_pos"][:, SENSOR_JOINT_IDS], fps=args.fps)
                eval_acc_row = acc_metrics(pred_acc_eval, tensors["target_acc"][1:-1])
                eval_acc_row["acc_loss"] = float(robust_clipped_huber(pred_acc_eval - tensors["target_acc"][1:-1], clip=args.acc_clip, delta=args.acc_huber_delta))
            row = make_epoch_row(
                exp,
                epoch + 1,
                lr,
                loss,
                loss_ori_imu,
                loss_ori_bone,
                limit_eval,
                limit_violation_eval,
                metrics_eval,
                pose_grad,
                first_grad,
                last_grad,
                eval_acc_row,
            )
            epoch_rows.append(row)
            if best_loss is None or float(loss.detach()) < best_loss:
                best_loss = float(loss.detach())
                best_pose = pred_eval.detach().clone()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if args.print_every and (epoch + 1) % args.print_every == 0:
            print(
                f"{exp.name} epoch={epoch + 1:04d} loss={float(loss.detach()):.6f} "
                f"pose={row['total_pose_error_deg']:.2f} body={row['body_joint_error_deg']:.2f} "
                f"ori={row['sensor_ori_error_mean_deg']:.3f} "
                f"rsho={row['right_shoulder_local_error_deg']:.2f} "
                f"relb={row['right_elbow_local_error_deg']:.2f} "
                f"acc={row['acc_mae']}"
            )

    with torch.no_grad():
        final_pose = model(input_batch).detach()
        final_metrics = decoder_metrics(final_pose, tensors["gt_pose"], tensors["target_ori"], tensors["c_s"])
        best_metrics = decoder_metrics(best_pose, tensors["gt_pose"], tensors["target_ori"], tensors["c_s"])

    write_csv(exp_dir / "network_orientation_only_epoch_log.csv", epoch_rows)
    write_csv(exp_dir / "network_orientation_only_final_per_joint_error.csv", final_per_joint_rows(exp.name, final_metrics))
    write_csv(exp_dir / "network_orientation_only_final_sensor_errors.csv", final_sensor_rows(exp.name, final_metrics))
    torch.save(final_pose.cpu(), exp_dir / "pred_pose_final.pt")
    torch.save(best_pose.cpu(), exp_dir / "pred_pose_best.pt")
    torch.save(tensors["gt_pose"].detach().cpu(), exp_dir / "gt_pose_eval_only.pt")
    torch.save(best_state, exp_dir / "simple_vit_best_state.pt")
    torch.save(model.state_dict(), exp_dir / "simple_vit_final_state.pt")
    plots = save_plots(exp_dir, tensors["gt_pose"], final_metrics, epoch_rows)

    final_row = epoch_rows[-1]
    best_summary = {
        "experiment": exp.name,
        "best_total_pose_error_deg": float(best_metrics["total_pose_error_deg"]),
        "best_body_joint_error_deg": float(best_metrics["body_joint_error_deg"]),
        "best_root_global_error_deg": float(best_metrics["root_global_error_deg"]),
        "best_sensor_ori_error_mean_deg": float(best_metrics["sensor_ori_err_deg"].mean()),
        "best_sensor_bone_global_error_mean_deg": float(best_metrics["sensor_bone_global_err_deg"].mean()),
    }
    report = {
        "experiment": exp.__dict__,
        "final": final_row,
        "best": best_summary,
        "plots": plots,
    }
    (exp_dir / "summary.json").write_text(json.dumps(report, indent=2))
    with (exp_dir / "network_orientation_only_report.md").open("w") as f:
        f.write(f"# {exp.name}\n\n")
        f.write(f"- output_mode: `{exp.output_mode}`\n")
        f.write(f"- loss_space: `{exp.loss_space}`\n")
        f.write(f"- hinge limits: `{exp.use_hinge_limits}`\n")
        f.write(f"- lambda_acc: `{exp.lambda_acc}`\n")
        f.write("- supervised pose loss: disabled\n- SMPL/VPoser/AMASS prior: disabled\n\n")
        f.write("## Final\n\n")
        f.write("| metric | value |\n|---|---:|\n")
        for key in [
            "total_pose_error_deg",
            "body_joint_error_deg",
            "root_global_error_deg",
            "sensor_ori_error_mean_deg",
            "sensor_bone_global_error_mean_deg",
            "right_shoulder_local_error_deg",
            "right_elbow_local_error_deg",
            "right_wrist_local_error_deg",
            "joint_limit_max_violation_rad",
            "loss_ori_abs_diff_rad",
            "acc_mae",
            "acc_rmse",
        ]:
            val = final_row.get(key, "")
            if val != "":
                f.write(f"| {key} | {float(val):.6f} |\n")
    return final_row, best_summary


def main():
    parser = argparse.ArgumentParser(description="Paper-constraint orientation-only ambiguity experiments.")
    parser.add_argument("--dip_pkl", default="/workspace/datasets/dip_totalcapture_smpl/TotalCapture_Real_60FPS/s1_walking2.pkl")
    parser.add_argument("--c_s_pt", default="configs/constants/dip_sparse6_c_s.json")
    parser.add_argument("--joint_limits_csv", default="configs/constants/joint_angle_limits.csv")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--warmup_epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--acc_clip", type=float, default=20.0)
    parser.add_argument("--acc_huber_delta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--print_every", type=int, default=100)
    parser.add_argument("--out_dir", default="outputs/pose_constraint_check")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    gt_pose, target_ori, target_acc, dataset_keys = load_dip_sequence(args.dip_pkl, args.start, args.frames, device)
    c_s = load_fixed_c_s(args.c_s_pt, device)
    lower, upper = load_joint_limits_csv(args.joint_limits_csv, device)
    hinge_lower, hinge_upper, hinge_axis_rows = make_hinge_limits(lower, upper)
    features, normalizer = build_imu_features(target_acc, target_ori)
    torch.save(normalizer, out_dir / "imu_feature_normalizer.pt")
    write_csv(out_dir / "hinge_axis_config.csv", hinge_axis_rows)
    tensors = {
        "gt_pose": gt_pose,
        "target_ori": target_ori,
        "target_acc": target_acc,
        "c_s": c_s,
        "features": features,
    }

    experiments = [
        ExperimentConfig("exp1_equiv_bone_loss_soft_limits", output_mode="soft", loss_space="bone", use_hinge_limits=False, lambda_acc=0.0),
        ExperimentConfig("exp2_hard_bounds_equiv_bone_loss", output_mode="hard", loss_space="bone", use_hinge_limits=False, lambda_acc=0.0),
        ExperimentConfig("exp3_hinge_dof_hard_bounds", output_mode="hard", loss_space="bone", use_hinge_limits=True, lambda_acc=0.0),
    ]
    for lam in [0.001, 0.005, 0.01]:
        experiments.append(
            ExperimentConfig(f"exp4_hinge_weak_acc_lam_{lam:g}", output_mode="hard", loss_space="bone", use_hinge_limits=True, lambda_acc=lam)
        )

    final_rows = []
    best_rows = []
    for exp in experiments:
        final_row, best_summary = run_experiment(exp, args, tensors, lower, upper, hinge_lower, hinge_upper)
        final_rows.append(final_row)
        best_rows.append(best_summary)

    write_csv(out_dir / "paper_constraints_experiment_summary.csv", final_rows)
    write_csv(out_dir / "paper_constraints_best_summary.csv", best_rows)
    summary = {
        "script": "pose_constraint_utils.py",
        "dataset_keys": dataset_keys,
        "frames": int(gt_pose.shape[0]),
        "sensor_mapping": dict(zip(SENSORS, SENSOR_JOINT_NAMES)),
        "c_s_source": args.c_s_pt,
        "joint_limits_source": args.joint_limits_csv,
        "acc_global_config": {
            "target": "dip_reference_acc",
            "frame": "world",
            "convention": "world_no_gravity",
            "translation": "none",
            "sensor_position_offset": "none",
            "loss": "clipped Huber",
        },
        "hinge_axis_rows": hinge_axis_rows,
        "final_rows": final_rows,
        "best_rows": best_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "paper_constraints_report.md").open("w") as f:
        f.write("# Paper-Constraint Orientation Experiments\n\n")
        f.write("No SMPL pose prior. No VPoser. No AMASS prior. No supervised pose loss.\n\n")
        f.write("## Experiments\n\n")
        f.write("| experiment | pose | body | root | sensor ori | bone global | r shoulder | r elbow | r wrist | acc MAE | ori loss diff |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in final_rows:
            acc_mae = row["acc_mae"] if row["acc_mae"] != "" else float("nan")
            f.write(
                f"| {row['experiment']} | {row['total_pose_error_deg']:.4f} | {row['body_joint_error_deg']:.4f} | "
                f"{row['root_global_error_deg']:.4f} | {row['sensor_ori_error_mean_deg']:.4f} | "
                f"{row['sensor_bone_global_error_mean_deg']:.4f} | {row['right_shoulder_local_error_deg']:.4f} | "
                f"{row['right_elbow_local_error_deg']:.4f} | {row['right_wrist_local_error_deg']:.4f} | "
                f"{float(acc_mae):.4f} | {row['loss_ori_abs_diff_rad']:.8f} |\n"
            )
        f.write("\n## Hinge Axis Config\n\n")
        f.write("| joint | kept axis | range deg | off-axis bound deg |\n|---|---|---:|---:|\n")
        for row in hinge_axis_rows:
            f.write(f"| {row['joint']} | {row['kept_axis']} | {row['kept_axis_range_deg']:.4f} | {row['off_axis_bound_deg']:.4f} |\n")
        f.write("\n## Acceleration Config\n\n")
        f.write("Exp4 uses one global config for all sensors: DIP reference acceleration, world frame, world_no_gravity, no root translation, no sensor position offset, clipped Huber loss.\n")

    print("OUT_DIR", out_dir)
    print("FINAL SUMMARY")
    for row in final_rows:
        print(
            row["experiment"],
            "pose", row["total_pose_error_deg"],
            "body", row["body_joint_error_deg"],
            "ori", row["sensor_ori_error_mean_deg"],
            "rshoulder", row["right_shoulder_local_error_deg"],
            "relbow", row["right_elbow_local_error_deg"],
            "rwrist", row["right_wrist_local_error_deg"],
            "acc", row["acc_mae"],
            "ori_diff", row["loss_ori_abs_diff_rad"],
        )


if __name__ == "__main__":
    main()
