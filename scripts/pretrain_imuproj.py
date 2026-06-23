import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parents[1]))

from models.imuproj import IMUProjConfig, IMUProjMAE  # noqa: E402
from scripts.train_ttc_orientation_only_full_dataset import (  # noqa: E402
    WindowDataset,
    build_windows,
    collate_batch,
    load_sequence_cache,
    normalize_sequences,
    split_sequences,
)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def masked_reconstruction_loss(pred, target, mask, sensor_count):
    channels = target.shape[-1] // sensor_count
    pred_sensor = pred.reshape(pred.shape[0], pred.shape[1], sensor_count, channels)
    target_sensor = target.reshape(target.shape[0], target.shape[1], sensor_count, channels)
    loss_all = F.smooth_l1_loss(pred_sensor, target_sensor)
    if mask.any():
        loss_masked = F.smooth_l1_loss(pred_sensor[mask], target_sensor[mask])
    else:
        loss_masked = loss_all
    return loss_masked, loss_all


def corrupt_features(x, args, train):
    if not train:
        return x
    out = x
    if args.input_noise_std > 0:
        out = out + torch.randn_like(out) * float(args.input_noise_std)
    if args.feature_dropout_prob > 0:
        keep = torch.rand_like(out) >= float(args.feature_dropout_prob)
        out = out * keep.to(out.dtype)
    if args.sensor_dropout_prob > 0:
        channels = out.shape[-1] // int(args.sensor_count)
        sensor = out.reshape(out.shape[0], out.shape[1], int(args.sensor_count), channels)
        keep = torch.rand(out.shape[0], 1, int(args.sensor_count), 1, device=out.device) >= float(args.sensor_dropout_prob)
        sensor = sensor * keep.to(sensor.dtype)
        out = sensor.reshape_as(out)
    return out


def run_epoch(model, loader, opt, device, args, train):
    model.train(train)
    totals = {"masked_loss": 0.0, "full_loss": 0.0}
    count = 0
    for batch_idx, batch in enumerate(loader, start=1):
        x = batch["features"].to(device)
        with torch.set_grad_enabled(train):
            x_in = corrupt_features(x, args, train)
            out = model(
                x_in,
                temporal_mask_ratio=args.temporal_mask_ratio if train else args.val_temporal_mask_ratio,
                sensor_mask_ratio=args.sensor_mask_ratio if train else args.val_sensor_mask_ratio,
            )
            masked_loss, full_loss = masked_reconstruction_loss(out["pred"], x, out["mask"], args.sensor_count)
            loss = masked_loss + float(args.full_recon_weight) * full_loss
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
        batch_size = x.shape[0]
        totals["masked_loss"] += float(masked_loss.detach()) * batch_size
        totals["full_loss"] += float(full_loss.detach()) * batch_size
        count += batch_size
        if train and args.progress_every > 0 and (
            batch_idx == 1 or batch_idx % args.progress_every == 0 or batch_idx == len(loader)
        ):
            print(
                f"  pretrain batch={batch_idx}/{len(loader)} masked={float(masked_loss.detach()):.6f} full={float(full_loss.detach()):.6f}",
                flush=True,
            )
    return {key: value / max(1, count) for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description="Pretrain frozen IMUProj with temporal/sensor masked reconstruction.")
    parser.add_argument("--dataset_dir", default="/workspace/datasets/dip_imu/converted_sparse6_belly_pelvis")
    parser.add_argument("--out_dir", default="outputs/pretrain/imuproj_dip_sparse6_1024w")
    parser.add_argument("--window_len", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--sensor_count", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--decoder_depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--temporal_mask_ratio", type=float, default=0.5)
    parser.add_argument("--sensor_mask_ratio", type=float, default=0.25)
    parser.add_argument("--val_temporal_mask_ratio", type=float, default=0.5)
    parser.add_argument("--val_sensor_mask_ratio", type=float, default=0.25)
    parser.add_argument("--full_recon_weight", type=float, default=0.0)
    parser.add_argument("--input_noise_std", type=float, default=0.0)
    parser.add_argument("--feature_dropout_prob", type=float, default=0.0)
    parser.add_argument("--sensor_dropout_prob", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--progress_every", type=int, default=25)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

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

    train_windows = build_windows(sequences, train_names, args.window_len, args.stride)
    val_windows = build_windows(sequences, val_names, args.window_len, args.stride)
    train_loader = DataLoader(
        WindowDataset(sequences, train_windows),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        WindowDataset(sequences, val_windows),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
    )

    sample = sequences[0].features[: args.window_len]
    config = IMUProjConfig(
        input_dim=int(sample.shape[-1]),
        seq_len=args.window_len,
        sensor_count=args.sensor_count,
        d_model=args.d_model,
        depth=args.depth,
        nhead=args.nhead,
        decoder_depth=args.decoder_depth,
        dropout=args.dropout,
    )
    model = IMUProjMAE(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    rows = []
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, train_loader, opt, device, args, train=True)
        val = run_epoch(model, val_loader, opt, device, args, train=False)
        row = {
            "epoch": epoch,
            "train_masked_loss": train["masked_loss"],
            "train_full_loss": train["full_loss"],
            "val_masked_loss": val["masked_loss"],
            "val_full_loss": val["full_loss"],
        }
        rows.append(row)
        write_csv(out_dir / "pretrain_log.csv", rows)
        print(
            f"epoch={epoch:03d} train_masked={train['masked_loss']:.6f} train_full={train['full_loss']:.6f} "
            f"val_masked={val['masked_loss']:.6f} val_full={val['full_loss']:.6f}",
            flush=True,
        )
        payload = {
            "model": model.state_dict(),
            "config": config.__dict__,
            "normalizer": normalizer,
            "epoch": epoch,
            "val_masked_loss": val["masked_loss"],
            "args": vars(args),
        }
        torch.save(payload, out_dir / "imu_proj_final.pt")
        if val["masked_loss"] < best_val:
            best_val = val["masked_loss"]
            torch.save(payload, out_dir / "imu_proj_best.pt")

    summary = {
        "best_val_masked_loss": best_val,
        "final": rows[-1] if rows else {},
        "num_sequences": len(sequences),
        "num_train_windows": len(train_windows),
        "num_val_windows": len(val_windows),
        "args": vars(args),
    }
    (out_dir / "pretrain_summary.json").write_text(json.dumps(summary, indent=2))
    print("OUT_DIR", out_dir)
    print("BEST_VAL_MASKED_LOSS", best_val)


if __name__ == "__main__":
    main()
