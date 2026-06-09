from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.metrics.mocap_metrics import METRIC_COLUMNS, metrics_from_hybrid_summary
from src.utils.config import output_dir, resolve_config, write_resolved_config


def write_metrics(out_dir: Path, metrics: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_COLUMNS + ["status"])
        writer.writeheader()
        writer.writerow({key: metrics.get(key, "NA") for key in METRIC_COLUMNS + ["status"]})
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Public evaluation entrypoint.")
    parser.add_argument("--config", default="configs/mocap_dip.yaml")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--sensor_set", default=None)
    parser.add_argument("--placement_mode", choices=["known", "unknown"], default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--override", action="append", default=[])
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
    summary_path = out_dir / "hybrid_summary.json"
    if not summary_path.exists():
        metrics = {
            "dataset": config.get("dataset", "dip"),
            "experiment": config.get("experiment", "main_mocap"),
            "variant": config.get("variant", "full"),
            "sensor_set": config.get("sensor_set", "six"),
            "placement_mode": config.get("placement_mode", "known"),
            "split": config.get("split", "standard"),
            "seed": config.get("seed", 0),
            "sip_error": "NA",
            "angular_error": "NA",
            "position_error": "NA",
            "mesh_error": "NA",
            "status": "missing_training_summary",
        }
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = metrics_from_hybrid_summary(summary, config)
        metrics["status"] = "ok"
    write_metrics(out_dir, metrics)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
