from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_metric_files(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.glob("**/metrics.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        row["_path"] = str(path)
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys() if key != "_path"})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "NA") for key in fieldnames})


def maybe_plot_bar(path: Path, rows: list[dict], x_key: str, y_key: str, title: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib not installed; skipped plot {path}")
        return
    numeric = []
    for row in rows:
        try:
            numeric.append((str(row.get(x_key, "NA")), float(row.get(y_key))))
        except (TypeError, ValueError):
            continue
    if not numeric:
        return
    labels, values = zip(*numeric)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(max(5, len(labels) * 1.2), 3.5))
    plt.bar(labels, values)
    plt.ylabel(y_key)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate public experiment metrics.")
    parser.add_argument("--root", default="outputs")
    args = parser.parse_args()
    root = Path(args.root)
    rows = read_metric_files(root)
    write_csv(root / "summary_all.csv", rows)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("experiment", "unknown"))].append(row)
    table_map = {
        "main_mocap": "main_mocap_table.csv",
        "sparse_reasoning": "sparse_reasoning_table.csv",
        "placement_mode": "placement_mode_table.csv",
    }
    for experiment, filename in table_map.items():
        write_csv(root / filename, grouped.get(experiment, []))
    maybe_plot_bar(root / "sparse_reasoning" / "angular_error_by_variant.png", grouped.get("sparse_reasoning", []), "variant", "angular_error", "Sparse reasoning")
    maybe_plot_bar(root / "placement_mode" / "placement_mode_bar.png", grouped.get("placement_mode", []), "placement_mode", "angular_error", "Placement mode")
    print(f"Wrote summaries under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
