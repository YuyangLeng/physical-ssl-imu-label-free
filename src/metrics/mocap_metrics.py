from __future__ import annotations


METRIC_COLUMNS = [
    "dataset",
    "experiment",
    "variant",
    "sensor_set",
    "placement_mode",
    "split",
    "seed",
    "sip_error",
    "angular_error",
    "position_error",
    "mesh_error",
]


def metrics_from_hybrid_summary(summary: dict, config: dict) -> dict:
    final_val = summary.get("final_val", {})
    angular = final_val.get("expected_pose_error_deg", summary.get("best_val_expected_pose_error_deg", "NA"))
    return {
        "dataset": config.get("dataset", "dip"),
        "experiment": config.get("experiment", "main_mocap"),
        "variant": config.get("variant", "full"),
        "sensor_set": config.get("sensor_set", "six"),
        "placement_mode": config.get("placement_mode", "known"),
        "split": config.get("split", "standard"),
        "seed": config.get("seed", 0),
        "sip_error": angular,
        "angular_error": angular,
        "position_error": "NA",
        "mesh_error": "NA",
    }
