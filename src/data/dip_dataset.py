from __future__ import annotations

from pathlib import Path


def validate_dip_root(dataset_dir: str | Path) -> Path:
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"DIP dataset directory does not exist: {root}. "
            "Run scripts/prepare_dip.sh or override paths.dataset_dir."
        )
    return root


def discover_sequence_files(dataset_dir: str | Path) -> list[Path]:
    root = validate_dip_root(dataset_dir)
    return sorted([*root.glob("*.pkl"), *root.glob("*.npz"), *root.glob("**/*.pkl"), *root.glob("**/*.npz")])
