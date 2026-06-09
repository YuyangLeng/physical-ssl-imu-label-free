from __future__ import annotations

import argparse

from src.data.dip_dataset import discover_sequence_files


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect available converted DIP sequence files.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    files = discover_sequence_files(args.dataset_dir)
    print(f"found_sequences={len(files)}")
    for path in files[: args.limit]:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
