from __future__ import annotations

import argparse

from src.export_results import main as export_main


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate result tables and plots.")
    parser.add_argument("--root", default="outputs")
    args = parser.parse_args()
    import sys

    old = sys.argv
    sys.argv = [old[0], "--root", args.root]
    try:
        return export_main()
    finally:
        sys.argv = old


if __name__ == "__main__":
    raise SystemExit(main())
