from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Check virtual IMU output contracts.")
    parser.parse_args()
    from src.models.phys_ssl_model import PhysSSLModel

    output = PhysSSLModel().forward({})
    keys = ["virtual_acc", "virtual_gyro", "virtual_orientation", "z_input", "z_recon"]
    print({key: output[key] is not None for key in keys})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
