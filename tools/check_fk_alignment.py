from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a minimal SMPL FK shape check.")
    parser.parse_args()
    try:
        import torch
        from physics.smpl_fk import smpl_axis_angle_fk
    except ImportError as exc:
        raise RuntimeError("This tool requires torch and the project physics modules.") from exc
    pose = torch.zeros(1, 2, 24, 3)
    pos, rot = smpl_axis_angle_fk(pose)
    print({"joint_pos": tuple(pos.shape), "joint_rot": tuple(rot.shape)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
