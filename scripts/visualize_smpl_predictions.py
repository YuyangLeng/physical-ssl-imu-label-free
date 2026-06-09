import argparse
import json
from pathlib import Path

import torch


SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]


def parse_frames(spec, num_frames):
    if spec:
        frames = [int(x.strip()) for x in spec.split(",") if x.strip()]
    else:
        count = min(8, num_frames)
        frames = torch.linspace(0, num_frames - 1, steps=count).round().long().tolist()
    return [f for f in frames if 0 <= f < num_frames]


def write_obj(path, vertices, faces):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for v in vertices:
            f.write(f"v {float(v[0]):.8f} {float(v[1]):.8f} {float(v[2]):.8f}\n")
        for face in faces:
            a, b, c = [int(x) + 1 for x in face]
            f.write(f"f {a} {b} {c}\n")


def export_smpl_objs(pose, frames, out_dir, model_path, gender):
    try:
        import smplx
    except Exception as exc:
        raise RuntimeError(f"smplx is not installed: {exc}") from exc

    model = smplx.create(
        model_path,
        model_type="smpl",
        gender=gender,
        batch_size=len(frames),
        use_pca=False,
    )
    pose_f = pose[frames].float()
    with torch.no_grad():
        output = model(
            global_orient=pose_f[:, 0],
            body_pose=pose_f[:, 1:].reshape(len(frames), 69),
            betas=torch.zeros(len(frames), 10),
            transl=torch.zeros(len(frames), 3),
        )
    vertices = output.vertices.detach().cpu()
    faces = torch.as_tensor(model.faces, dtype=torch.long)
    paths = []
    for i, frame in enumerate(frames):
        obj_path = Path(out_dir) / f"smpl_{frame:06d}.obj"
        write_obj(obj_path, vertices[i], faces)
        paths.append(str(obj_path))
    return paths


def save_skeleton_preview(joints, frames, out_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        Path(out_path).with_suffix(".txt").write_text(f"matplotlib unavailable: {exc}\n")
        return None

    cols = min(4, len(frames))
    rows = (len(frames) + cols - 1) // cols
    fig = plt.figure(figsize=(4 * cols, 4 * rows))
    for i, frame in enumerate(frames):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        xyz = joints[frame].detach().cpu()
        for joint_id, parent in enumerate(SMPL_PARENTS):
            if parent < 0:
                continue
            a = xyz[parent]
            b = xyz[joint_id]
            ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color="black", linewidth=1.5)
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=8, c="tab:blue")
        ax.set_title(f"frame {frame}")
        center = xyz.mean(dim=0)
        radius = (xyz - center).norm(dim=1).max().clamp_min(0.5)
        ax.set_xlim(float(center[0] - radius), float(center[0] + radius))
        ax.set_ylim(float(center[1] - radius), float(center[1] + radius))
        ax.set_zlim(float(center[2] - radius), float(center[2] + radius))
        ax.view_init(elev=12, azim=-70)
        ax.set_axis_off()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def main():
    parser = argparse.ArgumentParser(description="Export prediction sample poses as SMPL OBJ files, with skeleton fallback.")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--prediction_pt", default="prediction_sample_first_val_batch.pt")
    parser.add_argument("--pose_key", choices=["pred_pose_expectation", "pred_pose_mode", "gt_pose_eval_only"], default="pred_pose_expectation")
    parser.add_argument("--batch_index", type=int, default=0)
    parser.add_argument("--frames", default="")
    parser.add_argument("--model_path", default="", help="Directory containing official SMPL model files for smplx.create(..., model_type='smpl').")
    parser.add_argument("--gender", default="neutral")
    parser.add_argument("--out_dir", default="")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "smpl_visualization"
    payload = torch.load(run_dir / args.prediction_pt, map_location="cpu", weights_only=False)
    pose = payload[args.pose_key][args.batch_index]
    frames = parse_frames(args.frames, pose.shape[0])
    outputs = {"run_dir": str(run_dir), "pose_key": args.pose_key, "frames": frames, "smpl_objs": [], "skeleton_preview": None}

    if args.model_path:
        try:
            outputs["smpl_objs"] = export_smpl_objs(pose, frames, out_dir / "objs", args.model_path, args.gender)
        except Exception as exc:
            outputs["smpl_error"] = str(exc)

    joints_key = "pred_joint_pos" if args.pose_key != "gt_pose_eval_only" else "pred_joint_pos"
    if joints_key in payload:
        joints = payload[joints_key][args.batch_index]
        outputs["skeleton_preview"] = save_skeleton_preview(joints, frames, out_dir / "skeleton_preview.png")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "visualization_summary.json").write_text(json.dumps(outputs, indent=2))
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
