import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .guide_cache import training_mask, file_hash
from .shape_hull import HullOutline
from .shape_blend import ShapeBlend
from .surface_color import SurfaceColor
from .human_pose import ACTORSHQ_SMPLX


def array_hash(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def prepare(
    case,
    motion,
    data_root,
    guide_dir,
    guide_weights,
    source_dir,
    calibration,
    output_dir,
):
    dest = Path(output_dir)
    if dest.exists():
        raise FileExistsError(dest)
    source = Path(source_dir) / "manifest.json"
    guide = Path(guide_dir) / "manifest.json"
    camera = Path(data_root) / "train_meta.json"
    spec = json.loads(guide.read_text())
    parent = json.loads(source.read_text())
    fit = json.loads(Path(calibration).read_text())
    split, stop, n, cams = 240, 300, 192, [0, 40, 80, 120]
    frames = range(split, stop)
    cal = list(range(n + 2, n + 32, 4))
    with np.load(motion, allow_pickle=False) as z:
        m = dict(z)
    if (
        not case.startswith("actorshq_")
        or str(m["case"]) != case
        or str(m["pose_schema"]) != ACTORSHQ_SMPLX
        or int(m["source_frames"]) != stop
        or len(m["local_rotations"]) != stop
        or file_hash(camera) != spec["camera_sha256"]
        or file_hash(motion) != spec["motion_sha256"]
        or "ray_texture" not in parent
        or parent["shape_frames"] != n
        or parent["calibration"] != cal
        or parent["atlas"] != list(range(n, n + 32, 4))
        or fit["case"] != case
        or fit["source"] != file_hash(source)
        or fit["calibration"] != cal
        or fit["cameras"] != cams
        or len(fit["consensus"]) != 5
        or set(fit["weights"]) != {str(k) for k in cams}
    ):
        raise ValueError("Mismatched training inputs or calibration")
    SurfaceColor(source_dir, guide, guide_weights, case, frames, cams)
    meta = json.loads(camera.read_text())

    def mask(t, k):
        if k not in cams or f"{t}_{k}" not in parent["training_masks"]:
            raise ValueError("Unexpected silhouette frame")
        return training_mask(data_root, meta, n, t, k)

    geo = HullOutline(m, meta, cams, stop, n, mask)
    geo.fuse()
    if [array_hash(geo.consensus[k]) for k in range(-1, 4)] != fit["consensus"]:
        raise ValueError("Shape fit differs from the training prefix")
    tree = geo.train()
    if geo.read != parent["training_masks"]:
        raise ValueError("Training mask mismatch")
    result = dict(
        method="pose_hull_mix_v1",
        case=case,
        parent=file_hash(source),
        cameras=cams,
        training_frames=split,
        shape_frames=n,
        calibration=cal,
        motion=file_hash(motion),
        weights=fit["weights"],
        training_masks=geo.read,
        training_images={
            f"{t}_{k}": parent["training_images"][f"{t}_{k}"] for t in cal for k in cams
        },
        fit=file_hash(calibration),
        views={},
    )
    dest.mkdir(mode=0o700, parents=True)
    for t in frames:
        for k in cams:
            p = geo.predict(tree, t, k)
            name = f"{t}_{k}.npz"
            if (
                p.dtype != np.float32
                or not np.isfinite(p).all()
                or p.min() < 0
                or p.max() > 1
            ):
                raise ValueError("Invalid shape probability")
            np.savez_compressed(dest / name, prob=p)
            result["views"][name] = file_hash(dest / name)
    (dest / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    ShapeBlend(dest, source_dir, case, cams, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Export pose-only shape fields using the original training masks and frozen fit.',
    )
    for key in [
        "case",
        "motion",
        "data-root",
        "guide-dir",
        "guide-weights",
        "source-dir",
        "calibration",
        "output-dir",
    ]:
        parser.add_argument("--" + key, required=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    prepare(**vars(parser.parse_args()))
