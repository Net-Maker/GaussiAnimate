import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .ray_texture import RayTexture
from .fit_surface_color import Outline

from .guide_cache import training_mask, file_hash
from .human_pose import ACTORSHQ_SMPLX
from .surface_color import SurfaceColor


def array_hash(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def prepare(
    case,
    params,
    motion,
    data_root,
    guide_dir,
    guide_weights,
    source_dir,
    output_dir,
):
    src = Path(source_dir)
    dest = Path(output_dir)
    if dest.exists():
        raise FileExistsError(dest)
    guide = Path(guide_dir) / "manifest.json"
    spec = json.loads(guide.read_text(encoding="utf8"))
    camera = Path(data_root) / "train_meta.json"
    meta = json.loads(camera.read_text(encoding="utf8"))
    with np.load(motion, allow_pickle=False) as z:
        m = dict(z)
    if not case.startswith("actorshq_"):
        raise ValueError("Training ray export is for ActorsHQ only")
    frames, split, end, cams = 300, 240, 192, [0, 40, 80, 120]
    if (
        file_hash(camera) != spec["camera_sha256"]
        or file_hash(motion) != spec["motion_sha256"]
        or str(m["case"]) != case
        or int(m["source_frames"]) != frames
        or len(m["root_translation"]) != frames
        or len(m["local_rotations"]) != frames
        or len(meta["fn"]) < frames
        or spec["training_frames"] != split
        or spec["frames"] != frames
        or spec["cameras"] != cams
        or (meta["h"], meta["w"]) != (spec["height"], spec["width"])
    ):
        raise ValueError("Inconsistent sequence, camera, motion or interval")
    args = (src, guide, guide_weights, case, range(split, frames), cams)
    if str(m["dataset"]) != "actorshq" or str(m["pose_schema"]) != ACTORSHQ_SMPLX:
        raise ValueError("Expected corrected ActorsHQ motion")
    SurfaceColor(*args)
    manifest = src / "manifest.json"
    base = json.loads(manifest.read_text(encoding="utf8"))
    step = 4
    atlas = list(range(end, end + 8 * step, step))
    if (
        base["shape_frames"] != end
        or "ray_texture" in base
        or base["atlas"] != atlas
        or max(atlas) >= split
    ):
        raise ValueError("Expected the original training atlas and frame set")

    def mask(t, k):
        if t not in atlas or k not in cams:
            raise ValueError("Only the original atlas frames may be read")
        return training_mask(data_root, meta, split, t, k)

    outline = Outline(m, meta, cams, frames, end, mask)
    tex = RayTexture(outline, atlas, split)
    with np.load(params, allow_pickle=False) as archive:
        gain = np.exp(archive["cam_m"])
        bias = archive["cam_c"]
    for t in atlas:
        for k in cams:
            seg = mask(t, k)
            with Image.open(Path(data_root) / "ims" / meta["fn"][t][k]) as image:
                gt = np.asarray(image.convert("RGB"))
            if [array_hash(gt), array_hash(seg)] != base["training_images"][f"{t}_{k}"]:
                raise ValueError("Training colors or mask differ from source")
            tex.observe(outline.body(t, k), t, k, gt, seg, gain[k], bias[k])
    tex.finish()
    record = dict(
        base,
        views={},
        ray_texture=dict(
            frames=atlas,
            method="surface_ray_knn_v1",
            motion=spec["motion_sha256"],
            features=array_hash(tex.index.data),
            observations=array_hash(tex.targets),
            parent=file_hash(manifest),
        ),
    )
    dest.mkdir(mode=0o700, parents=True)
    for t in range(split, frames):
        for k in cams:
            name = f"{t}_{k}.npz"
            if file_hash(src / name) != base["views"][name]:
                raise ValueError(f"Unexpected texture {name}")
            with np.load(src / name, allow_pickle=False) as data:
                field = data["field"]
            if (
                field.shape != (outline.h, outline.w, 4)
                or field.dtype != np.float32
                or not np.isfinite(field).all()
            ):
                raise ValueError(f"Damaged texture {name}")
            old, new = tex.colors(outline.body(t, k), t, k, field[:, :, 3])
            if not np.allclose(old, field[:, :, :3], rtol=0, atol=2e-6):
                raise ValueError(f"Cannot reproduce source colors for {name}")
            field[:, :, :3] = new
            if (
                not np.isfinite(field).all()
                or field[:, :, 3].min() < 0
                or field[:, :, 3].max() > 1
            ):
                raise ValueError("Nonfinite or out-of-range coverage")
            np.savez_compressed(dest / name, field=field)
            record["views"][name] = file_hash(dest / name)
    (dest / "manifest.json").write_text(
        json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf8"
    )
    return record


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Rebuild ActorsHQ RGB in a frozen surface field from the original training atlas.\n'
            '\n'
            'The query needs only a pose, a calibrated camera and the precomputed support\n'
            'field. The original coverage values, color coefficients and support weights\n'
            'are retained. Positions, target photographs and target masks are not read.\n'
        ),
    )
    parser.add_argument("--case", required=True)
    for name in (
        "params",
        "motion",
        "data-root",
        "guide-dir",
        "guide-weights",
        "source-dir",
        "output-dir",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    result = prepare(**vars(parser.parse_args()))
    print(
        "Prepared",
        len(result["views"]),
        "views from training poses",
        result["ray_texture"]["frames"],
    )


if __name__ == "__main__":
    main()
