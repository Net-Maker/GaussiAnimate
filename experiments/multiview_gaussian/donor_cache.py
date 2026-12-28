import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from .dna_view_support import DnaSupport
from .donor_outline import DonorOutline
from .guide_cache import training_mask, file_hash
from .human_pose import ACTORSHQ_SMPLX
from .register_dna import registration
from .surface_color import SurfaceColor, donor_frames


def array_hash(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()


def read_clouds(path, frames, end):
    if end > frames * 4 // 5:
        raise ValueError("Cloud interval crosses the training split")
    ids = donor_frames(end)
    with ZipFile(path) as z, z.open("means3D.npy") as stream:
        version = np.lib.format.read_magic(stream)
        header = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }.get(version)
        if header is None:
            raise ValueError("Unsupported position file")
        shape, order, dtype = header(stream)
        if (
            order
            or dtype != np.float32
            or len(shape) != 3
            or shape[0] != frames
            or shape[1] <= 0
            or shape[2] != 3
        ):
            raise ValueError("Expected C-order float32 positions [frames,N,3]")
        xyz = np.empty((len(ids), *shape[1:]), dtype=dtype)
        tmp = np.empty_like(xyz[0])
        for t in range(ids[-1] + 1):
            if stream.readinto(tmp) != tmp.nbytes:
                raise ValueError("Missing training position")
            if t in ids:
                xyz[ids.index(t)] = tmp
    with np.load(path, allow_pickle=False) as data:
        size = np.exp(data["log_scales"])
        opacity = 1 / (1 + np.exp(-data["logit_opacities"]))
    if not np.isfinite(xyz).all() or len(size) != shape[1] or len(opacity) != shape[1]:
        raise ValueError("Invalid training positions or inconsistent static attributes")
    return ids, xyz, size, opacity


def prepare(
    case,
    params,
    motion,
    data_root,
    guide_dir,
    guide_weights,
    source_dir,
    output_dir,
    library,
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
    dna = case.startswith("dna_")
    frames, split, end, cams = (
        (150, 120, 96, [0, 12, 24, 36]) if dna else (300, 240, 192, [0, 40, 80, 120])
    )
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
    if dna:
        if (
            registration(m, split, template=os.environ["GA_ACTORSHQ_SMPLX_MODEL"])
            is None
        ):
            raise ValueError("DNA requires registered motion")
        DnaSupport(*args, device="cpu")
    else:
        if str(m["dataset"]) != "actorshq" or str(m["pose_schema"]) != ACTORSHQ_SMPLX:
            raise ValueError("Expected corrected ActorsHQ motion")
        SurfaceColor(*args)
    manifest = src / "manifest.json"
    base = json.loads(manifest.read_text(encoding="utf8"))
    if base["shape_frames"] != end or "training_donors" in base:
        raise ValueError("Require an original surface color cache")
    ids, xyz, size, opacity = read_clouds(params, frames, end)

    def mask(t, k):
        return training_mask(data_root, meta, end, t, k)

    outline = DonorOutline(m, meta, cams, frames, end, mask).attach(
        ids, xyz, size, opacity, library
    )
    fit = outline.train()
    if outline.read != base["training_masks"]:
        raise ValueError("Mask identity mismatch")
    record = dict(
        base,
        views={},
        training_donors=dict(
            frames=ids,
            method="cloud_projection_v1",
            motion=spec["motion_sha256"],
            xyz=array_hash(xyz),
            scale=array_hash(size),
            opacity=array_hash(opacity),
            parent=file_hash(manifest),
        ),
    )
    dest.mkdir(mode=0o700, parents=True)
    if dna:
        shutil.copyfile(src / "support.npz", dest / "support.npz")
        if file_hash(dest / "support.npz") != base["support_sha256"]:
            raise ValueError("Failed to retain DNA support network")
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
            field[:, :, 3] = outline.predict(fit, t, k)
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
            'Replace only alpha in an existing, frozen training-color cache.\n'
            '\n'
            'Use training point positions in their original units (meters), static scales and\n'
            'opacities, skeleton motion and original cameras. The earlier calibration weights\n'
            'and every RGB sample are copied without refitting. No query photos, masks,\n'
            'positions, per-frame splat rotations or colors are inputs to this command.\n'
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
        "library",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    result = prepare(**vars(parser.parse_args()))
    print(
        "Prepared",
        len(result["views"]),
        "views from training poses",
        result["training_donors"]["frames"],
    )


if __name__ == "__main__":
    main()
