import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_mask(data_root, camera, split, frame, view):
    if not 0 <= frame < split:
        raise ValueError("Guide calibration requires a training frame")
    from PIL import Image

    name = Path(camera["fn"][frame][view]).with_suffix(".png")
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Expected relative mask path")
    with Image.open(Path(data_root) / "seg" / name) as img:
        mask = np.asarray(img)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return np.ascontiguousarray(
        mask if mask.dtype == bool else mask > 128, dtype=np.uint8
    )


def export_guide(case, motion, data_root, output_dir, cameras, mode):
    from .surface_proxy import Guide
    from .cloth_guide import estimate_guide

    camera_path = Path(data_root) / "train_meta.json"
    meta = json.loads(camera_path.read_text(encoding="utf8"))
    with np.load(motion, allow_pickle=False) as source:
        m = dict(source)
    end = int(m["source_frames"])
    split = end * 4 // 5
    if (
        str(m["case"]) != case
        or len(m["local_rotations"]) != end
        or len(m["root_translation"]) != end
        or len(meta["fn"]) < end
        or not split
    ):
        raise ValueError("Inconsistent pose or video length")
    if (
        not cameras
        or len(set(cameras)) != len(cameras)
        or min(cameras) < 0
        or max(cameras) >= len(meta["fn"][0])
    ):
        raise ValueError("Invalid camera IDs")
    if mode not in ("surface", "calibrated"):
        raise ValueError("Unknown guide")
    if str(m["dataset"]) == "actorshq":
        from .human_pose import ACTORSHQ_SMPLX

        if str(m.get("pose_schema", "")) != ACTORSHQ_SMPLX:
            raise ValueError("Expected corrected ActorsHQ motion")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    guide = Guide(m, end, split)
    training = {}

    def getmask(t, cam):
        arr = training_mask(data_root, meta, split, t, cam)
        training[f"{t}_{cam}"] = hashlib.sha256(arr).hexdigest()
        return arr

    views = {}
    times = range(split, end)
    for cam in cameras:
        cal = (
            estimate_guide(
                guide.all_vertices,
                guide.faces,
                guide.weights,
                guide.fk,
                meta,
                split,
                cam,
                times,
                getmask,
            )
            if mode == "calibrated"
            else None
        )
        for t in times:
            arr = guide.frame(
                t,
                np.float32(meta["k"][t][cam]),
                np.float32(meta["w2c"][t][cam]),
                meta["h"],
                meta["w"],
            )
            if cal is not None:
                frame, profile = next(cal)
                if frame != t:
                    raise ValueError("Unexpected frame in calibrated guide")
                arr = np.concatenate((arr, profile), axis=-1)
            key = f"{t}_{cam}.npz"
            np.savez_compressed(out / key, guide=arr)
            views[key] = file_hash(out / key)
    info = dict(
        sequence=case,
        mode=mode,
        frames=end,
        training_frames=split,
        cameras=list(cameras),
        height=meta["h"],
        width=meta["w"],
        camera_sha256=file_hash(camera_path),
        motion_sha256=file_hash(motion),
        training_masks=training,
        views=views,
    )
    (out / "manifest.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    return info


def main():
    import cv2

    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(
        description=(
            'Local pose-guide preprocessing. Assets stay on the workstation.\n'
            '\n'
            'Use the identical pose export as local_partmm. The optional contour calibration\n'
            'is restricted to the fitting prefix. No reference image file is opened.\n'
        ),
    )
    p.add_argument("--case", required=True)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cameras", type=int, nargs="+", required=True)
    p.add_argument("--mode", choices=["surface", "calibrated"], required=True)
    r = export_guide(**vars(p.parse_args()))
    print(r["sequence"], r["mode"], len(r["views"]), "views")


if __name__ == "__main__":
    main()
