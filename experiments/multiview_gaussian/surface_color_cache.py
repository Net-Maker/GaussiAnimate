import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from .fit_surface_color import Appearance
from .guide_cache import file_hash, training_mask
from .human_pose import ACTORSHQ_SMPLX

CAMERAS = [0, 40, 80, 120]
ATLAS = list(range(192, 221, 4))
CALIBRATION = list(range(194, 223, 4))


def calibration_images(folder, case, camera, motion, weights, shape):
    root = Path(folder)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    names = {f"{t}_{c}.npy" for t in CALIBRATION for c in CAMERAS}
    if (
        manifest["sequence"] != case
        or manifest["geometry_frames"] != 192
        or manifest["network_sha256"] != file_hash(weights)
        or manifest["camera_sha256"] != file_hash(camera)
        or manifest["motion_sha256"] != file_hash(motion)
        or manifest["color_space"] != "pre_exposure_rgb"
        or manifest["adapted_frames"] != ATLAS
        or set(manifest["views"]) != names
    ):
        raise ValueError("Mismatched training-only predictions")
    for t in CALIBRATION:
        for c in CAMERAS:
            name = f"{t}_{c}.npy"
            if file_hash(root / name) != manifest["views"][name]:
                raise ValueError("Changed calibration image")
            original = np.load(root / name, allow_pickle=False)
            if original.shape != shape or original.dtype != np.float32:
                raise ValueError("Expected full-resolution pre-exposure RGB")
            yield t, c, original


def prepare(
    case,
    motion,
    params,
    data_root,
    guide_dir,
    guide_weights,
    calibration_dir,
    output_dir,
):
    camera = Path(data_root) / "train_meta.json"
    meta = json.loads(camera.read_text(encoding="utf8"))
    with np.load(motion, allow_pickle=False) as source:
        m = dict(source)
    if (
        case != str(m["case"])
        or not case.startswith("actorshq_")
        or str(m["dataset"]) != "actorshq"
        or str(m["pose_schema"]) != ACTORSHQ_SMPLX
        or int(m["source_frames"]) != 300
        or len(m["local_rotations"]) != 300
        or len(m["root_translation"]) != 300
        or len(meta["fn"]) < 300
    ):
        raise ValueError("Expected original 300-frame corrected ActorsHQ motion")
    guide = Path(guide_dir) / "manifest.json"
    g = json.loads(guide.read_text(encoding="utf8"))
    if (
        g["motion_sha256"] != file_hash(motion)
        or g["camera_sha256"] != file_hash(camera)
        or g["sequence"] != case
        or g["training_frames"] != 240
        or g["frames"] != 300
        or g["mode"] != "calibrated"
        or g["cameras"] != CAMERAS
    ):
        raise ValueError("Expected original camera, motion and guide")
    with np.load(params, allow_pickle=False) as source:
        gain = np.exp(source["cam_m"])
        bias = source["cam_c"]

    def rgb(t, c):
        if t not in ATLAS + CALIBRATION or c not in CAMERAS:
            raise ValueError("Expected assigned training time and camera")
        fn = Path(meta["fn"][t][c])
        if fn.is_absolute() or ".." in fn.parts:
            raise ValueError("Expected relative training image path")
        with Image.open(Path(data_root) / "ims" / fn) as image:
            return np.array(image.convert("RGB"))

    def mask(t, c):
        return training_mask(data_root, meta, 240, t, c)

    model = Appearance(
        m, meta, CAMERAS, 192, ATLAS, CALIBRATION, 240, 300, mask, rgb, gain, bias
    )
    model.calibrate(
        calibration_images(
            calibration_dir,
            case,
            camera,
            motion,
            guide_weights,
            (meta["h"], meta["w"], 3),
        )
    )
    info = model.export(output_dir, case, guide, guide_weights, motion, camera)
    print(
        json.dumps(
            dict(
                sequence=case,
                coefficients=info["coefficients"],
                views=len(info["views"]),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            'Prepare optional ActorsHQ render fields on the workstation.\n'
            '\n'
            'Take the same frozen predictor as used by the original guided renderer. The\n'
            'calibration directory contains its *inner*, pre-exposure rendering of 32\n'
            'training images (four views at eight interleaved times). This command only\n'
            'loads the original training photographs and silhouettes. The callback never\n'
            'requests evaluation RGB, masks, positions or per-frame Gaussian appearance.\n'
        ),
    )
    for option in (
        "case",
        "motion",
        "params",
        "data-root",
        "guide-dir",
        "guide-weights",
        "calibration-dir",
        "output-dir",
    ):
        parser.add_argument("--" + option, required=True)
    cv2.setNumThreads(1)
    prepare(**vars(parser.parse_args()))
