import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .guided_matte import digest


def solve_weight(sums):
    total, dot, fg_total, fg_dot = map(float, sums)
    if (
        not all(map(math.isfinite, (total, dot, fg_total, fg_dot)))
        or not 0 <= fg_total <= total
    ):
        raise ValueError("Expected finite full and foreground statistics")
    bound = 2 * fg_dot / (fg_total + 1e-10) if fg_total > 1e-10 else 1.0
    optimum = (dot + 0.6 * fg_dot) / (total + 0.6 * fg_total + 1e-10)
    return max(0.0, min(1.0, optimum, bound))


def check_schedule(prefix, atlas, calibration):
    if not atlas or not calibration:
        raise ValueError("Require both texture and calibration observations")
    if set(atlas) & set(calibration):
        raise ValueError("Texture and calibration frames must be disjoint")
    for times in (atlas, calibration):
        if any(type(t) is not int or t < 0 or t >= prefix for t in times):
            raise ValueError("Color fitting requires training frames only")
        if list(times) != sorted(set(times)):
            raise ValueError("Training observations must be ordered and unique")


def donor_frames(n):
    if type(n) is not int or n < 48:
        raise ValueError("Invalid donor interval")
    mask = np.linspace(0, n - 1, 48, dtype=int)
    gaps = np.diff(mask)
    choices = []
    for sub in np.array_split(np.arange(len(gaps)), 8):
        space = sub[gaps[sub] > 1]
        if not len(space):
            raise ValueError("Training prefix too short")
        j = space[len(space) // 2]
        choices.append(int((mask[j] + mask[j + 1]) // 2))
    assert len(set(choices)) == 8 and max(choices) < n and not set(choices) & set(mask)
    return choices


def check_donors(record, spec):
    info = record.get("training_donors")
    if "training_donors" not in record:
        return
    names = ("xyz", "scale", "opacity", "parent")
    start = record["shape_frames"]
    if (
        not isinstance(info, dict)
        or info.get("method") != "cloud_projection_v1"
        or info.get("frames") != donor_frames(start)
        or any(type(t) is not int for t in info["frames"])
        or info.get("motion") != spec["motion_sha256"]
        or not all(
            isinstance(info.get(k), str)
            and len(info[k]) == 64
            and all(s in "0123456789abcdef" for s in info[k])
            for k in names
        )
    ):
        raise ValueError("Invalid training cloud provenance")


def check_ray_texture(record, spec):
    if "ray_texture" not in record:
        return
    if not record["sequence"].startswith("actorshq_"):
        raise ValueError("The surface ray cache requires ActorsHQ")
    info = record["ray_texture"]
    if (
        not isinstance(info, dict)
        or info.get("method") != "surface_ray_knn_v1"
        or info.get("motion") != spec["motion_sha256"]
        or info.get("frames") != record["atlas"]
        or any(type(t) is not int for t in info["frames"])
        or any(
            not isinstance(info.get(k), str)
            or len(info[k]) != 64
            or any(c not in "0123456789abcdef" for c in info[k])
            for k in ("parent", "features", "observations")
        )
    ):
        raise ValueError("Invalid training ray provenance")


class SurfaceColor:
    version = 1
    sequence_prefix = "actorshq_"

    def __init__(self, folder, guide, weights, sequence, frames, cameras):
        self.folder = Path(folder)
        path = self.folder / "manifest.json"
        record = json.loads(path.read_text(encoding="utf8"))
        guide = Path(guide)
        spec = json.loads(guide.read_text(encoding="utf8"))
        prefix = spec["training_frames"]
        if (
            record["version"] != self.version
            or not sequence.startswith(self.sequence_prefix)
            or record["sequence"] != sequence
            or spec["sequence"] != sequence
            or spec["mode"] != "calibrated"
            or list(cameras) != spec["cameras"]
            or list(frames) != list(range(prefix, spec["frames"]))
            or record["guide_sha256"] != digest(guide)
            or record["network_sha256"] != digest(weights)
        ):
            raise ValueError("Expected a matching calibrated guide and frozen network")
        check_schedule(prefix, record["atlas"], record["calibration"])
        end = record["shape_frames"]
        if (
            type(end) is not int
            or end < 48
            or end > min(record["atlas"] + record["calibration"])
            or set(record["training_masks"])
            != {
                f"{t}_{c}"
                for t in np.linspace(0, end - 1, 48, dtype=int)
                for c in cameras
            }
            or set(record["training_images"])
            != {
                f"{t}_{c}"
                for t in record["atlas"] + record["calibration"]
                for c in cameras
            }
        ):
            raise ValueError("Unexpected silhouette or training image frame ID")
        check_donors(record, spec)
        check_ray_texture(record, spec)
        self.coeff = record["coefficients"]
        self.views = record["views"]
        if (
            set(self.coeff) != {str(c) for c in cameras}
            or any(
                type(v) not in (int, float) or not 0 <= v <= 1
                for v in self.coeff.values()
            )
            or set(self.views) != {f"{t}_{c}.npz" for t in frames for c in cameras}
        ):
            raise ValueError("Missing views or invalid camera weights")
        self.h, self.w = spec["height"], spec["width"]
        self.protocol = dict(
            composition="pose_guided_matte_with_training_texture_before_camera_exposure",
            surface_color_sha256=digest(path),
            surface_color_coefficients=self.coeff,
            texture_frames=record["atlas"],
            calibration_frames=record["calibration"],
        )

        if "ray_texture" in record:
            self.protocol["ray_texture"] = record["ray_texture"]
        if "training_donors" in record:
            self.protocol["training_donors"] = record["training_donors"]

    def field(self, image, frame, cam):
        key = f"{frame}_{cam}.npz"
        path = self.folder / key
        if image.shape != (1, 3, self.h, self.w):
            raise ValueError("Expected one full-resolution image")
        if key not in self.views or digest(path) != self.views[key]:
            raise ValueError("Missing or mismatched surface color for pose and camera")
        with np.load(path, allow_pickle=False) as pack:
            field = pack["field"]
        return field

    def __call__(self, image, frame, cam):
        return blend_field(image, self.field(image, frame, cam), self.coeff[str(cam)])


def field_tensor(image, field):
    h, w = image.shape[-2:]
    if (
        field.shape != ((h + 3) // 4, (w + 3) // 4, 4)
        or field.dtype != np.float32
        or not np.isfinite(field).all()
        or field[:, :, 3].min() < 0
        or field[:, :, 3].max() > 1
    ):
        raise ValueError("Invalid surface color or probability map")
    return torch.as_tensor(field, device=image.device, dtype=image.dtype).permute(
        2, 0, 1
    )[None]


def blend_field(image, field, k):
    h, w = image.shape[-2:]
    field = field_tensor(image, field)
    enlarged = F.interpolate(
        field, scale_factor=4.0, mode="bilinear", align_corners=False
    )[..., :h, :w]
    prob = enlarged[:, 3:]
    color = enlarged[:, :3] * (1.6 * prob / (1.0 + 0.6 * prob))
    return image * (1.0 - k) + color * k
