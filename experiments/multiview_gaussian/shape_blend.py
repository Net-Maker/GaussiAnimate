import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .guided_matte import digest
from .surface_color import field_tensor


def blend_shape(image, alpha, surface, occupancy, texture, hull, k, coefficients):
    s, c = coefficients
    if not (0 <= k <= 1 and 0 <= s and 0 <= c and s + c <= 1.0 + 1.0e-10):
        raise ValueError("Expected a convex blend")
    if (
        image.shape != surface.shape
        or texture.shape != image.shape
        or image.shape[:2] != (1, 3)
        or alpha.shape != image[:, :1].shape
        or hull.shape != alpha.shape
        or occupancy.shape != alpha.shape
    ):
        raise ValueError("Expected two matching RGB and occupancy estimates")
    original = image * (1.0 - k) + surface * k
    a = alpha * (1.0 - k) + occupancy * k
    adjusted = hull * original / a.clamp_min(0.07)
    return original + (adjusted - original) * s + (hull * texture - original) * c


def _valid_hash(s):
    return (
        isinstance(s, str) and len(s) == 64 and all(v in "0123456789abcdef" for v in s)
    )


class ShapeBlend:
    def __init__(self, folder, color, sequence, cameras, split):
        self.path = Path(folder)
        manifest = self.path / "manifest.json"
        spec = json.loads(manifest.read_text())
        cache = Path(color) / "manifest.json"
        meta = json.loads(cache.read_text())
        cal = meta["calibration"]
        if (
            spec.get("method") != "pose_hull_mix_v1"
            or spec.get("case") != sequence
            or meta["sequence"] != sequence
            or not sequence.startswith("actorshq_")
            or "ray_texture" not in meta
            or spec.get("parent") != digest(cache)
            or spec.get("cameras") != list(cameras)
            or spec.get("training_frames") != split
            or spec.get("shape_frames") != meta["shape_frames"]
            or spec.get("calibration") != cal
            or spec.get("motion") != meta["ray_texture"]["motion"]
            or len(cal) != 8
            or cal != sorted(set(cal))
            or any(
                type(t) is not int or not meta["shape_frames"] <= t < split for t in cal
            )
            or set(cal) & set(meta["atlas"])
            or spec.get("training_masks") != meta["training_masks"]
            or spec.get("training_images")
            != {
                f"{t}_{k}": meta["training_images"][f"{t}_{k}"]
                for t in cal
                for k in cameras
            }
            or not _valid_hash(spec.get("fit"))
        ):
            raise ValueError(
                "Expected a matching training calibration and surface cache"
            )
        self.views = spec.get("views")
        stats = spec.get("weights")
        if (
            not isinstance(stats, dict)
            or set(stats) != {str(c) for c in cameras}
            or not isinstance(self.views, dict)
            or set(self.views) != set(meta["views"])
            or not all(map(_valid_hash, self.views.values()))
        ):
            raise ValueError("Missing camera weights or hull views")
        for v in stats.values():
            if (
                not isinstance(v, list)
                or len(v) != 2
                or any(type(t) not in (int, float) or not 0 <= t <= 1 for t in v)
                or sum(v) > 1.0 + 1.0e-10
            ):
                raise ValueError("Invalid mixture weights")
        self.weights = stats
        self.coefficients = meta["coefficients"]
        self.protocol = dict(
            composition="calibrated_multiview_hull_before_exposure",
            shape_blend_sha256=digest(manifest),
            shape_weights=stats,
            shape_fit=spec["fit"],
        )

    def __call__(self, image, alpha, field, frame, cam):
        name = f"{frame}_{cam}.npz"
        path = self.path / name
        if name not in self.views or digest(path) != self.views[name]:
            raise ValueError("Missing or mismatched hull prediction")
        with np.load(path, allow_pickle=False) as z:
            p = z["prob"]
        if (
            p.dtype != np.float32
            or p.shape != field.shape[:2]
            or not np.isfinite(p).all()
            or p.min() < 0
            or p.max() > 1
        ):
            raise ValueError("Invalid hull probability")
        src = field_tensor(image, field)
        pose = torch.as_tensor(p, device=image.device, dtype=image.dtype)[None, None]
        h, w = image.shape[-2:]

        def enlarge(t):
            return F.interpolate(
                t, scale_factor=4.0, mode="bilinear", align_corners=False
            )[..., :h, :w]

        full = enlarge(src)
        b = enlarge(torch.cat((src[:, :3], pose), dim=1))

        def odds(p):
            return 1.6 * p / (1.0 + 0.6 * p)

        q = odds(full[:, 3:4])
        return blend_shape(
            image,
            alpha,
            full[:, :3] * q,
            q,
            b[:, :3],
            odds(b[:, 3:4]),
            self.coefficients[str(cam)],
            self.weights[str(cam)],
        )
