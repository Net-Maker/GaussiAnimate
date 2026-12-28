import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _block(cin, width, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, width, 3, stride=stride, padding=1),
        nn.SiLU(),
        nn.Conv2d(width, width, 3, padding=1),
        nn.SiLU(),
    )


def _up(x, y):
    return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)[
        ..., : y.shape[-2], : y.shape[-1]
    ]


class GuidedMatte(nn.Module):
    def __init__(self, calibrated=True):
        super().__init__()
        self.calibrated = calibrated
        self.fine = _block(20 if calibrated else 16, 40)
        self.middle = _block(40, 56, 2)
        self.coarse = _block(56, 80, 2)
        self.up_mid = _block(136, 56)
        self.up_fine = _block(96, 40)
        self.logits = nn.Conv2d(40, 6, 1)
        nn.init.zeros_(self.logits.weight)
        with torch.no_grad():
            self.logits.bias.copy_(torch.tensor([0.0, 0.0, -1.0, -2.0, -3.0, 0.0]))

    def forward(self, first, second, guide, aux=False):
        if first.shape != second.shape or first.ndim != 4 or first.shape[1] != 4:
            raise ValueError("Expected equal premultiplied [B,4,H,W] inputs")
        h, w = first.shape[-2:]
        if guide.shape != (
            len(first),
            8 if self.calibrated else 4,
            (h + 3) // 4,
            (w + 3) // 4,
        ):
            raise ValueError("Pose guide must cover the same image on the 4-pixel grid")
        a, b = first[:, 3:4], second[:, 3:4]
        both = torch.cat(
            (
                first,
                second,
                a * a,
                b * b,
                a * b,
                (first[:, :3] - second[:, :3]).abs().mean(1, keepdim=True),
            ),
            1,
        )
        low = F.avg_pool2d(F.pad(both, (0, -w % 4, 0, -h % 4)), 4, 4)
        x = self.fine(torch.cat((low, guide), 1))
        y = self.middle(x)
        z = self.coarse(y)
        mid = self.up_mid(torch.cat((y, _up(z, y)), 1))
        head = self.logits(self.up_fine(torch.cat((x, _up(mid, x)), 1)))
        weights = head[:, :5].softmax(dim=1)
        logits = head[:, 5:6]
        if self.calibrated:
            fixed = torch.zeros_like(weights)
            fixed[:, :2] = 0.5
            weights = (2.0 * weights + fixed) / 3.0
            logits = logits + 1.6 * (guide[:, 4:5] - 0.5)
        avg = (low[:, :4] + low[:, 4:8]) * 0.5
        numer = 0.0
        denom = 0.0
        for i, radius in enumerate((0, 2, 7)):
            pooled = avg if not radius else F.avg_pool2d(avg, 2 * radius + 1, 1, radius)
            numer = numer + weights[:, i + 2 : i + 3] * pooled[:, :3]
            denom = denom + weights[:, i + 2 : i + 3] * pooled[:, 3:4]
        coarse = torch.cat((weights[:, :2], numer, denom, logits), 1)
        fine = F.interpolate(
            coarse, scale_factor=4.0, mode="bilinear", align_corners=False
        )[..., :h, :w]
        rgb = first[:, :3] * fine[:, :1] + second[:, :3] * fine[:, 1:2] + fine[:, 2:5]
        support = a * fine[:, :1] + b * fine[:, 1:2] + fine[:, 5:6]
        matte = fine[:, 6:7] + 4.0 * ((a + b) * 0.5 - 0.5)
        image = torch.sigmoid(matte) * (rgb / support.clamp_min(0.07))
        return (image, matte) if aux else image


def load_matte(path, device="cpu", calibrated=True):
    model = GuidedMatte(calibrated)
    state = model.state_dict()
    with np.load(path, allow_pickle=False) as weights:
        if set(weights.files) != set(state) or len(weights.files) != len(state):
            raise ValueError("Unexpected model keys")
        for key, ref in state.items():
            value = weights[key]
            if (
                value.shape != tuple(ref.shape)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid parameter {key}")
            state[key] = torch.from_numpy(value)
    model.load_state_dict(state)
    return model.to(device).eval()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PoseRenderer:
    def __init__(
        self,
        folder,
        weight_path,
        sequence,
        local_prediction_dir,
        camera_path,
        frames,
        cameras,
        device="cuda",
        surface_color_dir=None,
        dna_support_dir=None,
        shape_blend_dir=None,
    ):
        self.root = Path(folder)
        manifest = self.root / "manifest.json"
        meta = json.loads(manifest.read_text(encoding="utf8"))
        local = json.loads(
            (Path(local_prediction_dir) / "metadata.json").read_text(encoding="utf8")
        )
        if not frames or list(frames) != list(
            range(meta["training_frames"], meta["frames"])
        ):
            raise ValueError("Guide does not cover the held frame range")
        if (
            meta["sequence"] != sequence
            or local["case"] != sequence
            or meta["mode"] not in ("surface", "calibrated")
            or meta["camera_sha256"] != digest(camera_path)
            or meta["motion_sha256"] != local["motion_sha256"]
            or meta["cameras"] != list(cameras)
            or meta["training_frames"] != local["training_frames"]
            or meta["frames"] != local["frames"]
        ):
            raise ValueError("Expected the same motion, cameras, split and sequence")
        self.calibrated = meta["mode"] == "calibrated"
        expected = {f"{t}_{c}.npz" for t in frames for c in cameras}
        if set(meta["views"]) != expected:
            raise ValueError("Incomplete pose guide")
        prefix = meta["training_frames"]
        keys = set(meta["training_masks"])
        desired = (
            {
                f"{t}_{c}"
                for t in np.linspace(0, prefix - 1, min(prefix, 48), dtype=int)
                for c in cameras
            }
            if self.calibrated
            else set()
        )
        if keys != desired:
            raise ValueError("Calibration must use only the training prefix")
        self.shape = (
            (meta["height"] + 3) // 4,
            (meta["width"] + 3) // 4,
            8 if self.calibrated else 4,
        )
        self.views = meta["views"]
        self.model = load_matte(weight_path, device, self.calibrated)
        self.protocol = dict(
            composition="pose_guided_matte_before_camera_exposure",
            guide_mode=meta["mode"],
            guide_sha256=digest(manifest),
            guide_weights_sha256=digest(weight_path),
            training_mask_views=len(keys),
        )

        self.dna_support = None
        if dna_support_dir is not None:
            if (
                surface_color_dir is not None
                or local.get("dataset") != "dna_rendering"
                or local.get("pivot_training_frames") != prefix
            ):
                raise ValueError("Expected one registered DNA training prefix")
            from .dna_view_support import DnaSupport

            self.dna_support = DnaSupport(
                dna_support_dir, manifest, weight_path, sequence, frames, cameras, device
            )
            self.protocol.update(self.dna_support.protocol)
        self.color = None
        if surface_color_dir is not None:
            from .surface_color import SurfaceColor
            self.color = SurfaceColor(surface_color_dir, manifest, weight_path, sequence, frames, cameras)
            self.protocol.update(self.color.protocol)
        self.shape_blend = None
        if shape_blend_dir is not None:
            from .shape_blend import ShapeBlend

            if self.color is None or "ray_texture" not in self.color.protocol:
                raise ValueError("Shape blend requires calibrated ActorsHQ ray colors")
            self.shape_blend = ShapeBlend(
                shape_blend_dir, surface_color_dir, sequence, cameras, prefix
            )
            self.protocol.update(self.shape_blend.protocol)

    def __call__(self, frame, camera_id, raster, *args):
        from .coverage_fusion import render_fused

        name = f"{frame}_{camera_id}.npz"
        path = self.root / name
        if name not in self.views or digest(path) != self.views[name]:
            raise ValueError("Unexpected pose guide contents or frame ID")
        with np.load(path, allow_pickle=False) as cache:
            mat = cache["guide"]
        if mat.dtype != np.uint8 or mat.shape != self.shape:
            raise ValueError("Invalid guide dimensions or dtype")

        def combine(first, second):
            cue = (
                torch.as_tensor(mat, device=first.device, dtype=first.dtype).permute(
                    2, 0, 1
                )[None]
                / 255.0
            )
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                if self.dna_support is not None:
                    image, logits = self.model(first, second, cue, aux=True)
                    return self.dna_support(
                        image, logits.sigmoid(), first, second, cue, frame, camera_id
                    )
                if self.shape_blend is not None:
                    image, logits = self.model(first, second, cue, aux=True)
                    field = self.color.field(image, frame, camera_id)
                    return self.shape_blend(image, logits.sigmoid(), field, frame, camera_id)
                image = self.model(first, second, cue)
                if self.color is not None:
                    image = self.color(image, frame, camera_id)
                return image

        return render_fused(combine, raster, *args)
