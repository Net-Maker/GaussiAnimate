import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class _Context(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.spatial = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.mix = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return x + self.mix(F.silu(self.spatial(x))) * 0.5


def _enlarge(x, h, w):
    return F.interpolate(x, scale_factor=4.0, mode="bilinear", align_corners=False)[..., :h, :w]


class CoverageFusion(nn.Module):
    def __init__(self):
        super().__init__()
        width = 32
        self.features = nn.Sequential(
            nn.Conv2d(12, width, 3, padding=1),
            *[_Context(width, d) for d in (1, 2, 4, 8, 2, 1)],
            nn.SiLU(),
        )
        self.head = nn.Conv2d(width, 6, 1)
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([0., 0., -3., -3., -3., -2.]))

    def forward(self, first, second):
        if first.ndim != 4 or first.shape[1] != 4 or first.shape != second.shape:
            raise ValueError("Expected matching [batch,4,height,width] premultiplied inputs")
        h, w = first.shape[-2:]
        a, b = first[:, 3:4], second[:, 3:4]
        pair = torch.cat((first, second, a * a, b * b, a * b,
                          (first[:, :3] - second[:, :3]).abs().mean(1, keepdim=True)), 1)
        low = F.avg_pool2d(F.pad(pair, (0, -w % 4, 0, -h % 4)), 4, 4)
        weights = self.head(self.features(low)).softmax(dim=1)
        avg = (low[:, :4] + low[:, 4:8]) * 0.5
        fill = 0.0
        for i, radius in enumerate((0, 2, 7)):
            pooled = avg if radius == 0 else F.avg_pool2d(avg, 2 * radius + 1, 1, radius)
            fill = fill + weights[:, i + 2:i + 3] * (
                pooled[:, :3] / pooled[:, 3:4].clamp_min(0.12)
            )
        local = _enlarge(torch.cat((weights[:, :2], fill), 1), h, w)
        return first[:, :3] * local[:, :1] + second[:, :3] * local[:, 1:2] + local[:, 2:]


def load_fusion(path, device="cpu"):
    model = CoverageFusion()
    state = model.state_dict()
    with np.load(path, allow_pickle=False) as weights:
        if set(weights.files) != set(state) or len(weights.files) != len(state):
            raise ValueError("Unexpected coverage model keys")
        for key, ref in state.items():
            value = weights[key]
            if (value.shape != tuple(ref.shape) or value.dtype != np.float32
                    or not np.isfinite(value).all()):
                raise ValueError(f"Invalid coverage parameter {key}")
            state[key] = torch.from_numpy(value)
    model.load_state_dict(state)
    return model.to(device).eval()


def weight_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def render_fused(model, raster, xyz, local_xyz, rgb, rot, scale, opacity,
                 cam, cam_m=None, cam_c=None, cam_id=0):
    if xyz.shape != local_xyz.shape:
        raise ValueError("Fusion requires matching point sets")
    white = torch.ones_like(rgb) if torch.is_tensor(rgb) else np.ones_like(rgb)

    def rgba(x):
        image = raster(x, rgb, rot, scale, opacity, cam)
        alpha = raster(x, white, rot, scale, opacity, cam)[:1]
        return torch.cat((image, alpha), dim=0).unsqueeze(0)

    image = model(rgba(xyz), rgba(local_xyz))[0]
    if cam_m is not None and cam_c is not None:
        gain = torch.as_tensor(cam_m[cam_id], device=image.device, dtype=image.dtype)
        bias = torch.as_tensor(cam_c[cam_id], device=image.device, dtype=image.dtype)
        image = image * gain.exp()[:, None, None] + bias[:, None, None]
    return image.clamp(0, 1)
