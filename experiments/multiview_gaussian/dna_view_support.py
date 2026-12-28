import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .guided_matte import digest
from .surface_color import SurfaceColor, field_tensor


class SupportNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(25, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=4, dilation=4),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, coeff):
        k = coeff.expand_as(features[:, :1])
        residual = self.net(torch.cat((features, k), dim=1))
        return 4.0 * torch.tanh(residual / 4.0)


def mix_support(image, alpha, field, k, logits):
    prob = field[:, 3:4]
    occ = (1.6 * prob / (1.0 + 0.6 * prob)).clamp(0, 1)
    a, b = logits.exp().chunk(2, dim=1)
    left = (1.0 - k) * alpha
    right = k * occ
    background = (1.0 - left - right).clamp_min(0.0)
    fg = left * a + right * b
    total = fg + background
    rgb = (1.0 - k) * image * a + field[:, :3] * (right * b)
    return rgb / total, fg / total


def features_for_support(image, alpha, first, second, field, guide):
    h, w = image.shape[-2:]
    data = torch.cat((image, alpha, first, second), dim=1)
    small = F.avg_pool2d(F.pad(data, (0, -w % 4, 0, -h % 4)), 4, 4)
    return torch.cat((small, field, guide), dim=1)


def render_support(net, image, alpha, first, second, field, guide, k):
    h, w = image.shape[-2:]
    low = features_for_support(image, alpha, first, second, field, guide)
    log_weight = net(low, image.new_full((1, 1, 1, 1), k))
    full = F.interpolate(
        torch.cat((field, log_weight), dim=1),
        scale_factor=4.0,
        mode="bilinear",
        align_corners=False,
    )[..., :h, :w]
    return mix_support(image, alpha, full[:, :4], k, full[:, 4:])[0]


class DnaSupport(SurfaceColor):
    version = 2
    sequence_prefix = "dna_"

    def __init__(self, folder, guide, weights, sequence, frames, cameras, device):
        super().__init__(folder, guide, weights, sequence, frames, cameras)
        spec = json.loads((self.folder / "manifest.json").read_text(encoding="utf8"))
        start = spec["shape_frames"]
        path = self.folder / "support.npz"
        if (
            cameras is None
            or list(cameras) != [0, 12, 24, 36]
            or spec["atlas"] != list(range(start, start + 16, 2))
            or spec["calibration"] != list(range(start + 1, start + 16, 2))
            or spec["support_sha256"] != digest(path)
        ):
            raise ValueError("Invalid DNA appearance calibration or weights")
        net = SupportNet()
        state = net.state_dict()
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(state):
                raise ValueError("Unexpected support parameters")
            for key, tensor in state.items():
                a = data[key]
                if (
                    a.dtype != np.float32
                    or a.shape != tuple(tensor.shape)
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(f"Invalid support parameter {key}")
                state[key] = torch.from_numpy(a)
        net.load_state_dict(state)
        self.net = net.to(device).eval()
        self.protocol.update(
            composition="native_dna_training_support_before_camera_exposure",
            support_sha256=spec["support_sha256"],
            shape_frames=start,
        )

    def __call__(self, image, alpha, first, second, cue, frame, cam):
        field = field_tensor(image, self.field(image, frame, cam))
        return render_support(
            self.net, image, alpha, first, second, field, cue, self.coeff[str(cam)]
        )
