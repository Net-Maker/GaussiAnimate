import numpy as np
import torch
from torch.nn import functional as F

from .dna_view_support import SupportNet, mix_support


def validate_bank(bank, expo, coeff, views, prefix, shape_frames):
    expected = [
        (t, camera)
        for t in range(shape_frames + 1, shape_frames + 16, 2)
        for camera in (0, 12, 24, 36)
    ]
    if not 48 <= shape_frames <= prefix - 16 or [tuple(v) for v in views] != expected:
        raise ValueError("Calibration requires ordered training frames and DNA cameras")
    if (
        bank.ndim != 4
        or bank.shape[:2] != (32, 28)
        or min(bank.shape[2:]) < 48
        or expo.shape != (32, 2, 3)
        or coeff.shape != (32,)
        or any(
            v.dtype != np.float32 or not np.isfinite(v).all()
            for v in (bank, expo, coeff)
        )
        or np.any(expo[:, 0] <= 0)
        or np.any((coeff < 0) | (coeff > 1))
        or np.any((bank[:, 27] < 0) | (bank[:, 27] > 1))
    ):
        raise ValueError("Invalid silhouette, exposure, weights or calibration data")
    if not np.all(coeff.reshape(8, 4) == coeff[:4]):
        raise ValueError("A single coefficient is required per camera")


def fit_network(bank, expo, coeff, views, prefix, shape_frames):
    validate_bank(bank, expo, coeff, views, prefix, shape_frames)
    torch.manual_seed(928)
    rng = np.random.default_rng(928)
    model = SupportNet().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    samples = []
    for v in bank:
        y, x = np.where(np.maximum(v[3], v[15]) > 0.05)
        if not len(y):
            y, x = [v.shape[1] // 2], [v.shape[2] // 2]
        samples.append((y, x))
    h, w = bank.shape[-2:]
    bank = torch.from_numpy(bank)
    expo = torch.from_numpy(expo)[:, :, :, None, None]
    coeff = torch.from_numpy(coeff)[:, None, None, None]
    size = 48
    for step in range(480):
        selection = rng.integers(len(bank), size=8)
        crops = []
        for idx in selection:
            y, x = samples[idx]
            ridx = rng.integers(len(y))
            i = min(h - size, max(0, int(y[ridx]) - int(rng.integers(12, 37))))
            j = min(w - size, max(0, int(x[ridx]) - int(rng.integers(12, 37))))
            crops.append(bank[idx, :, i : i + size, j : j + size])
        inp = torch.stack(crops).contiguous(memory_format=torch.channels_last)
        if rng.random() < 0.5:
            inp = inp.flip(-1)
        cam = expo[selection]
        k = coeff[selection]
        mask = inp[:, 27:28]
        target = inp[:, 24:27]
        optimizer.zero_grad(set_to_none=True)
        logits = model(inp[:, :24], k)
        pred, coverage = mix_support(inp[:, :3], inp[:, 3:4], inp[:, 12:16], k, logits)
        rendered = (pred * cam[:, 0] + cam[:, 1]).clamp(0, 1)

        def core(z):
            return z[:, :, 8:-8, 8:-8]

        d = core(rendered - target)
        m = core(mask)
        px = (d.square() + 0.025 * d.abs()) * (1 + 0.6 * m)
        matte = F.binary_cross_entropy(core(coverage).clamp(1e-6, 1 - 1e-6), m)
        loss = px.mean() + 0.04 * matte + 0.000025 * core(logits).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
    return model.eval()
