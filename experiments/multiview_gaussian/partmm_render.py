import numpy as np
import torch
import torch.nn.functional as F


def _box(image, radius):
    padded = F.pad(image[None], (radius,) * 4, mode="reflect")
    size = 2 * radius + 1
    horizontal = F.avg_pool2d(padded, (1, size), stride=1)
    return F.avg_pool2d(horizontal, (size, 1), stride=1)[0]


def refine_splats(rgb, alpha):
    if rgb.ndim != 3 or rgb.shape[0] != 3 or alpha.shape != rgb[:1].shape:
        raise ValueError("expected [3,H,W] premultiplied RGB and [1,H,W] coverage")
    if min(rgb.shape[-2:]) <= 8:
        raise ValueError("coverage filter needs images at least 9 pixels across")
    local = _box(torch.cat((rgb, alpha), dim=0), 3)
    mean_rgb, p = local[:3], local[3:]
    q = _box(alpha, 8)
    fill = (p - alpha).clamp(0, 1) * ((q - .25) / .5).clamp(0, 1)
    thin = (alpha - p).clamp(0, 1) * ((.5 - q) / .4).clamp(0, 1)
    color = mean_rgb / p.clamp_min(1e-4)
    fixed = rgb * (1 - thin / alpha.clamp_min(1e-4)) + fill * color
    delta = (mean_rgb - rgb).abs().mean(dim=0, keepdim=True)
    strength = .6 * ((delta - .04) / .25).clamp(0, 1)
    return fixed * (1 - strength) + mean_rgb * strength


def render_with_support(raster, xyz, rgb, rot, scale, opacity, cam,
                        cam_m=None, cam_c=None, cam_id=0):
    white = torch.ones_like(rgb) if torch.is_tensor(rgb) else np.ones_like(rgb)
    premul = raster(xyz, rgb, rot, scale, opacity, cam)
    alpha = raster(xyz, white, rot, scale, opacity, cam)[:1]
    image = refine_splats(premul, alpha)
    if cam_m is not None and cam_c is not None:
        gain = torch.as_tensor(cam_m[cam_id], device=image.device, dtype=image.dtype)
        bias = torch.as_tensor(cam_c[cam_id], device=image.device, dtype=image.dtype)
        image = image * gain.exp()[:, None, None] + bias[:, None, None]
    return image.clamp(0, 1)


def render_pair(raster, xyz, local_xyz, rgb, rot, scale, opacity, cam,
                cam_m=None, cam_c=None, cam_id=0):
    if xyz.shape != local_xyz.shape:
        raise ValueError("paired rendering requires matching point sets")
    main = raster(xyz, rgb, rot, scale, opacity, cam)
    local = raster(local_xyz, rgb, rot, scale, opacity, cam)
    image = (main + local) * .5
    if cam_m is not None and cam_c is not None:
        gain = torch.as_tensor(cam_m[cam_id], device=image.device, dtype=image.dtype)
        bias = torch.as_tensor(cam_c[cam_id], device=image.device, dtype=image.dtype)
        image = image * gain.exp()[:, None, None] + bias[:, None, None]
    return image.clamp(0, 1)
