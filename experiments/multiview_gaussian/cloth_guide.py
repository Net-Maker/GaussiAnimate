import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def signed_distance(mask):
    if not mask.any():
        return np.full(mask.shape, -64.0, dtype=np.float32)
    if mask.all():
        return np.full(mask.shape, 64.0, dtype=np.float32)
    return (
        cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    ).clip(-64.0, 64.0)


def projection(mesh, faces, k, e, h, w):
    proj = (mesh @ e[:3, :3].T + e[:3, 3]) @ k.T
    xy = (proj[:, :2] / np.maximum(0.1, proj[:, 2:3]) + 0.5) * 0.25 - 0.5
    tris = np.rint(xy[faces]).astype("i")
    good = (
        (proj[faces, 2].min(1) >= 1.0)
        & (tris[:, :, 0].max(1) >= 0)
        & (tris[:, :, 0].min(1) < w)
        & (tris[:, :, 1].max(1) >= 0)
        & (tris[:, :, 1].min(1) < h)
    )
    filled = np.zeros((h, w), np.uint8)
    for tri in tris[good]:
        cv2.fillConvexPoly(filled, tri, 1)
    return xy, filled


def estimate_guide(
    mesh, faces, weights, fk, meta, split, camera, query, fetch_training_mask
):
    times = list(query)
    if not (1 <= split < len(mesh) == len(fk)) or any(
        t < split or t >= len(mesh) for t in times
    ):
        raise ValueError("Invalid training/query split")
    if len(times) != len(set(times)) or not times:
        raise ValueError("Expected unique nonempty query frames")
    height, width = meta["h"], meta["w"]
    h, w = (height + 3) // 4, (width + 3) // 4
    src = np.unique(np.linspace(0, split - 1, min(split, 48), dtype=int))

    def frame(t):
        return projection(
            mesh[t],
            faces,
            np.float32(meta["k"][t][camera]),
            np.float32(meta["w2c"][t][camera]),
            h,
            w,
        )

    changes, confidence = [], []
    for t in src:
        p, sil = frame(t)
        observed = fetch_training_mask(int(t), camera)
        if observed.shape != (height, width):
            raise ValueError("Camera/mask shape mismatch")
        binary = np.zeros((h * 4, w * 4), np.uint8)
        binary[:height, :width] = observed != 0
        mask = cv2.resize(binary, (w, h), interpolation=cv2.INTER_AREA)
        x, y = np.rint(p).astype(int).T
        visible = (
            (x > 1)
            & (x < w - 2)
            & (y > 1)
            & (y < h - 2)
            & (mask.sum() > 30)
            & (sil.sum() > 30)
        )
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        d = signed_distance(sil)[y, x]
        changes.append((signed_distance(mask)[y, x] - d).clip(-15.0, 18.0))
        confidence.append(np.exp(-0.1 * d * d) * visible)
    residual = np.stack(changes)
    weight = np.stack(confidence)
    for t in times:
        p, sil = frame(t)
        d = signed_distance(sil)
        offset = np.zeros_like(d)
        trust = np.zeros_like(d)
        if sil.sum() > 10 and not sil.all():
            r = np.einsum("sjkl,jkl->sj", fk[src, :22, :3, :3], fk[t, :22, :3, :3])
            votes = (np.exp(2 * (r - 3)) @ weights.T) * weight
            mass = votes.sum(0)
            bias = (votes * residual).sum(0) / (mass + 0.8)
            by, bx = np.where((d > 0) & (d <= 1.1))
            distance, idx = cKDTree(p).query(np.stack([bx, by], 1), k=8)
            neighbors = np.exp(-0.15 * distance**2).astype("f")
            neighbors /= neighbors.sum(1, keepdims=True) + 0.2
            offset[by, bx] = (bias[idx] * neighbors).sum(1)
            trust[by, bx] = (mass[idx] / (mass[idx] + 0.8) * neighbors).sum(1)
            ry, rx = distance_transform_edt(
                np.abs(d - 1.0) > 0.15, return_distances=False, return_indices=True
            )
            offset = cv2.GaussianBlur(offset[ry, rx], (9, 9), 2)
            trust = cv2.GaussianBlur(trust[ry, rx], (9, 9), 2)
        dist = d + offset
        guide = np.stack(
            (
                0.5 + dist / 6.0,
                0.5 + dist / 32.0,
                0.5 + d / 24.0,
                trust * np.maximum(0.0, 1.0 - abs(dist) / 20.0),
            ),
            -1,
        )
        yield t, np.rint(255 * np.clip(guide, 0.0, 1.0)).astype(np.uint8)
