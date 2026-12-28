import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
from .fit_surface_color import Outline


def axes(weights, fk):
    r = (weights @ fk[:22, :3, :3].reshape(22, 9)).reshape(-1, 3, 3)
    u, _, vt = np.linalg.svd(r)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    return np.ascontiguousarray(u @ vt, dtype="f")


def lattice(rest):
    step = 0.014
    q = np.rint(rest / step).astype("i")
    lo = q.min(0) - 13
    pad = np.ones(tuple(q.max(0) - lo + 14), "B")
    pad[tuple((q - lo).T)] = 0
    d = distance_transform_edt(pad)
    coords = np.column_stack(np.where(d <= 0.15 / step + 1.0))
    xyz = ((coords + lo) * step).astype("f")
    ds, anchor = cKDTree(rest).query(xyz)
    ok = ds <= 0.15
    return anchor[ok].astype("i"), xyz[ok] - rest[anchor[ok]]


def move(v, rot, anchor, offset):
    return v[anchor] + np.einsum("nij,nj->ni", rot[anchor], offset)


def project(pos, intr, extr):
    proj = intr @ extr[:3]
    cam = pos @ proj[:, :3].T + proj[:, 3]
    pix = (cam[:, :2] / np.maximum(cam[:, 2:], 0.1)) * 0.25 - 0.375
    return pix, cam[:, 2]


def intersect(views, n):
    support = np.ones(n, dtype="f")
    seen = np.zeros(n, dtype=bool)
    for p, z, img in views:
        h, w = img.shape
        live = (
            (p[:, 0] >= 0)
            & (p[:, 1] >= 0)
            & (p[:, 0] <= w - 1)
            & (p[:, 1] <= h - 1)
            & (z > 0.1)
        )
        ix = np.flatnonzero(live)
        if not len(ix):
            continue
        xy = np.ascontiguousarray(p[ix], dtype="f")
        rows = (-len(ix)) % 128
        pts = np.pad(xy, ((0, rows), (0, 0))).reshape(-1, 128, 2)
        if pts.shape[0] >= 32767:
            raise ValueError("Oversized body lattice")
        values = cv2.remap(
            img, pts, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).ravel()[: len(ix)]
        support[ix] = np.minimum(support[ix], values)
        seen[ix] = True
    support[~seen] = 0.0
    return support, seen


def held_mean(sums, counts, excluded):
    ids = [i for i in range(len(sums)) if i != excluded]
    den = np.sum(counts[ids], axis=0)
    return (np.sum(sums[ids], axis=0) + 0.5) / (den + 1.0)


def features(p, z, confidence, h, w, y, x):
    ij = np.rint(p).astype("i")
    live = (
        (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < w) & (ij[:, 1] < h) & (z > 0.1)
    )
    ix = ij[live, 0] + w * ij[live, 1]
    v = confidence[live]

    def blur(val):
        data = np.bincount(ix, weights=val, minlength=h * w).reshape(h, w).astype("f")
        return cv2.GaussianBlur(data, (7, 7), 1.25)

    peak = np.zeros(h * w, "f")
    np.maximum.at(peak, ix, v)
    peak = peak.reshape(h, w)
    top = cv2.dilate(peak, np.ones((3, 3), "B"))
    count = blur(np.ones_like(v))
    agree = blur(v)
    solid = blur(v**8)
    dense = blur(v**32)
    fields = [
        peak,
        top,
        cv2.blur(top, (5, 5)),
        count,
        agree,
        agree / (count + 0.01),
        solid,
        dense,
        cv2.blur(dense, (7, 7)),
    ]
    return np.column_stack([t[y, x] for t in fields])


class Volume:
    def fuse(self):
        self.anchor, self.offset = lattice(self.rest)
        self.by_fold = {}
        support = np.zeros((4, len(self.anchor)), "f")
        count = np.zeros_like(support)
        self._time = None
        for b, chunk in enumerate(
            np.split(np.linspace(0, self.start - 1, 48, dtype=int), 4)
        ):
            for t in chunk:
                self.by_fold[int(t)] = b
                pts = self.positions(t)

                def evidence():
                    for k in self.cams:
                        uv, z = self.pixels(pts, t, k)
                        yield uv, z, self.mask(t, k)

                wt, seen = intersect(evidence(), len(pts))
                support[b] += wt
                count[b] += seen
        self.consensus = {k: held_mean(support, count, k) for k in [-1, 0, 1, 2, 3]}
        self._time = None
        return self

    def positions(self, t):
        if t != self._time:
            self._xyz = move(
                self.v[t], axes(self.weights, self.fk[t]), self.anchor, self.offset
            )
            self._time = t
        return self._xyz

    def pixels(self, pos, t, cam):
        return project(
            pos,
            np.float32(self.meta["k"][t][cam]),
            np.float32(self.meta["w2c"][t][cam]),
        )

    def sample(self, t, cam, rng=None):
        sil, y, x, v = super().sample(t, cam, rng)
        if v is None:
            return sil, y, x, v
        b = self.by_fold[int(t)] if t < self.start else -1
        pos = self.positions(t)
        p, z = self.pixels(pos, t, cam)
        more = features(p, z, self.consensus[b], self.h, self.w, y, x)
        return sil, y, x, np.ascontiguousarray(np.column_stack([v, more]), "f")


class HullOutline(Volume, Outline):
    pass
