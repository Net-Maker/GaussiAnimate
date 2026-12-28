from pathlib import Path
import ctypes
import cv2
import numpy as np
from scipy.spatial import cKDTree
from .fit_surface_color import Outline
from .surface_color import donor_frames

_arrays = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def projector(library):
    fn = ctypes.CDLL(str(Path(library).resolve(strict=True))).projected
    fn.argtypes = [ctypes.c_int] * 4 + [_arrays] * 5
    fn.restype = None
    return fn


def axes(weights, fk):
    r = (weights @ fk[:22, :3, :3].reshape(22, 9)).reshape(-1, 3, 3)
    u, _, vt = np.linalg.svd(r)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    return np.ascontiguousarray(u @ vt, dtype="f")


class CloudSet:
    def __init__(self, xyz, verts, rot, size, opacity):
        b, n, d = xyz.shape
        size, opacity = np.asarray(size), np.asarray(opacity)
        if not (
            d == 3
            and 0 < b <= 8
            and 0 < n < 2**31
            and b == len(verts) == len(rot)
            and size.shape in [(n, 1), (n, 3)]
            and opacity.shape in [(n,), (n, 1)]
            and np.isfinite(xyz).all()
            and np.isfinite(size).all()
            and (size > 0).all()
            and np.isfinite(opacity).all()
            and np.min(opacity) >= 0
            and np.max(opacity) <= 1
        ):
            raise ValueError("Invalid training cloud")
        self.scale = np.ascontiguousarray(np.mean(np.square(size), axis=1), dtype="f")
        if not np.isfinite(self.scale).all():
            raise ValueError("Scale overflow")
        self.weight = np.zeros((b, n), "f")
        self.anchor = np.empty((b, n), np.int32)
        self.offset = np.empty((b, n, 3), "f")
        for s, (x, v, r) in enumerate(zip(xyz, verts, rot)):
            ds, i = cKDTree(v).query(x)
            self.anchor[s] = i
            self.offset[s] = np.einsum("ni,nij->nj", x - v[i], r[i])
            self.weight[s] = opacity.ravel() / (1.0 + (ds / 0.18) ** 6)

    def transport(self, v, r):
        anchor = self.anchor
        out = np.empty_like(self.offset)
        for j, ix in enumerate(anchor):
            out[j] = v[ix] + np.einsum("nij,nj->ni", r[ix], self.offset[j])
        return out

    def cover(self, xyz, k, e, h, w, project):
        if not (
            xyz.shape == self.offset.shape
            and k.shape == (3, 3)
            and e.shape in [(3, 4), (4, 4)]
            and type(h) is int
            and type(w) is int
            and 0 < h < 8192
            and 0 < w < 8192
            and k[0, 0] > 0
            and k[1, 1] > 0
            and np.isfinite(k).all()
            and np.isfinite(e).all()
            and np.isfinite(xyz).all()
        ):
            raise ValueError("Invalid projected cloud or camera")
        p = np.float32(k) @ np.float32(e[:3])
        p[:2] = 0.25 * p[:2] - 0.375 * p[2]
        camera = np.ascontiguousarray(np.append(p, k[0, 0] * k[1, 1] / 16.0), dtype="f")
        b, n = self.weight.shape
        if (
            self.scale.shape != (n,)
            or xyz.shape != (b, n, 3)
            or camera.shape != (13,)
            or not np.isfinite(camera).all()
        ):
            raise ValueError("Bad projection buffer size or intrinsics")
        data = np.empty((b, h, w), "f")
        project(
            b,
            n,
            h,
            w,
            camera,
            np.ascontiguousarray(xyz, dtype="f"),
            self.scale,
            self.weight,
            data,
        )
        return data


class DonorOutline(Outline):
    def attach(self, ids, xyz, size, opacity, library):
        if (
            list(ids) != donor_frames(self.start)
            or any(type(i) is not int for i in ids)
            or len(xyz) != len(ids)
        ):
            raise ValueError("Require the predefined training pose donors")
        self.project = projector(library)
        rot = [axes(self.weights, self.fk[t]) for t in ids]
        self.clouds = CloudSet(xyz, self.v[list(ids)], rot, size, opacity)
        self.cached_t = None
        return self

    def cue(self, t, cam):
        if not 0 <= t < self.n or cam not in self.cams:
            raise ValueError("Pose or camera outside this sequence")
        if self.cached_t != t:
            self.pos = self.clouds.transport(self.v[t], axes(self.weights, self.fk[t]))
            self.cached_t = t
        data = self.clouds.cover(
            self.pos,
            np.float32(self.meta["k"][t][cam]),
            np.float32(self.meta["w2c"][t][cam]),
            self.h,
            self.w,
            self.project,
        )
        return data

    def sample(self, t, cam, rng=None):
        sil, y, x, v = super().sample(t, cam, rng)
        if v is None:
            return sil, y, x, v
        fields = self.cue(t, cam)
        avg = fields.mean(0)
        values = fields[:, y, x]
        feat = [
            avg,
            cv2.blur(avg, (3, 3)),
            cv2.blur(avg, (9, 9)),
            cv2.blur(avg, (21, 21)),
        ]
        extra = [z[y, x] for z in feat] + [values.std(0), values.max(0), values.min(0)]
        return sil, y, x, np.ascontiguousarray(np.column_stack([v, *extra]), dtype="f")
