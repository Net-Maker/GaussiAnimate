import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from .fit_surface_color import Texture


class RayTexture(Texture):
    def __init__(self, geom, atlas, split):
        if (
            not atlas
            or len(set(atlas)) != len(atlas)
            or min(atlas) < geom.start
            or max(atlas) >= split
            or split > geom.n
        ):
            raise ValueError("Atlas times must precede the query")
        self.atlas = frozenset(atlas)
        super().__init__(geom)
        self.samples = []
        self.labels = []

    def features(self, body, t, cam, use):
        good, ix = self.indices(body)
        if not good.any() or not use.any():
            return None
        anchor = np.zeros(good.shape, int)
        anchor[good] = ix
        iy, ix = distance_transform_edt(
            ~good, return_distances=False, return_indices=True
        )
        ids = anchor[iy[use], ix[use]]
        k = np.float32(self.g.meta["k"][t][cam])
        e = np.float32(self.g.meta["w2c"][t][cam])
        ref = self.g.v[t, ids] @ e[:3, :3].T + e[:3, 3]
        y, x = np.nonzero(use)
        xy = np.column_stack((x * 4 + 1.5, y * 4 + 1.5, np.ones(len(x)))).astype("f")
        ray = xy @ np.linalg.inv(k).T
        delta = ray * ref[:, 2:] - ref
        ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-7)
        transforms = (
            self.g.weights @ self.g.fk[t, :22, :3, :3].reshape(22, 9)
        ).reshape(-1, 3, 3)
        rotations = e[:3, :3] @ transforms[ids]
        offset = np.einsum("ni,nij->nj", delta, rotations)
        view = np.einsum("ni,nij->nj", ray, rotations)
        return np.concatenate(
            (self.g.rest[ids] / 0.018, offset / 0.024, view / 0.5), axis=1
        )

    def observe(self, body, t, cam, gt, seg, gain, bias):
        if t not in self.atlas or cam not in self.g.cams:
            raise ValueError("Unexpected atlas pose or camera")
        super().accumulate(body, gt, seg, cam, gain, bias)
        raw = np.zeros((body.shape[0] * 4, body.shape[1] * 4, 4), "f")
        h, w = seg.shape
        raw[:h, :w, :3] = ((gt.astype("f") / 255.0 - bias) / gain) * seg[:, :, None]
        raw[:h, :w, 3] = seg
        area = cv2.resize(
            raw, (body.shape[1], body.shape[0]), interpolation=cv2.INTER_AREA
        )
        use = area[:, :, 3] > 0.75
        q = self.features(body, t, cam, use)
        if q is not None:
            lab = area[use]
            lab[:, :3] /= lab[:, 3:4]
            lab[:, 3] = cam
            self.samples.append(q)
            self.labels.append(lab)

    def finish(self):
        super().finish()
        if not self.samples:
            raise ValueError("No valid projected training colors")
        self.index = cKDTree(np.concatenate(self.samples), leafsize=32)
        self.targets = np.concatenate(self.labels)
        self.samples.clear()
        self.labels.clear()

    def colors(self, body, t, cam, prob):
        if prob.shape != body.shape[:2] or not np.isfinite(prob).all():
            raise ValueError("Invalid pose coverage")
        old = self.frame(body, cam)
        use = prob > 0
        q = self.features(body, t, cam, use)
        if q is None:
            return old, old
        d, ix = self.index.query(q, k=min(24, len(self.targets)), eps=0.1)
        d, ix = d.reshape(len(q), -1), ix.reshape(len(q), -1)
        values = self.targets[ix]
        w = np.exp(-0.5 * (d**2 - d[:, :1] ** 2)) * (1.0 + (values[:, :, 3] == cam))
        proposal = np.einsum("ij,ijk->ik", w, values[:, :, :3]) / w.sum(
            1, keepdims=True
        )
        confidence = np.exp(-d[:, :1] ** 2 / 9.0)
        updated = old.copy()
        updated[use] += (proposal - old[use]) * confidence
        return old, updated
