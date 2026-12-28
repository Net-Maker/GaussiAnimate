import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor

from .cloth_guide import signed_distance, projection
from .surface_color import check_schedule, solve_weight
from .surface_proxy import Guide, template
from .guide_cache import file_hash


def new_model():
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=140,
        max_leaf_nodes=31,
        min_samples_leaf=80,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=928,
    )


class Outline:
    def __init__(self, motion, meta, cameras, stop, start, get_mask):
        self.n, self.start = stop, start
        self.cams = list(cameras)
        self.meta = meta
        self.guide = Guide(motion, stop, start)
        self.v = self.guide.all_vertices
        self.face = self.guide.faces
        self.weights = self.guide.weights
        self.fk = self.guide.fk
        v, b = template("actorshq")[:2]
        self.rest = (v + b @ np.float32(motion["betas"][:10])) * float(
            motion["body_scale"]
        ) - motion["rest_joints"][0]
        self.height, self.width = meta["h"], meta["w"]
        self.h, self.w = (self.height + 3) // 4, (self.width + 3) // 4
        self.get_mask = get_mask
        self.read = {}

    def mask(self, t, cam):
        if not 0 <= t < self.start:
            raise ValueError("Silhouette fit must precede texture observations")
        raw = self.get_mask(int(t), cam)
        if (
            raw.shape != (self.height, self.width)
            or raw.dtype != np.uint8
            or raw.max() > 1
        ):
            raise ValueError("Expected a binary uint8 mask")
        self.read[f"{t}_{cam}"] = hashlib.sha256(np.ascontiguousarray(raw)).hexdigest()
        m = np.zeros((self.h * 4, self.w * 4), "f")
        m[: self.height, : self.width] = raw
        return cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_AREA)

    def body(self, t, cam):
        return self.guide.frame(
            t,
            np.float32(self.meta["k"][t][cam]),
            np.float32(self.meta["w2c"][t][cam]),
            self.height,
            self.width,
        )

    def sample(self, t, cam, rng=None):
        k = np.float32(self.meta["k"][t][cam])
        e = np.float32(self.meta["w2c"][t][cam])
        tr = e[:3, :3]
        p, sil = projection(self.v[t], self.face, k, e, self.h, self.w)
        dist = signed_distance(sil)
        ys, xs = np.where(abs(dist) <= 15)
        if rng is not None and len(ys) > 900:
            i = rng.choice(len(ys), 900, replace=False)
            ys, xs = ys[i], xs[i]
        if not len(ys):
            return sil, ys, xs, None
        d = dist[ys, xs]
        yb, xb = np.where((dist > 0) & (dist <= 1.1))
        _, which = cKDTree(np.stack([xb, yb], axis=1)).query(np.stack([xs, ys], axis=1))
        edge = np.stack([xb, yb], axis=1)
        ds, ix = cKDTree(p).query(edge, k=5)
        wei = np.exp(-(ds**2 - ds[:, :1] ** 2) / 3)
        wei = wei / wei.sum(axis=1, keepdims=True)
        rel = self.rest[ix]
        vertices = self.v[t][ix]
        anchor = (wei[:, :, None] * rel).sum(1)
        world = (wei[:, :, None] * vertices).sum(1)
        local = (wei[:, :, None] * self.weights[ix]).sum(1)
        axes = tr @ ((local @ self.fk[t, :22, :3, :3].reshape(22, 9)).reshape(-1, 3, 3))
        normal = cv2.GaussianBlur(dist, (9, 9), 2.0)
        ny, nx = np.gradient(normal)
        normals = np.stack([nx[yb, xb], ny[yb, xb]], axis=1)
        nz = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(0.1, nz)
        radial = np.einsum("bij,bi->bj", axes[:, :2], normals)
        ray = axes[:, 2, :]
        pp = world @ tr.T + e[:3, 3]
        r = pp[:, 2] * 4.0 / k[0, 0]
        pelvis = self.fk[t, 0, :3, :3]
        region = np.stack(
            [cv2.blur(sil.astype("f"), (k, k))[yb, xb] for k in [9, 23, 49]], axis=1
        )
        feature = np.column_stack(
            [
                anchor,
                radial,
                ray,
                normals,
                nz,
                region,
                r,
                world[:, 1],
                np.repeat((tr @ pelvis)[None, 2, :], len(world), axis=0),
                np.full(len(edge), cam),
            ]
        )
        pix = np.column_stack(
            [d, d * r[which], xs / self.w, ys / self.h, feature[which]]
        )
        return sil, ys, xs, np.ascontiguousarray(pix, "f")

    def train(self):
        rng = np.random.default_rng(928)
        features = []
        out = []
        for t in np.linspace(0, self.start - 1, 48, dtype=int):
            for cam in self.cams:
                mask = self.mask(t, cam)
                _, y, x, v = self.sample(t, cam, rng)
                if v is not None:
                    features.append(v)
                    out.append(mask[y, x])
        if not features:
            raise ValueError("No projected contour samples")
        features = np.concatenate(features)
        out = np.concatenate(out)
        return new_model().fit(features, out)

    def predict(self, fit, t, cam):
        if not self.start <= t < self.n:
            raise ValueError("Pose outside the query range")
        sil, y, x, features = self.sample(t, cam)
        img = sil.astype("f")
        if features is not None:
            img[y, x] = np.clip(fit.predict(features), 0, 1)
        return img


class Texture:
    def __init__(self, z):
        self.g = z
        self.tree = cKDTree(z.rest)
        self.acc = np.zeros((4, len(z.rest), 4), "d")
        self.dist, self.knn = self.tree.query(z.rest, k=22)
        self.radii = np.array([0.98, 1.1, 0.5])

    def indices(self, body):
        good = body[:, :, 0] > 220
        p = body[good].astype("f")
        coords = ((p[:, 1:] / p[:, :1]) * 2 - 1) * self.radii
        idx = self.tree.query(coords)[1]
        return good, idx

    def accumulate(self, body, gt, seg, cam, gain, bias):
        h, w = seg.shape
        merged = np.zeros((body.shape[0] * 4, body.shape[1] * 4, 4), "f")
        merged[:h, :w, :3] = ((gt.astype("f") / 255 - bias) / gain) * seg[:, :, None]
        merged[:h, :w, 3] = seg
        colors = cv2.resize(
            merged, (body.shape[1], body.shape[0]), interpolation=cv2.INTER_AREA
        )
        good, idx = self.indices(body)
        values = colors[good]
        keep = values[:, 3] > 0.75
        np.add.at(self.acc[self.g.cams.index(cam)], idx[keep], values[keep])

    def finish(self):
        glob = self.acc.sum(0)
        if glob[:, 3].sum() <= 0:
            raise ValueError("No valid body colors observed in training")
        mean = glob[:, :3].sum(0) / glob[:, 3].sum()
        self.table = []
        self.missing = []
        w = np.exp(-((self.dist / 0.025) ** 2))
        for v in self.acc:
            u = v + glob * 0.25
            z = np.einsum("nk,nkj->nj", w, u[self.knn])
            avail = z[:, 3] > 0.01
            col = (z[:, :3] + 0.1 * mean) / (z[:, 3:] + 0.1)
            if not avail.all():
                nearest = cKDTree(self.g.rest[avail]).query(self.g.rest[~avail])[1]
                col[~avail] = col[avail][nearest]
            self.table.append(col.astype("f"))
            self.missing.append(int((~avail).sum()))

    def frame(self, body, cam):
        good, idx = self.indices(body)
        out = np.zeros((*good.shape, 3), "f")
        if good.any():
            out[good] = self.table[self.g.cams.index(cam)][idx]
            y, x = distance_transform_edt(
                ~good, return_distances=False, return_indices=True
            )
            out = out[y, x]
        return out


def enlarge(x, h, w):
    return cv2.resize(x, (x.shape[1] * 4, x.shape[0] * 4))[:h, :w]


def fitting_statistics(original, field, gain, bias, obs, mask):
    h, w = mask.shape
    tex = enlarge(field[:, :, :3], h, w)
    p = enlarge(field[:, :, 3], h, w)
    completion = tex * (1.6 * p / (1.0 + 0.6 * p))[:, :, None]
    error = obs.astype("f") / 255.0 * mask[:, :, None] - (original * gain + bias)
    direction = (completion - original) * gain
    sq = np.sum(direction * direction, axis=2)
    dot = np.sum(direction * error, axis=2)
    return np.array([v.sum(dtype=np.float64) for v in (sq, dot, sq * mask, dot * mask)])


class Appearance:
    def __init__(
        self,
        motion,
        meta,
        cameras,
        shape_end,
        atlas,
        calibration,
        prefix,
        end,
        get_mask,
        get_rgb,
        gain,
        bias,
    ):
        check_schedule(prefix, atlas, calibration)
        if (
            str(motion["dataset"]) != "actorshq"
            or list(cameras) != [0, 40, 80, 120]
            or not 48 <= shape_end <= min(atlas + calibration)
            or not prefix < end <= len(motion["local_rotations"])
        ):
            raise ValueError(
                "Expected an ActorsHQ training prefix and four original cameras"
            )
        self.prefix = prefix
        self.end = end
        self.atlas = list(atlas)
        self.calibration = list(calibration)
        self.geometry = Outline(motion, meta, cameras, end, shape_end, get_mask)
        self.model = self.geometry.train()
        self.texture = Texture(self.geometry)
        self.inputs = {}
        self._calibration_data = {}
        for t in self.atlas + self.calibration:
            for c in cameras:
                image = get_rgb(t, c)
                seg = get_mask(t, c)
                if (
                    image.shape != (meta["h"], meta["w"], 3)
                    or image.dtype != np.uint8
                    or seg.shape != image.shape[:2]
                    or seg.dtype != np.uint8
                    or seg.max() > 1
                    or np.any(gain[c] <= 0)
                    or not np.isfinite(gain[c] + bias[c]).all()
                ):
                    raise ValueError("Invalid training image, mask, or exposure")
                self.inputs[f"{t}_{c}"] = [
                    hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                    for v in (image, seg)
                ]
                if t in self.atlas:
                    self.texture.accumulate(
                        self.geometry.body(t, c), image, seg, c, gain[c], bias[c]
                    )
                else:
                    self._calibration_data[t, c] = (image, seg, gain[c], bias[c])
        self.texture.finish()
        self.coefficients = None

    def _field(self, t, c):
        z = self.geometry
        tex = self.texture.frame(z.body(t, c), c)
        return np.dstack((tex, z.predict(self.model, t, c))).astype("f", copy=False)

    def calibrate(self, predictions):
        if self.coefficients is not None:
            raise ValueError("Camera color fit is already frozen")
        stats = {k: np.zeros(4, "d") for k in self.geometry.cams}
        seen = set()
        for t, c, orig in predictions:
            if (t, c) not in self._calibration_data or (t, c) in seen:
                raise ValueError("Unexpected or duplicate calibration observation")
            image, mask, gain, bias = self._calibration_data[t, c]
            if (
                orig.shape != image.shape
                or orig.dtype != np.float32
                or not np.isfinite(orig).all()
            ):
                raise ValueError("Expected finite pre-exposure float32 RGB")
            stats[c] += fitting_statistics(
                orig, self._field(t, c), gain, bias, image, mask
            )
            seen.add((t, c))
        if seen != set(self._calibration_data):
            raise ValueError("Missing calibration observations")
        self.coefficients = {c: solve_weight(v) for c, v in stats.items()}
        self._calibration_data.clear()
        return self.coefficients.copy()

    def field(self, t, c):
        if (
            self.coefficients is None
            or not self.prefix <= t < self.end
            or c not in self.geometry.cams
        ):
            raise ValueError("Need a frozen fit and valid query index")
        return self._field(t, c)

    def export(
        self, folder, case, guide_manifest, weight_path, motion_file, camera_path
    ):
        meta = json.loads(Path(guide_manifest).read_text(encoding="utf8"))
        if (
            self.coefficients is None
            or case != meta["sequence"]
            or meta["camera_sha256"] != file_hash(camera_path)
            or meta["motion_sha256"] != file_hash(motion_file)
            or meta["training_frames"] != self.prefix
            or meta["frames"] != self.end
            or meta["cameras"] != self.geometry.cams
            or meta["mode"] != "calibrated"
        ):
            raise ValueError("Mismatched pose guide or fit")
        dest = Path(folder)
        dest.mkdir(exist_ok=False, parents=True)
        views = {}
        for t in range(self.prefix, self.end):
            for c in self.geometry.cams:
                file = dest / f"{t}_{c}.npz"
                np.savez_compressed(file, field=self.field(t, c))
                views[file.name] = file_hash(file)
        record = dict(
            version=1,
            sequence=case,
            guide_sha256=file_hash(guide_manifest),
            network_sha256=file_hash(weight_path),
            atlas=self.atlas,
            calibration=self.calibration,
            coefficients=self.coefficients,
            shape_frames=self.geometry.start,
            training_masks=self.geometry.read,
            training_images=self.inputs,
            views=views,
        )
        (dest / "manifest.json").write_text(
            json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf8"
        )
        return record
