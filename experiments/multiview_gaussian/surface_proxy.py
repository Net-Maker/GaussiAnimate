import os
import pickle
from functools import lru_cache
import numpy as np
import cv2
from partmm.kinematics import forward_kinematics, quaternion_to_matrix
from partmm.types import PartMMSkeleton, PartMMQuery


@lru_cache(maxsize=2)
def template(dataset):
    if dataset == "actorshq":
        with np.load(os.environ["GA_ACTORSHQ_SMPLX_MODEL"], allow_pickle=False) as z:
            model = {
                k: z[k]
                for k in [
                    "v_template",
                    "shapedirs",
                    "J_regressor",
                    "weights",
                    "posedirs",
                    "f",
                    "kintree_table",
                ]
            }
    elif dataset == "dna_rendering":
        with open(os.environ["GA_SMPL_MODEL"], "rb") as h:
            model = pickle.load(h, encoding="latin1")
    else:
        raise ValueError(dataset)
    v = np.asarray(model["v_template"], "f")
    d = np.ascontiguousarray(np.asarray(model["shapedirs"], "f")[:, :, :10])
    faces = np.asarray(model["f"], "i")
    pose = np.ascontiguousarray(
        np.asarray(model["posedirs"], "f")[:, :, : 21 * 9]
    ).reshape(-1, 21 * 9)
    parents = np.asarray(model["kintree_table"][0], int)
    w = np.array(model["weights"], "f", copy=True)
    for j in range(len(parents) - 1, 21, -1):
        w[:, parents[j]] += w[:, j]
    w = np.ascontiguousarray(w[:, :22])
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1.0e-5)
    return v, d, faces, w, pose, model["J_regressor"]


def surface_template(m):
    if any(key.startswith("pivot_") for key in m):
        from .register_dna import registration

        info = registration(
            m, int(m["source_frames"]) * 4 // 5,
            template=os.environ["GA_ACTORSHQ_SMPLX_MODEL"],
        )
        if info is None:
            raise ValueError("Unsupported registration")
        return "actorshq", np.asarray(info["change_mm"]) / 1000.0
    return str(m["dataset"]), np.zeros((24, 3))


def surface(m, end):
    sk = PartMMSkeleton(m["rest_joints"], m["parents"], m["names"].tolist())
    ro = m["local_rotations"][:end]
    q = PartMMQuery(ro, m["root_translation"][:end], float(m["fps"]))
    g, joints = forward_kinematics(sk, q)
    key, correction = surface_template(m)
    v, d, faces, w, pose, reg = template(key)
    scale = float(m["body_scale"])
    v = (v + d @ np.float32(m["betas"][:10])) * scale
    np.testing.assert_allclose(
        (reg @ v)[:22] + correction[:22], sk.rest_joints[:22], atol=2.0e-6
    )
    mats = g[:, :22, :3].astype("f")
    mats[:, :, :, 3] -= np.einsum(
        "tjab,jb->tja", mats[:, :, :, :3], sk.rest_joints[:22].astype("f")
    )
    out = np.empty((end, len(v), 3), "f")
    rc = (quaternion_to_matrix(ro[:, 1:22]) - np.eye(3)).reshape(end, -1).astype("f")
    for t in range(0, end, 20):
        seg = slice(t, t + 20)
        vt = v + scale * (rc[seg] @ pose.T).reshape(-1, len(v), 3)
        tr = (
            (mats[seg].reshape(-1, 22, 12).transpose(0, 2, 1) @ w.T)
            .transpose(0, 2, 1)
            .reshape(-1, len(v), 3, 4)
        )
        out[seg] = np.einsum("tnij,tnj->tni", tr[:, :, :, :3], vt) + tr[:, :, :, 3]
    return out, faces, w, g.astype("f"), joints.astype("f")


class Guide:
    def __init__(self, m, stop, start):
        self.stop, self.start = stop, start
        dataset = "actorshq" if "pivot_source" in m else str(m["dataset"])
        verts, faces, self.weights, self.fk, _ = surface(m, stop)
        self.all_vertices = verts
        canon, dirs = template(dataset)[:2]
        v = (canon + dirs @ np.float32(m["betas"][:10])) * float(m["body_scale"]) - m[
            "rest_joints"
        ][0]
        color = np.clip(v / np.array([0.98, 1.1, 0.5]) * 0.5 + 0.5, 0, 1)[faces].mean(1)
        self.colors = [
            tuple([255] + [int(x) for x in a]) for a in np.round(255 * color)
        ]
        self.verts = verts[start:]
        self.faces = faces

    def frame(self, t, k, e, h, w):
        if not self.start <= t < self.stop:
            raise ValueError("Frame outside query")
        v = self.verts[t - self.start]
        p = (v @ e[:3, :3].T + e[:3, 3]) @ k.T
        fs = self.faces
        depth = p[fs, 2]
        xy = np.rint(p[:, :2] / np.maximum(p[:, 2:3], 0.1)).astype("i")[fs]
        keep = (
            (depth.min(1) >= 1)
            & (xy[:, :, 0].max(1) >= 0)
            & (xy[:, :, 0].min(1) < w)
            & (xy[:, :, 1].max(1) >= 0)
            & (xy[:, :, 1].min(1) < h)
        )
        ids = np.flatnonzero(keep)
        index = ids[np.argsort(-depth[ids].mean(1), kind="stable")]
        img = np.zeros((h + (-h) % 4, w + (-w) % 4, 4), np.uint8)
        for i in index:
            cv2.fillConvexPoly(img, xy[i], self.colors[i])
        img[h:] = 0
        img[:, w:] = 0
        return cv2.resize(
            img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA
        )
