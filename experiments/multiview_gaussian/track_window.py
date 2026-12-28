from dataclasses import dataclass
from pathlib import Path

import numpy as np

from partmm.kinematics import forward_kinematics
from partmm.types import PartMMQuery, PartMMSkeleton
from .human_pose import ACTORSHQ_SMPLX


TRACK_POLICY = "persistent_detachment_v1"
PATCH = 7


@dataclass(frozen=True)
class TrackWindow:
    start: int
    diameter: float
    detached_points: int


def _outside(points, joints, diameter):
    outside = np.ones(len(points), dtype=bool)
    for joint in joints:
        if not outside.any():
            break
        delta = points[outside] - joint
        outside[outside] = np.einsum("ij,ij->i", delta, delta) > diameter ** 2
    return outside


def detached_bones(centers, joints, diameter):
    if len(centers) != len(joints) or len(joints) < PATCH:
        raise ValueError("The source needs a complete final patch")
    return np.logical_and.reduce([
        _outside(p, j, diameter)
        for p, j in zip(centers[-PATCH:], joints[-PATCH:])
    ])


def detect_window(points, joints, rest_joints, num_bones):
    if (len(points) != len(joints) or points.ndim != 3 or points.shape[2] != 3
            or points.shape[1] == 0 or num_bones < 1):
        raise ValueError("Expected matching training tracks and skeleton frames")
    diameter = float(np.linalg.norm(rest_joints[:, None] - rest_joints[None], axis=-1).max())
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("Expected a nondegenerate skeleton")
    if len(points) < 3 * PATCH:
        return TrackWindow(0, diameter, 0)
    lost = detached_bones(points, joints, diameter)
    for p, j in zip(points[:PATCH], joints[:PATCH]):
        lost &= ~_outside(p, j, diameter)
    count = int(lost.sum())
    if count * num_bones < points.shape[1]:
        return TrackWindow(0, diameter, count)
    ids = np.flatnonzero(lost)
    exits = np.zeros(count, dtype=np.int64)
    for t in range(PATCH - 1, len(points) - PATCH):
        exits[~_outside(points[t, ids], joints[t], diameter)] = t + 1
    start = int(np.median(exits)) + PATCH
    if len(points) - start < PATCH:
        start = 0
    return TrackWindow(start, diameter, count)


def training_joints(motion_path: Path, case: str, count: int):
    with np.load(motion_path, allow_pickle=False) as m:
        if (str(m.get("case", "")) != case or str(m.get("pose_schema", "")) != ACTORSHQ_SMPLX
                or str(m.get("dataset", "")) != "actorshq"):
            raise ValueError("Expected corrected ActorsHQ motion for the same case")
        skel = PartMMSkeleton(m["rest_joints"], m["parents"])
        q = PartMMQuery(m["local_rotations"][:count], m["root_translation"][:count])
        ids = m["source_frame_ids"][:count]
    if len(ids) != count or not np.all(np.diff(ids) == 1) or len(q.local_rotations) != count:
        raise ValueError("Motion must cover the contiguous training prefix")
    _, joints = forward_kinematics(skel, q)
    return skel.rest_joints, joints, ids


def influence_centers(rest, weights, transforms):
    mass = weights.sum(axis=0, dtype=np.float64)
    centers = weights.T.astype(np.float64) @ rest
    centers /= np.maximum(mass[:, None], 1e-12)
    return (np.einsum("tbij,bj->tbi", transforms[..., :3, :3], centers)
            + transforms[..., :3, 3])


def source_alignment(cache_path, motion_path, prefix_end, fitted, bones):
    with np.load(cache_path, allow_pickle=False) as meta:
        if "track_policy" not in meta:
            if fitted != prefix_end:
                raise ValueError(
                    "SSDR cache is not training-only: expected "
                    f"{prefix_end} fitted frames, found {fitted}/{fitted}"
                )
            return 0, None
        if str(meta["track_policy"]) != TRACK_POLICY:
            raise ValueError("Unsupported SSDR track policy")
        start = int(meta["source_start"])
        if (start < 0 or start + fitted != prefix_end or int(meta["prefix_end"]) != prefix_end
                or int(meta["rest_frame"]) != (fitted - 1 if start else 0)):
            raise ValueError("Inconsistent training interval or canonical frame")
        with np.load(motion_path, allow_pickle=False) as m:
            if (str(m.get("pose_schema", "")) != ACTORSHQ_SMPLX
                    or str(m.get("case", "")) != str(meta["track_case"])
                    or not np.array_equal(meta["source_frame_ids"], m["source_frame_ids"][start:prefix_end])):
                raise ValueError("Motion and SSDR source IDs disagree")
        if not start:
            return 0, None
        held = meta["world_fixed"]
        if held.shape != (bones,) or held.dtype != np.bool_:
            raise ValueError("Invalid world-fixed bone mask")
        return start, held
