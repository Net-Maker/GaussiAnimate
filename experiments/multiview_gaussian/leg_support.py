from dataclasses import replace

import numpy as np

from partmm import PartMotionMatcher
from .track_window import PATCH


def _distal_parents(matcher, observed):
    bundle = matcher.bundle
    if observed.shape != (PATCH, len(bundle.weights), 3) or bundle.motion.num_frames < PATCH:
        raise ValueError("Expected one final source patch in the original point order")
    by_name = {v: i for i, v in enumerate(bundle.joint_names)}
    legs = np.full(bundle.skeleton.num_joints, -1, dtype=int)
    for side, name in enumerate(("left", "right")):
        for joint in ("knee", "ankle"):
            legs[by_name[name + "_" + joint]] = side
    labels = []
    for points, joints in zip(observed, matcher.source_joint_positions[-PATCH:]):
        best = np.full(len(points), np.inf)
        parent = np.full(len(points), -1, dtype=int)
        for child, joint in enumerate(bundle.parents):
            if joint < 0:
                continue
            edge = joints[child] - joints[joint]
            length_sq = edge @ edge
            if length_sq < 1e-12:
                continue
            relative = points - joints[joint]
            u = np.clip(relative @ edge / length_sq, 0., 1.)
            delta = relative - u[:, None] * edge
            cost = np.einsum("ij,ij->i", delta, delta)
            better = cost < best - 1e-14
            best[better] = cost[better]
            parent[better] = joint
            parent[better & (cost > length_sq)] = -1
        labels.append(parent)
    labels = np.stack(labels)
    sides = np.where(labels < 0, -1, legs[labels])
    stable = (sides[0] >= 0) & np.all(sides == sides[0], axis=0)
    owner = np.full(len(observed[0]), -1, dtype=int)
    for joint in np.flatnonzero(legs >= 0):
        owner[stable & ((labels == joint).sum(0) > PATCH // 2)] = joint
    return owner, legs


def split_leg_support(matcher, observed, world_fixed):
    cfg = matcher.config
    if (cfg.partition_mode != "humanoid_five" or cfg.alignment_mode != "edge_wise"
            or cfg.binding_mode != "trajectory" or not cfg.align_parts):
        raise ValueError("Leg support needs the aligned human trajectory matcher")
    owner, legs = _distal_parents(matcher, observed)
    b = matcher.bundle
    original = np.arange(b.num_bones)
    mapping = list(original)
    override = [-1] * b.num_bones
    weights = b.weights.copy()
    extras = []
    opposite = legs[matcher.bone_to_edge_parent]
    for joint in np.flatnonzero(legs >= 0):
        rows = owner == joint
        candidates = (opposite == 1 - legs[joint]) & ~np.asarray(world_fixed, dtype=bool)
        for col in np.flatnonzero(candidates):
            if not np.any(weights[rows, col] > 0):
                continue
            moved = np.zeros(len(rows))
            moved[rows] = weights[rows, col]
            weights[rows, col] = 0
            extras.append(moved)
            mapping.append(col)
            override.append(joint)
    mapping = np.asarray(mapping)
    override = np.asarray(override)
    if not extras:
        return matcher, mapping, override
    expanded = replace(
        b, skinning_weights=np.column_stack([weights, *extras]),
        bone_transforms=b.bone_transforms[:, mapping],
    )
    masks = matcher.part_bone_masks[:, mapping].copy()
    parents = matcher.part_edge_parents[:, mapping].copy()
    for col in range(b.num_bones, len(mapping)):
        joint = override[col]
        part = matcher.part_assignment[joint]
        masks[:, col] = False
        masks[part, col] = True
        parents[part, col] = joint
    updated = PartMotionMatcher(expanded, cfg, _binding=(masks, parents))
    return updated, mapping, override
