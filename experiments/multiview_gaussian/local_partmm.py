import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .human_pose import ACTORSHQ_SMPLX

from partmm import PartMMQuery
from partmm.types import PartMMSkeleton
from partmm.kinematics import forward_kinematics
from partmm.partition import partition_skeleton
from partmm.database import build_motion_patches, motion_patch_starts
from partmm.matching import select_patch_neighbors
from .track_window import detect_window, detached_bones


def part_map(rot, n, parts):
    frames = len(rot) - n
    w = min(7, n, frames)
    starts = motion_patch_starts(n, w)
    votes = np.zeros((5, frames, n), np.float32)
    for p in range(5):
        mask = parts == p
        mask[0] = False
        db = build_motion_patches(rot[:n], starts, w, mask)
        for t in range(frames - w + 1):
            idx, _, weights = select_patch_neighbors(
                rot[n + t : n + t + w, mask], db, starts, 7, 0.1
            )
            for off in range(w):
                votes[p, t + off, idx + off] += weights
    return votes / votes.sum(-1, keepdims=True)


def bind(x, g, sk):
    n, N = x.shape[:2]
    ids = np.unique(np.linspace(0, n - 1, min(24, n), dtype=int))
    data = x[ids]
    cost = np.empty((N, 24), np.float32)
    for j in range(24):
        s = g[ids, j]
        local = (data - s[:, None, :3, 3]) @ s[:, :3, :3]
        center = local.mean(axis=0)
        local -= center
        var = np.einsum("tnd,tnd->n", local, local) / len(ids)
        dist = np.einsum("ij,ij->i", center, center)
        for k in np.flatnonzero(sk.parents == j):
            v = sk.offsets[k].astype("f")
            t = np.clip((center @ v) / max(v @ v, 1e-10), 0.0, 1.0)
            d = center - t[:, None] * v
            dist = np.minimum(dist, np.einsum("ij,ij->i", d, d))
        cost[:, j] = var + (0.22**2) * dist + 0.008**2
    indices = np.argsort(cost, axis=1)[:, :4]
    weights = np.take_along_axis(cost, indices, axis=1)
    weights = (weights[:, 0:1] / weights) ** 2
    return indices, weights / weights.sum(1, keepdims=True)


def _adjacent_features(g, parents, joint):
    adjacent = list(np.flatnonzero(parents == joint))
    if parents[joint] >= 0:
        adjacent.append(parents[joint])
    inv = g[:, joint, :3, :3].transpose(0, 2, 1)
    return (inv[:, None] @ g[:, adjacent, :3, :3]).reshape(len(g), -1).astype(np.float64)


def _articulation_map(g, parents, joint, votes):
    features = _adjacent_features(g, parents, joint)
    n = votes.shape[1]
    features -= features[:n].mean(0)
    x = features[:n]
    gram = x.T @ x + np.eye(x.shape[1]) * n * 0.15**2
    correction = (features[n:] - votes @ x) @ np.linalg.solve(gram, x.T)
    return correction.astype(np.float32)


def _bounded_displacement(correction, local):
    n, points, _ = local.shape
    centered = (local - local.mean(axis=0)).reshape(n, -1)
    delta = (correction @ centered).reshape(len(correction), points, 3)
    return delta / np.sqrt(1.0 + (delta * delta).sum(axis=-1, keepdims=True) / 0.05**2)


def _drift_map(features, votes, correction):
    n = votes.shape[1]
    diff = np.diff(np.eye(n), axis=0)
    h = np.linalg.inv(np.eye(n) + 7.0**2 * diff.T @ diff)
    x = features[:n].astype(np.float64)
    x -= x.mean(0)
    xz = x.T @ (np.eye(n) - h)
    projection = x @ np.linalg.pinv(xz @ x, rcond=1e-5) @ xz
    trend = h @ (np.eye(n) - projection)
    old = votes.astype(np.float64) + correction.astype(np.float64)
    old -= ((old.sum(1) - 1) / n)[:, None]
    delta = trend[-1:] - old @ trend
    delta -= delta.mean(1)[:, None]
    return np.ascontiguousarray(delta, dtype=np.float32)


def predict_local(x, m, articulation_residual=False, carry_drift=False):
    if carry_drift and (not articulation_residual or str(m["dataset"]) != "dna_rendering"):
        raise ValueError("Drift correction requires DNA with the articulation residual")
    stop = len(m["local_rotations"])
    if not 7 <= len(x) < stop or x.ndim != 3 or x.shape[1] < 1 or x.shape[2] != 3:
        raise ValueError("Expected a training prefix [T,N,3] and a nonempty query")
    if len(m["parents"]) != 24 or m["parents"][0] != -1:
        raise ValueError(
            "Need the 24-joint body skeleton with the pelvis at index zero"
        )
    sk = PartMMSkeleton(m["rest_joints"], m["parents"], m["names"].tolist())
    ro = m["local_rotations"][:stop]
    q = PartMMQuery(ro, m["root_translation"][:stop], float(m["fps"]))
    g, joints = forward_kinematics(sk, q)
    n = len(x)
    window = (
        detect_window(x, joints[:n], sk.rest_joints, 50)
        if str(m["dataset"]) == "actorshq"
        else None
    )
    start = window.start if window else 0
    x = x[start:]
    g = g[start:].astype("f")
    ro = ro[start:]
    n = len(x)
    part_id, _ = partition_skeleton(sk.parents, 5, sk.names, mode="humanoid_five")
    votes = part_map(ro, n, part_id)
    fixed = (
        detached_bones(x, joints[start : start + n], window.diameter)
        if window
        else np.zeros(x.shape[1], bool)
    )
    idx, wt = bind(x, g, sk)
    N = x.shape[1]
    f = len(g) - n
    ret = np.zeros((f, N, 3), np.float32)
    update = np.zeros_like(ret) if articulation_residual else None
    drift = np.zeros_like(ret) if carry_drift else None
    for j in range(24):
        target, rank = np.where(idx == j)
        if not len(target):
            continue
        weights = wt[target, rank][None, :, None]
        mat = g[:, j]
        y = mat[n:, :3, :3].transpose(0, 2, 1)
        off = mat[n:, None, :3, 3]
        local = (np.take(x, target, axis=1) - mat[:n, None, :3, 3]) @ mat[:n, :3, :3]
        offset = (votes[part_id[j]] @ local.reshape(n, -1)).reshape(f, len(target), 3)
        ret[:, target] += (offset @ y + off) * weights
        if articulation_residual:
            correction = _articulation_map(g, sk.parents, j, votes[part_id[j]])
            update[:, target] += (_bounded_displacement(correction, local) @ y) * weights
            if carry_drift:
                features = _adjacent_features(g, sk.parents, j)
                delta = _drift_map(features, votes[part_id[j]], correction)
                drift[:, target] += (_bounded_displacement(delta, local) @ y) * weights
    ret[:, fixed] = x[-1, fixed]
    if articulation_residual:
        update[:, fixed] = 0
        ret += update
    if carry_drift:
        ret += drift
    return ret, dict(
        start=int(start), fixed=int(fixed.sum()), max_training_frame=int(start + n - 1)
    )


def read_training_tracks(path, frames):
    n = frames * 4 // 5
    if n < 7 or n >= frames:
        raise ValueError("Need a full training patch and at least one query frame")
    with ZipFile(path) as z, z.open("means3D.npy") as stream:
        version = np.lib.format.read_magic(stream)
        read_header = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }.get(version)
        if read_header is None:
            raise ValueError("Expected D3DGS NPY v1/v2")
        shape, order, dtype = read_header(stream)
        if (
            order
            or len(shape) != 3
            or shape[0] != frames
            or shape[1] < 1
            or shape[2] != 3
            or dtype != np.float32
        ):
            raise ValueError(
                "Expected aligned C-order float32 [frames, points, 3] tracks"
            )
        tracks = np.empty((n, *shape[1:]), np.float32)
        for frame in tracks:
            if stream.readinto(frame) != frame.nbytes:
                raise ValueError("Truncated training prefix")
    if not np.all(np.isfinite(tracks)):
        raise ValueError("Nonfinite training position")
    return tracks


def export(case, params, motion, output_dir, articulation_residual=False, carry_drift=False):
    with np.load(motion, allow_pickle=False) as src:
        m = dict(src)
    dataset = str(m["dataset"])
    frames = int(m["source_frames"])
    if str(m["case"]) != case or dataset not in ("actorshq", "dna_rendering"):
        raise ValueError("Wrong motion file for this sequence")
    if len(m["local_rotations"]) != frames or len(m["root_translation"]) != frames:
        raise ValueError("Incomplete skeleton stream")
    if dataset == "actorshq":
        source_ids = m.get("source_frame_ids")
        if (
            str(m.get("pose_schema", "")) != ACTORSHQ_SMPLX
            or source_ids is None
            or source_ids.shape != (frames,)
            or not np.all(np.diff(source_ids) == 1)
        ):
            raise ValueError(
                "Need corrected ActorsHQ SMPL-X motion in contiguous source order"
            )
    tracks = read_training_tracks(params, frames)
    n, points = tracks.shape[:2]
    if any(key.startswith("pivot_") for key in m):
        from .register_dna import registration

        registration(m, n, tracks)
    if carry_drift and "pivot_training_frames" not in m:
        raise ValueError("Drift export requires registered DNA motion")
    prediction, diag = predict_local(tracks, m, articulation_residual, carry_drift)
    if prediction.shape != (frames - n, points, 3) or not np.isfinite(prediction).all():
        raise ValueError("Invalid predicted tracks")
    report = dict(
        algorithm="partmm_local_tracks",
        case=case,
        dataset=dataset,
        pose_schema=str(m.get("pose_schema", "")),
        frames=frames,
        training_frames=n,
        points=points,
        test_frame_ids=list(range(n, frames)),
        training_xyz_sha256=hashlib.sha256(memoryview(tracks)).hexdigest(),
        motion_sha256=hashlib.sha256(Path(motion).read_bytes()).hexdigest(),
        partmm=dict(
            alignment_mode="joint_local",
            patch_size=7,
            num_neighbors=7,
            partition_mode="humanoid_five",
        ),
        **diag,
    )
    if articulation_residual:
        report["partmm"]["articulation_residual"] = "adjacent_rotation_ridge_v1"
    if carry_drift:
        report["partmm"]["carry_drift"] = "joint_random_walk_v1"
    if "pivot_training_frames" in m:
        report["pivot_training_frames"] = n
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=False)
    np.save(dst / "point_indices.npy", np.arange(points))
    np.save(dst / "frame_ids.npy", np.arange(n, frames))
    np.save(dst / "test_warped_sequence.npy", prediction)
    (dst / "metadata.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Experimental PartMM variant with direct, joint-local Gaussian tracks.\n'
            '\n'
            'The database only contains training frames. Query pose patches may use all\n'
            'supplied test skeleton poses. Colors, test positions and cameras are not inputs.\n'
            'The compact export is consumed by multiview_gaussian.partmm_eval.\n'
        ),
    )
    parser.add_argument("--case", required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--articulation-residual",
        action="store_true",
        help="Apply a bounded training-only correction for local joint articulation",
    )
    parser.add_argument(
        "--carry-drift",
        action="store_true",
        help="Carry the smoothed training offset for registered DNA with --articulation-residual",
    )
    print(json.dumps(export(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
