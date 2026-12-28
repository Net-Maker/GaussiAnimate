import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.multiview_gaussian.local_partmm import bind, read_training_tracks
from experiments.multiview_gaussian.human_pose import actorshq_body_joints
from partmm.types import PartMMSkeleton, PartMMQuery
from partmm.kinematics import forward_kinematics


def estimate_centers(x, alt):
    if x.ndim != 3 or x.shape[-1] != 3 or len(x) < 7 or not np.isfinite(x).all():
        raise ValueError("Expected finite training positions [T,N,3]")
    if (
        len(alt["parents"]) != 24
        or alt["parents"][0] != -1
        or any(not 0 <= p < i for i, p in enumerate(alt["parents"]) if i)
    ):
        raise ValueError("Expected topologically ordered 24-joint body")
    alt = alt.copy()
    sk = PartMMSkeleton(alt["rest_joints"], alt["parents"], alt["names"].tolist())
    q = PartMMQuery(
        alt["local_rotations"][: len(x)],
        alt["root_translation"][: len(x)],
        float(alt["fps"]),
    )
    g, _ = forward_kinematics(sk, q)
    start = 0
    ti = np.unique(np.linspace(start, len(x) - 1, 48, dtype=int))
    x = x[ti]
    g = g[ti].astype("f")
    idx, wt = bind(x, g, sk)
    nt = len(x)
    jac = np.zeros((nt, 24, 3, 72), "d")
    jac[:, 0, :, :3] = np.eye(3)
    eqs = []
    rhs = []
    for j, parent in enumerate(sk.parents):
        if j:
            p = int(parent)
            jac[:, j] = jac[:, p]
            jac[:, j, :, 3 * j : 3 * j + 3] += g[:, p, :3, :3]
            jac[:, j, :, 3 * p : 3 * p + 3] -= g[:, p, :3, :3]
        index = np.where(idx[:, 0] == j)[0]
        if len(index) < 16:
            continue
        r = g[:, j, :3, :3]
        loc = (x[:, index] - g[:, j, None, :3, 3]) @ r
        loc -= np.median(loc, axis=0)
        deviation = np.median(np.linalg.norm(loc, axis=-1), axis=0)
        keep = np.argsort(deviation / (wt[index, 0] + 0.2))[
            : min(600, max(16, len(index) // 2))
        ]
        y = np.median(loc[:, keep], axis=1).astype("d")
        design = r.transpose(0, 2, 1) @ jac[:, j]
        eqs.append(design - design.mean(0))
        rhs.append(y - y.mean(0))
    if not eqs:
        raise ValueError("No stable joint support in training prefix")
    A = np.concatenate(eqs)
    b = np.concatenate(rhs)
    delta = np.zeros(72)
    for _ in range(4):
        dist = np.linalg.norm(A @ delta - b, axis=1)
        scale = (1 + (dist / 0.015) ** 2) ** (-0.25)
        lhs = (A * scale[:, None, None]).reshape(-1, 72)
        target = (b * scale[:, None]).ravel()
        delta = np.linalg.solve(lhs.T @ lhs + np.eye(72) * 3, lhs.T @ target)
    change = delta.reshape(24, 3)
    change /= np.maximum(1.0, np.linalg.norm(change, axis=1, keepdims=True) / 0.05)
    alt.update(rest_joints=alt["rest_joints"] + change)
    return alt, dict(
        max_frame=int(ti[-1]),
        start=int(ti[0]),
        change_mm=(change * 1e3).tolist(),
        equations=len(A),
    )


def registration(motion, split, tracks=None, template=None):
    fields = ("pivot_source", "pivot_training_frames", "pivot_training_metadata")
    if not any(key in motion for key in fields):
        return None
    if (
        not all(key in motion for key in fields)
        or str(motion["dataset"]) != "dna_rendering"
        or not str(motion["case"]).startswith("dna_")
        or str(motion["pivot_source"]) != "native_smplx_training_center_fit_v1"
        or int(motion["pivot_training_frames"]) != split
        or split != int(motion["source_frames"]) * 4 // 5
    ):
        raise ValueError("Mismatched DNA registration or training split")
    info = json.loads(str(motion["pivot_training_metadata"]))
    offsets = np.asarray(info["change_mm"], dtype=np.float64)
    if (
        info["case"] != str(motion["case"])
        or info["start"] != 0
        or info["training_frames"] != split
        or info["max_frame"] != split - 1
        or offsets.shape != (24, 3)
        or not np.isfinite(offsets).all()
        or np.any(np.linalg.norm(offsets, axis=1) > 50.000001)
    ):
        raise ValueError("Invalid joint centers or fit interval")
    if tracks is not None and (
        len(tracks) != split
        or hashlib.sha256(memoryview(np.ascontiguousarray(tracks))).hexdigest()
        != info["training_sha256"]
    ):
        raise ValueError("Registered pose belongs to a different training sequence")
    if template is not None:
        if hashlib.sha256(Path(template).read_bytes()).hexdigest() != info["template_sha256"]:
            raise ValueError("Expected the native SMPL-X template used for registration")
        rest, parents = actorshq_body_joints(template, motion["betas"])
        expected = rest * float(motion["body_scale"]) + offsets / 1000
        if not np.array_equal(parents, motion["parents"]) or not np.allclose(
            expected, motion["rest_joints"], atol=1.0e-7, rtol=0
        ):
            raise ValueError("Registered skeleton and template disagree")
    return info


def register_dna(case, params, motion, template, output):
    with np.load(motion, allow_pickle=False) as values:
        src = dict(values)
    if (
        not case.startswith("dna_")
        or str(src["case"]) != case
        or str(src["dataset"]) != "dna_rendering"
    ):
        raise ValueError("Expected the matching DNA-Rendering motion")
    if any(key.startswith("pivot_") for key in src):
        raise ValueError("This motion has already been registered")
    f = int(src["source_frames"])
    if src["local_rotations"].shape != (f, 24, 4) or src["root_translation"].shape != (
        f,
        3,
    ):
        raise ValueError("Expected a complete pose stream")
    x = read_training_tracks(params, f)
    rest, parents = actorshq_body_joints(template, src["betas"])
    if not np.array_equal(parents, src["parents"]):
        raise ValueError("Incompatible body topology")
    values, diag = estimate_centers(
        x, dict(src, rest_joints=rest * float(src["body_scale"]))
    )
    if diag["max_frame"] != len(x) - 1:
        raise ValueError("Unexpected fit interval")
    details = dict(
        diag,
        case=case,
        training_frames=len(x),
        training_sha256=hashlib.sha256(memoryview(x)).hexdigest(),
        input_motion=hashlib.sha256(Path(motion).read_bytes()).hexdigest(),
        template_sha256=hashlib.sha256(Path(template).read_bytes()).hexdigest(),
    )
    values.update(
        pivot_training_frames=np.asarray(len(x)),
        pivot_source=np.asarray("native_smplx_training_center_fit_v1"),
        pivot_training_metadata=np.asarray(json.dumps(details, sort_keys=True)),
    )
    output = Path(output)
    with output.open("xb") as stream:
        np.savez(stream, **values)
    return details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            'Optional DNA-Rendering rest-joint registration for PartMM.\n'
            '\n'
            'The input pose stream and root translation are kept unchanged. Restrict the\n'
            'calibration to training XYZ. Use a separate motion export to avoid overwriting\n'
            'or mislabeling the original representation. Do not mix the new rest skeleton\n'
            'with a pose guide prepared for another template.\n'
        ),
    )
    parser.add_argument("--case", required=True)
    for key in ("params", "motion", "template", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    print(json.dumps(register_dna(**vars(parser.parse_args())), indent=2))
