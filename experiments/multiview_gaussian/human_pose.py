import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import yaml


SMPL_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hand", "right_hand",
)


def axis_angle_to_quaternion(axis_angle: np.ndarray) -> np.ndarray:
    axis_angle = np.asarray(axis_angle, dtype=np.float64)
    angle = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.empty_like(angle)
    small = angle < 1e-8
    scale[small] = 0.5
    scale[~small] = np.sin(half[~small]) / angle[~small]
    quaternion = np.concatenate([np.cos(half), axis_angle * scale], axis=-1)
    quaternion /= np.linalg.norm(quaternion, axis=-1, keepdims=True)
    return quaternion


def load_smpl_skeleton(model_path: Path, betas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    with Path(model_path).open("rb") as handle:
        model = pickle.load(handle, encoding="latin1")
    template = np.asarray(model["v_template"], dtype=np.float64)
    shapedirs = np.asarray(model["shapedirs"], dtype=np.float64)[..., :10]
    shaped = template + shapedirs @ np.asarray(betas, dtype=np.float64)[:10]
    joints = np.asarray(model["J_regressor"] @ shaped)
    kintree = np.asarray(model["kintree_table"], dtype=np.int64)
    ids = {int(joint_id): index for index, joint_id in enumerate(kintree[1])}
    parents = np.full(24, -1, dtype=np.int64)
    for joint in range(1, 24):
        parents[joint] = ids[int(kintree[0, joint])]
    return joints, parents


ACTORSHQ_SMPLX = "easymocap_smplx_body24_v1"


def actorshq_model_path(model: Optional[Path] = None) -> Path:
    path = model or os.environ.get("GA_ACTORSHQ_SMPLX_MODEL")
    if not path:
        root = Path(__file__).resolve().parents[2]
        candidates = [
            root / "resources/smplx/SMPLX_NEUTRAL.npz",
            root / ".research/AnimatableGaussians/smpl_files/smplx/SMPLX_NEUTRAL.npz",
        ]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if not path or not Path(path).expanduser().is_file():
        raise FileNotFoundError(
            "Set GA_ACTORSHQ_SMPLX_MODEL to the licensed SMPLX_NEUTRAL.npz "
            "or explicitly request --actorshq-pose legacy_smpl for old results."
        )
    return Path(path).expanduser()


def actorshq_body_joints(model: Path, betas: np.ndarray):
    with np.load(model, allow_pickle=False) as data:
        template = np.asarray(data["v_template"], dtype=np.float64)
        shaped = template + data["shapedirs"][..., :10] @ betas[:10]
        joints = data["J_regressor"] @ shaped
        tree = np.asarray(data["kintree_table"], dtype=np.int64)
    if (
        joints.shape != (55, 3)
        or tree.shape != (2, 55)
        or not np.array_equal(tree[1], np.arange(55))
        or tuple(tree[0, [28, 43]]) != (20, 21)
    ):
        raise ValueError("ActorsHQ requires the 55-joint SMPL-X model in native order")
    indices = list(range(22)) + [28, 43]
    parents = tree[0, indices].copy()
    parents[0] = -1
    return joints[indices], parents


def _case_record(resources: Path, case_id: str) -> Tuple[str, Dict]:
    config = yaml.safe_load(Path(resources).read_text(encoding="utf-8"))
    for dataset in config["datasets"]:
        for case in dataset["cases"]:
            if case["id"] == case_id:
                return dataset["id"], case
    raise KeyError(f"case is not declared in {resources}: {case_id}")


def load_dna_motion(
    case: Dict,
    annotation_root: Path,
    reader_root: Path,
    frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    sys.path.insert(0, str(Path(reader_root)))
    from SMCReader import SMCReader

    reader = SMCReader(str(Path(annotation_root) / case["annotation"]))
    poses = []
    translations = []
    betas = None
    scale = 1.0
    for frame in range(frames):
        try:
            record = reader.get_SMPLx(Frame_id=frame)
        except (AssertionError, IndexError, KeyError, ValueError) as error:
            raise ValueError(
                f"{case['id']} contains fewer than the requested {frames} frames"
            ) from error
        if record is None:
            raise ValueError(
                f"{case['id']} contains fewer than the requested {frames} frames"
            )
        body = np.asarray(record["fullpose"], dtype=np.float64)[:22]
        poses.append(np.concatenate([body, np.zeros((2, 3))], axis=0))
        translations.append(np.asarray(record["transl"], dtype=np.float64))
        if betas is None:
            betas = np.asarray(record["betas"], dtype=np.float64)
            scale = float(record.get("scale", 1.0))
    if not poses:
        raise ValueError(f"no SMPL-X frames found for {case['id']}")
    return np.stack(poses), np.stack(translations), betas, scale


def load_actorshq_motion(
    case: Dict,
    smplx_root: Path,
    frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    directory = Path(smplx_root) / case["id"]
    poses = []
    translations = []
    betas = None
    for frame in range(case["start_frame"], case["start_frame"] + frames):
        path = directory / f"{frame:06d}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        record = json.loads(path.read_text(encoding="utf-8"))[0]
        full_pose = np.asarray(record["poses"], dtype=np.float64).reshape(-1)
        if len(full_pose) != 87 or not np.allclose(full_pose[:3], 0, atol=1e-6):
            raise ValueError(f"{path}: expected 87-D EasyMocap poses with separate Rh")
        root = np.asarray(record["Rh"], dtype=np.float64).reshape(3)
        body = full_pose[3:66].reshape(21, 3)
        poses.append(
            np.concatenate([root[None], body, np.zeros((2, 3))], axis=0)
        )
        translations.append(
            np.asarray(record["Th"], dtype=np.float64).reshape(3)
        )
        shape = np.asarray(record["shapes"], dtype=np.float64).reshape(-1)
        if betas is None:
            betas = shape
        elif not np.allclose(shape, betas, atol=1e-5):
            raise ValueError(f"{path}: expected a fixed ActorsHQ shape")
    return np.stack(poses), np.stack(translations), betas, 1.0


def export_human_pose(
    case_id: str,
    output: Path,
    *,
    resources: Path,
    smpl_model: Path,
    dna_annotations: Path,
    dna_reader_root: Path,
    actorshq_smplx: Path,
    frames: int,
    fps: float = 30.0,
    actorshq_smplx_model: Optional[Path] = None,
    legacy_actorshq_smpl: bool = False,
) -> Path:
    dataset, case = _case_record(resources, case_id)
    if dataset == "dna_rendering":
        poses, translations, betas, scale = load_dna_motion(
            case, dna_annotations, dna_reader_root, frames
        )
    elif dataset == "actorshq":
        poses, translations, betas, scale = load_actorshq_motion(
            case, actorshq_smplx, frames
        )
    else:
        raise ValueError(f"unsupported human dataset: {dataset}")
    if len(poses) != frames or len(translations) != frames:
        raise ValueError(
            f"{case_id}: expected {frames} pose frames, found {len(poses)}"
        )
    local_rotations = axis_angle_to_quaternion(poses)
    extra = {}
    if dataset == "actorshq" and not legacy_actorshq_smpl:
        from partmm.kinematics import quaternion_to_matrix

        rest_joints, parents = actorshq_body_joints(
            actorshq_model_path(actorshq_smplx_model), betas
        )
        pelvis = rest_joints[0]
        translations = translations + quaternion_to_matrix(local_rotations[:, 0]) @ pelvis - pelvis
        extra["pose_schema"] = np.asarray(ACTORSHQ_SMPLX)
        extra["source_frame_ids"] = np.arange(case["start_frame"], case["start_frame"] + frames)
    else:
        rest_joints, parents = load_smpl_skeleton(smpl_model, betas)
        rest_joints *= scale
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        rest_joints=rest_joints,
        parents=parents,
        names=np.asarray(SMPL_NAMES),
        betas=np.asarray(betas, dtype=np.float64)[:10],
        body_scale=np.asarray(scale, dtype=np.float64),
        axis_angle=poses,
        local_rotations=local_rotations,
        root_translation=translations,
        fps=np.asarray(fps),
        case=np.asarray(case_id),
        dataset=np.asarray(dataset),
        source_frames=np.asarray(len(poses)),
        **extra,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SMPL conditioning motion")
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--smpl-model", type=Path, required=True)
    parser.add_argument("--dna-annotations", type=Path, required=True)
    parser.add_argument("--dna-reader-root", type=Path, required=True)
    parser.add_argument("--actorshq-smplx", type=Path, required=True)
    parser.add_argument("--actorshq-smplx-model", type=Path)
    parser.add_argument(
        "--actorshq-pose", choices=("smplx", "legacy_smpl"), default="smplx",
        help="Use legacy_smpl only to reproduce the old proxy and unconverted Th",
    )
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    print(
        export_human_pose(
            args.case,
            args.output,
            resources=args.resources,
            smpl_model=args.smpl_model,
            dna_annotations=args.dna_annotations,
            dna_reader_root=args.dna_reader_root,
            actorshq_smplx=args.actorshq_smplx,
            frames=args.frames,
            actorshq_smplx_model=args.actorshq_smplx_model,
            legacy_actorshq_smpl=args.actorshq_pose == "legacy_smpl",
            fps=args.fps,
        )
    )


if __name__ == "__main__":
    main()
