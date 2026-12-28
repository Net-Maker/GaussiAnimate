import numpy as np
import pytest

from experiments.multiview_gaussian.local_partmm import (
    export,
    part_map,
    predict_local,
    read_training_tracks,
)
from partmm.partition import HUMANOID_FIVE_PARTS


def motion(frames=20):
    names = [
        "pelvis",
        "left_hip",
        "right_hip",
        "spine1",
        "left_knee",
        "right_knee",
        "spine2",
        "left_ankle",
        "right_ankle",
        "spine3",
        "left_foot",
        "right_foot",
        "neck",
        "left_collar",
        "right_collar",
        "head",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hand",
        "right_hand",
    ]
    parents = np.array(
        [
            -1,
            0,
            0,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            9,
            9,
            12,
            13,
            14,
            16,
            17,
            18,
            19,
            20,
            21,
        ]
    )
    xyz = np.zeros((24, 3))
    for k in range(1, 24):
        xyz[k] = xyz[parents[k]] + np.array([0.25 * (1 - 2 * (k % 2)), 0.1, 0.08])
    rot = np.zeros((frames, 24, 4))
    rot[..., 0] = 1.0
    return dict(
        case="demo",
        dataset="dna_rendering",
        source_frames=frames,
        parents=parents,
        rest_joints=xyz,
        names=np.array(names),
        fps=30.0,
        local_rotations=rot,
        root_translation=np.zeros((frames, 3)),
    )


def test_rotation_about_pelvis_and_world_translation():
    m = motion()
    m["rest_joints"] += np.array([0.3, -0.7, 0.2])
    m["local_rotations"][16:, 0] = [0.5**0.5, 0.0, 0.0, 0.5**0.5]
    m["root_translation"][16:] = [1.0, -0.1, 0.2]
    start = m["rest_joints"][[4, 7, 8, 20]].astype("f")
    x = np.repeat(start[None], 16, axis=0)
    out, _ = predict_local(x, m)
    relative = start - m["rest_joints"][0]
    expected = (
        relative[:, [1, 0, 2]] * [-1.0, 1.0, 1.0]
        + m["rest_joints"][0]
        + [1.0, -0.1, 0.2]
    )
    np.testing.assert_allclose(out, np.broadcast_to(expected, out.shape), atol=2e-6)


def test_changing_suffix_cannot_change_predicted_xyz(tmp_path):
    m = motion()
    pose = tmp_path / "pose.npz"
    np.savez(pose, **m)
    p = tmp_path / "params.npz"
    tracks = np.random.RandomState(12).randn(20, 8, 3).astype("f")
    first = tmp_path / "one"
    second = tmp_path / "two"
    np.savez(p, means3D=tracks)
    a = export("demo", p, pose, first)
    tracks[16:] = np.nan
    np.savez_compressed(p, means3D=tracks)
    b = export("demo", p, pose, second)
    assert a == b and b["max_training_frame"] == 15
    np.testing.assert_array_equal(
        np.load(first / "test_warped_sequence.npy"),
        np.load(second / "test_warped_sequence.npy"),
    )
    np.testing.assert_array_equal(np.load(second / "frame_ids.npy"), np.arange(16, 20))
    np.testing.assert_array_equal(np.load(second / "point_indices.npy"), np.arange(8))
    with pytest.raises(ValueError):
        export("other", p, pose, tmp_path / "bad")
    with pytest.raises(ValueError):
        read_training_tracks(p, 21)
    with pytest.raises(FileExistsError):
        export("demo", p, pose, first)


def test_patch_support_and_quaternion_sign():
    m = motion()
    parts = np.array(
        [
            next(i for i, group in enumerate(HUMANOID_FIVE_PARTS) if name in group)
            for name in m["names"]
        ]
    )
    rot = m["local_rotations"]
    v = part_map(rot, 11, parts)
    rot[::2] *= -1
    assert v.shape == (5, 9, 11)
    np.testing.assert_allclose(v.sum(-1), 1, rtol=2e-6)
    np.testing.assert_array_equal(v, part_map(rot, 11, parts))


def test_reject_legacy_actorshq(tmp_path):
    m = motion()
    m["dataset"] = "actorshq"
    path = tmp_path / "motion.npz"
    np.savez(path, **m)
    with pytest.raises(ValueError, match="SMPL-X"):
        export("demo", tmp_path / "missing", path, tmp_path / "result")


def test_paired_prediction_identity_and_splits(tmp_path):
    from experiments.multiview_gaussian.partmm_eval import _local_frames

    m = motion()
    tracks = np.zeros((20, 8, 3), np.float32)
    np.savez(tmp_path / "pose.npz", **m)
    np.savez(tmp_path / "params.npz", means3D=tracks)
    folder = tmp_path / "local"
    meta = export("demo", tmp_path / "params.npz", tmp_path / "pose.npz", folder)
    primary = dict(meta, algorithm="paper_spec_partmm")
    assert _local_frames(folder, "demo", primary, tracks.shape).shape == (4, 8, 3)
    for field, value in [
        ("training_frames", 12),
        ("case", "other"),
        ("pose_schema", "wrong"),
    ]:
        with pytest.raises(ValueError):
            _local_frames(folder, "demo", dict(primary, **{field: value}), tracks.shape)
    np.save(folder / "point_indices.npy", np.arange(8)[::-1])
    with pytest.raises(ValueError):
        _local_frames(folder, "demo", primary, tracks.shape)


def test_paired_exposure_is_applied_after_mean_with_shared_attributes():
    import torch
    from experiments.multiview_gaussian.partmm_render import render_pair

    calls = []

    def raster(xyz, *attrs):
        calls.append((xyz, attrs))
        return torch.ones((3, 4, 5)) * float(xyz[0, 0]) ** 2

    a = np.zeros((2, 3), "f")
    b = np.ones_like(a)
    args = (object(), object(), object(), object(), object())
    im = render_pair(
        raster, a, b, *args, np.log([[1.6, 1.0, 0.9]]), np.array([[0.1, 0.0, -0.2]]), 0
    )
    assert len(calls) == 2 and calls[0][0] is a and calls[1][0] is b
    assert calls[0][1] == calls[1][1] == args
    torch.testing.assert_close(im[:, 0, 0], torch.tensor([0.9, 0.5, 0.25]))
    with pytest.raises(ValueError):
        render_pair(raster, a, b[:1], *args)


def test_articulation_two_controls_and_exact_retrieval():
    from experiments.multiview_gaussian.local_partmm import (
        _articulation_map, _bounded_displacement,
    )

    angles = np.r_[np.linspace(-1.0, 0.9, 41), 1.25]
    g = np.tile(np.eye(4), (len(angles), 2, 1, 1))
    c, s = np.cos(angles), np.sin(angles)
    g[:, 1, 0, 0] = g[:, 1, 1, 1] = c
    g[:, 1, 0, 1], g[:, 1, 1, 0] = -s, s
    p = np.array([0.08, 0.0, 0.0])
    pos = (0.5 * p + 0.5 * g[:, 1, :3, :3] @ p)[:, None].astype("f")
    votes = np.zeros((1, len(angles) - 1))
    votes[0, -1] = 1
    parents = np.array([-1, 0])
    coeff = _articulation_map(g, parents, 0, votes)
    delta = _bounded_displacement(coeff, pos[:-1])
    bias = pos[-2] - pos[-1]
    assert np.linalg.norm(bias) > 0.013
    assert np.linalg.norm(bias + delta) < 0.006
    assert not _bounded_displacement(coeff, np.ones_like(pos[:-1])).any()
    assert np.linalg.norm(_bounded_displacement(coeff, pos[:-1] * 100)) <= 0.05
    g[-1] = g[-2]
    np.testing.assert_array_equal(_articulation_map(g, parents, 0, votes), 0)


def test_articulation_export_ignores_later_positions(tmp_path):
    m = motion()
    theta = np.linspace(-0.6, 0.6, 20)
    m["local_rotations"][:, 4, 0] = np.cos(theta / 2)
    m["local_rotations"][:, 4, 3] = np.sin(theta / 2)
    pose = tmp_path / "pose.npz"
    np.savez(pose, **m)
    params = tmp_path / "points.npz"
    points = np.tile(m["rest_joints"][None, [4, 7]], (20, 1, 1)).astype("f")
    points[:, :, 0] += 0.03 * np.sin(theta)[:, None]
    np.savez(params, means3D=points)
    plain = export("demo", params, pose, tmp_path / "plain")
    assert "articulation_residual" not in plain["partmm"]
    outputs = []
    for path in (tmp_path / "first", tmp_path / "second"):
        rec = export("demo", params, pose, path, articulation_residual=True)
        assert rec["partmm"]["articulation_residual"] == "adjacent_rotation_ridge_v1"
        assert rec["max_training_frame"] == 15
        outputs.append(np.load(path / "test_warped_sequence.npy"))
        np.testing.assert_array_equal(np.load(path / "point_indices.npy"), [0, 1])
        np.testing.assert_array_equal(np.load(path / "frame_ids.npy"), range(16, 20))
        points[16:] = np.nan
        np.savez_compressed(params, means3D=points)
    np.testing.assert_array_equal(outputs[0], outputs[1])
    before = np.load(tmp_path / "plain" / "test_warped_sequence.npy")
    delta = np.linalg.norm(outputs[0] - before, axis=-1)
    assert 1e-5 < delta.max() <= 0.05
