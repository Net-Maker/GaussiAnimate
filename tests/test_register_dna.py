import numpy as np
from experiments.multiview_gaussian.register_dna import estimate_centers as recover
from partmm.kinematics import quaternion_to_matrix


def test_recover_and_prefix_only():
    n = 48
    t = np.arange(n + 1, dtype="d") * (2 * np.pi / n)
    t[-1] = np.pi * 0.5
    joints = np.zeros((24, 3))
    joints[:, 0] = np.arange(24)
    parents = np.zeros(24, "i")
    parents[0] = -1
    rot = np.zeros((n + 1, 24, 4))
    rot[:, :, 0] = 1
    rot[:, 1, 0] = np.cos(t / 2)
    rot[:, 1, 3] = np.sin(t / 2)

    def motion():
        return dict(
            dataset="test",
            parents=parents,
            rest_joints=joints,
            names=np.arange(24).astype(str),
            local_rotations=rot.copy(),
            root_translation=np.zeros((n + 1, 3)),
            fps=30.0,
        )

    m = motion()
    points = np.random.default_rng(928).normal([0.12, 0.0, 0.0], 0.01, size=(256, 3))
    true = np.array([1.024, 0.0, 0.0])
    R = quaternion_to_matrix(rot[:, 1])
    tracks = (points @ R.transpose(0, 2, 1) + true).astype("f")
    updated, report = recover(tracks[:n], m)
    assert (
        report["max_frame"] == n - 1
        and np.max(abs(updated["rest_joints"][1] - true)) < 0.002
    )

    def transfer(center):
        guess = (tracks[0] - center) @ R[0] @ R[n].T + center
        return float(
            np.sqrt(np.mean(np.sum((guess - tracks[-1]) ** 2, axis=-1))) * 1.0e3
        )

    old = transfer(joints[1])
    new = transfer(updated["rest_joints"][1])
    assert old > 30 and new < 3 and new < old * 0.1
    tracks[-1] = np.nan
    m["local_rotations"][-1] = np.nan
    m["root_translation"][-1] = np.nan
    other, _ = recover(tracks[:n], m)
    np.testing.assert_array_equal(updated["rest_joints"], other["rest_joints"])
    neutral = motion()
    neutral["local_rotations"][:] = [1, 0, 0, 0]
    same, _ = recover(np.broadcast_to(tracks[0], tracks[:n].shape).copy(), neutral)
    np.testing.assert_allclose(same["rest_joints"], joints, atol=1e-7)


def test_registration_provenance_and_split():
    import hashlib
    import json
    import pytest
    from experiments.multiview_gaussian.register_dna import registration

    xyz = np.ones((8, 10, 3), np.float32)
    info = dict(
        case="dna_example",
        start=0,
        max_frame=7,
        training_frames=8,
        change_mm=np.zeros((24, 3)).tolist(),
        training_sha256=hashlib.sha256(memoryview(xyz)).hexdigest(),
    )
    m = dict(
        dataset="dna_rendering",
        case=info["case"],
        source_frames=10,
        pivot_source="native_smplx_training_center_fit_v1",
        pivot_training_frames=8,
        pivot_training_metadata=json.dumps(info),
    )
    assert registration({}, 8) is None
    assert registration(m, 8, xyz) == info
    with pytest.raises(ValueError, match="split"):
        registration(m, 7)
    with pytest.raises(ValueError, match="sequence"):
        registration(m, 8, xyz + 1)
    with pytest.raises(ValueError, match="DNA"):
        registration(dict(m, dataset="actorshq"), 8)
    info["max_frame"] = 8
    with pytest.raises(ValueError, match="interval"):
        registration(dict(m, pivot_training_metadata=json.dumps(info)), 8)


def test_surface_and_lbs_share_registered_centers(monkeypatch):
    from experiments.multiview_gaussian import surface_proxy as proxy
    from experiments.multiview_gaussian.human_lbs import _registered_surface_and_transforms
    from experiments.mesh.vto_lbs import _deform_cloth_with_lbs

    original = np.zeros((24, 3), "f")
    original[1, 0] = 1
    shift = np.zeros_like(original)
    shift[1, 0] = .025
    neutral = np.vstack([original, [1.25, 0, 0]]).astype("f")
    weights = np.zeros((25, 22), "f")
    weights[:, 1] = 1
    toy = (neutral, np.zeros((25, 3, 10), "f"), np.array([[0, 1, 2]]),
           weights, np.zeros((25 * 3, 189), "f"), np.eye(24, 25))
    monkeypatch.setattr(proxy, "template", lambda key: toy)
    monkeypatch.setattr(proxy, "surface_template", lambda m: ("actorshq", shift))
    ro = np.zeros((2, 24, 4))
    ro[:, :, 0] = 1
    ro[1, 1] = [0, 0, 0, 1]
    m = dict(
        rest_joints=original + shift,
        parents=np.array([-1] + [0] * 23),
        names=np.arange(24).astype(str),
        local_rotations=ro,
        root_translation=np.float32([[.3, .1, .05], [1., 2., 3.]]),
        fps=30.,
        body_scale=1.,
        betas=np.zeros(10),
    )
    full = proxy.surface(m, 2)[0]
    v, transforms, _, w = _registered_surface_and_transforms(m)
    tr = m["root_translation"]
    np.testing.assert_allclose(v[0], neutral + tr[0], atol=1.e-6)
    np.testing.assert_allclose(full[1, -1], [.8, 0, 0] + tr[1], atol=1.e-6)
    result = _deform_cloth_with_lbs(v[0] - tr[0], w, transforms) + tr[:, None]
    np.testing.assert_allclose(result, full, atol=1.e-6)


def test_mixed_pose_exports_rejected(tmp_path):
    import json
    import pytest
    from experiments.multiview_gaussian.partmm_eval import _local_frames
    a = dict(case="dna_example", algorithm="paper_spec_partmm", training_frames=8,
             frames=10, test_frame_ids=[8, 9], dataset="dna_rendering", pose_schema="")
    b = dict(a, algorithm="partmm_local_tracks", max_training_frame=7,
             pivot_training_frames=8, motion_sha256="native")
    (tmp_path / "metadata.json").write_text(json.dumps(b))
    np.save(tmp_path / "point_indices.npy", np.arange(5))
    np.save(tmp_path / "frame_ids.npy", [8, 9])
    np.save(tmp_path / "test_warped_sequence.npy", np.zeros((2, 5, 3), "f"))
    for wrong in (a, dict(a, pivot_training_frames=8, motion_sha256="another")):
        with pytest.raises(ValueError, match="identical motion"):
            _local_frames(tmp_path, "dna_example", wrong, (10, 5, 3))
    right = dict(a, pivot_training_frames=8, motion_sha256="native")
    assert _local_frames(tmp_path, "dna_example", right, (10, 5, 3)).shape == (2, 5, 3)
