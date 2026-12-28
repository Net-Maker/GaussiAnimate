import numpy as np

from experiments.multiview_gaussian.human_pose import SMPL_NAMES
from partmm import PartMMConfig, PartMMInput, PartMMQuery, PartMotionMatcher


def shared_motion():
    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12,
               13, 14, 16, 17, 18, 19, 20, 21]
    joints = np.zeros((24, 3))
    joints[:, 1] = 1.5
    for hip, x in ((1, .15), (2, -.15)):
        joints[[hip, hip+3, hip+6, hip+9], 0] = x
        joints[[hip, hip+3, hip+6, hip+9], 1] = [1., .5, 0., 0.]
        joints[hip+9, 2] = .2
    pts = np.array([[.15, .31, 0.], [.15, .28, 0.], [.15, .24, 0.],
                    [-.15, 0., .1]])
    pose = PartMMQuery.identity(7, 24)
    t = np.tile(np.eye(4), (7, 1, 1, 1))
    b = PartMMInput(joints, parents, pose.local_rotations, pose.root_translation,
                    t, pts, np.ones((4, 1)), 30., SMPL_NAMES)
    cfg = PartMMConfig(partition_mode="humanoid_five", alignment_mode="edge_wise",
                       binding_mode="trajectory", pyramid_levels=3)
    return PartMotionMatcher(b, cfg), np.tile(pts, (7, 1, 1))


def test_static_training_does_not_lock_right_foot_to_left_shin():
    matcher, observed = shared_motion()
    assert matcher.bone_to_edge_parent[0] == 4
    from experiments.multiview_gaussian.leg_support import split_leg_support
    matcher, mapping, overrides = split_leg_support(matcher, observed, [False])
    assert mapping.tolist() == [0, 0]
    assert overrides.tolist() == [-1, 8]
    query = PartMMQuery.identity(7, 24)
    query.local_rotations[:, 8] = np.array([1., 0., 1., 0.]) / np.sqrt(2.)
    y = matcher.animate(query).points
    np.testing.assert_allclose(y[:, :3], observed[:, :3], atol=1e-12)
    np.testing.assert_allclose(y[:, 3], np.tile([-.05, 0., 0.], (7, 1)), atol=1e-12)


def test_no_split_for_world_fixed_or_transient_contacts():
    from experiments.multiview_gaussian.leg_support import split_leg_support

    matcher, observed = shared_motion()
    assert split_leg_support(matcher, observed, [True])[0] is matcher
    observed[1, 3] = observed[1, 0]
    assert split_leg_support(matcher, observed, [False])[0] is matcher


def test_prediction_export_keeps_point_ids_and_ignores_target_coordinates(tmp_path, monkeypatch):
    from experiments.multiview_gaussian import human_partmm as human
    from experiments.multiview_gaussian.track_window import TRACK_POLICY

    matcher, observed = shared_motion()
    b = matcher.bundle
    ids = np.arange(100, 121)
    pose = PartMMQuery.identity(21, 24)
    pose.local_rotations[14:, 8] = np.array([1., 0., 1., 0.]) / np.sqrt(2.)
    motion = tmp_path / "motion.npz"
    cache = tmp_path / "cache.npz"
    np.savez(motion, case="both", dataset="actorshq", pose_schema=human.ACTORSHQ_SMPLX,
             names=b.joint_names, parents=b.parents, rest_joints=b.rest_joints,
             source_frame_ids=ids, local_rotations=pose.local_rotations,
             root_translation=pose.root_translation)
    np.savez(cache, track_case="both", track_policy=TRACK_POLICY, source_start=7,
             prefix_end=14, source_frame_ids=ids[7:14], rest_frame=6,
             world_fixed=np.array([False]), weights=b.weights, rest_pose=b.source_points,
             world_transformations=b.bone_transforms)
    monkeypatch.setattr(human, "save_prediction_diagnostic", lambda *args: None)
    outputs = []
    for i in (0, 1):
        params = tmp_path / "params.npz"
        np.savez(params, means3D=np.concatenate((observed, observed, observed + i)))
        out = tmp_path / str(i)
        meta = human.run_human_partmm(params, cache, motion, out, train_ratio=2/3,
                                      config=matcher.config, split_support=True)
        assert meta["leg_support"]["source_frame_range"] == [7, 14]
        assert meta["leg_support"]["control_columns"] == 2
        with np.load(out / "leg_support.npz") as a:
            assert a["fitted_bone"].tolist() == [0, 0]
            np.testing.assert_equal(a["weights"].sum(1), np.ones(4))
        np.testing.assert_array_equal(np.load(out / "point_indices.npy"), np.arange(4))
        outputs.append(np.load(out / "test_warped_sequence.npy"))
    np.testing.assert_array_equal(*outputs)
    np.testing.assert_allclose(outputs[0][0, 3], [-.05, 0., 0.], atol=1e-7)
