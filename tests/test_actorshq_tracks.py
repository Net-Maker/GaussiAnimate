import numpy as np
import pytest

from partmm import PartMMConfig, PartMMInput, PartMMQuery, PartMotionMatcher
from partmm.kinematics import forward_kinematics
from partmm.types import PartMMSkeleton


def switch():
    skel = PartMMSkeleton(np.array([[0., 0., 0.], [0., .5, 0.], [0., 1., 0.]]), [-1, 0, 1])
    pose = PartMMQuery.identity(28, 3)
    _, joints = forward_kinematics(skel, pose)
    xyz = joints[:, :2].copy()
    xyz[7:, 0, 0] = 3.
    xyz[7:, 1, 1] = 0.
    return skel, pose, joints, xyz


def test_equal_poses_need_the_current_point_ids():
    skel, pose, joints, xyz = switch()
    from experiments.multiview_gaussian.track_window import detect_window
    start = detect_window(xyz, joints, skel.rest_joints, 2).start
    rest = xyz[-1]
    t = np.tile(np.eye(4), (len(xyz), 2, 1, 1))
    t[:, :, :3, 3] = xyz - rest
    b = PartMMInput(skel.rest_joints, skel.parents, pose.local_rotations[start:],
                    pose.root_translation[start:], t[start:], rest, np.eye(2))
    cfg = PartMMConfig(num_parts=1, patch_size=7, pyramid_levels=1,
                       alignment_mode="edge_wise", binding_mode="trajectory")
    result = PartMotionMatcher(b, cfg).animate(PartMMQuery.identity(7, 3))
    np.testing.assert_allclose(result.points[:, 1], np.zeros((7, 3)), atol=1e-12)


def test_no_rebase_for_contacts_returning_points_or_inadequate_data():
    from experiments.multiview_gaussian.track_window import detect_window

    skel, pose, joints, xyz = switch()
    assert detect_window(xyz, joints, skel.rest_joints, 2).start == 14
    assert detect_window(xyz[:14], joints[:14], skel.rest_joints, 2).start == 0
    xyz[-1, 0] = xyz[0, 0]
    assert detect_window(xyz, joints, skel.rest_joints, 2).start == 0
    xyz[7:, 0, 0] = .25
    assert detect_window(xyz, joints, skel.rest_joints, 2).start == 0


def test_detached_bone_keeps_world_transform_but_attached_bone_moves():
    from experiments.multiview_gaussian.track_window import detached_bones

    skel, pose, joints, xyz = switch()
    assert detached_bones(xyz, joints, 1.).tolist() == [True, False]
    xyz[-2, 0] = xyz[0, 0]
    assert not detached_bones(xyz, joints, 1.).any()


def test_ssdr_error_reports_euclidean_rmse():
    from experiments.multiview_gaussian.ssdr_cache import reconstruction_rmse_mm

    offsets = np.array([[[0., 0., 0.], [.003, .004, 0.]]])
    assert reconstruction_rmse_mm(offsets, np.zeros_like(offsets)) == pytest.approx(5 / np.sqrt(2))


def test_world_hold_preserves_ids_under_root_translation():
    skel, pose, joints, xyz = switch()
    t = np.tile(np.eye(4), (14, 2, 1, 1))
    b = PartMMInput(skel.rest_joints, skel.parents, pose.local_rotations[14:],
                    pose.root_translation[14:], t, xyz[-1], np.eye(2))
    query = PartMMQuery.identity(7, 3)
    query.root_translation[:, 0] = 2.
    cfg = PartMMConfig(num_parts=1, patch_size=7, pyramid_levels=1,
                       alignment_mode="edge_wise", binding_mode="trajectory")
    matcher = PartMotionMatcher(b, cfg)
    result = matcher.animate(query, world_fixed=[True, False])
    np.testing.assert_allclose(result.points[:, 0, 0], 3.)
    np.testing.assert_allclose(result.points[:, 1, 0], 2.)
    np.testing.assert_allclose(result.bone_transforms[:, 0], t[:7, 0])
    with pytest.raises(ValueError, match="mask"):
        matcher.animate(query, world_fixed=[1, 0])


def test_source_window_requires_pose_ids_and_training_endpoint(tmp_path):
    from experiments.multiview_gaussian.human_pose import ACTORSHQ_SMPLX
    from experiments.multiview_gaussian.track_window import TRACK_POLICY, source_alignment

    cache, motion = tmp_path / "ssdr.npz", tmp_path / "motion.npz"
    ids = np.arange(758, 793)
    np.savez(motion, pose_schema=ACTORSHQ_SMPLX, case="a", source_frame_ids=ids)
    fields = dict(track_policy=TRACK_POLICY, track_case="a", source_start=14,
                  prefix_end=28, rest_frame=13, source_frame_ids=ids[14:28],
                  world_fixed=[True, False])
    np.savez(cache, **fields)
    start, mask = source_alignment(cache, motion, 28, 14, 2)
    assert start == 14 and mask.tolist() == [True, False]
    with pytest.raises(ValueError, match="interval"):
        source_alignment(cache, motion, 27, 14, 2)
    fields["source_frame_ids"] = ids[15:29]
    np.savez(cache, **fields)
    with pytest.raises(ValueError, match="source IDs"):
        source_alignment(cache, motion, 28, 14, 2)
    np.savez(cache, training_frames=14)
    with pytest.raises(ValueError, match="not training-only"):
        source_alignment(cache, motion, 28, 14, 2)
