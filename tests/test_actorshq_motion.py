import json
import pickle

import numpy as np
import pytest

from experiments.multiview_gaussian.human_pose import export_human_pose
from partmm import PartMMConfig, PartMMInput, PartMMQuery, PartMotionMatcher
from partmm.kinematics import forward_kinematics
from partmm.types import PartMMSkeleton


def test_actorshq_export_uses_shaped_smplx_and_rotates_the_pelvis(tmp_path, monkeypatch):
    case = "actor"
    raw = tmp_path / case
    raw.mkdir()
    resources = tmp_path / "resources.yaml"
    resources.write_text("datasets: [{id: actorshq, cases: [{id: actor, start_frame: 8}]}]")
    record = dict(Rh=[[0, 0, np.pi/2]], Th=[[3, 4, 0]], poses=[[0]*87],
                  shapes=[[1] + [0]*9])
    (raw / "000008.json").write_text(json.dumps([record]))
    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12,
               13, 14, 16, 17, 18, 19, 20, 21]
    vertices = np.zeros((55, 3))
    vertices[[0, 10, 28, 43], 1] = [-1., -4., 1., 2.]
    directions = np.zeros((55, 3, 10))
    directions[0, 1, 0] = -1.
    path = tmp_path / "SMPLX_NEUTRAL.npz"
    np.savez(path, v_template=vertices, shapedirs=directions, J_regressor=np.eye(55),
             kintree_table=np.array([parents[:22]+[15]*3+[20]*15+[21]*15, np.arange(55)]))
    monkeypatch.setenv("GA_ACTORSHQ_SMPLX_MODEL", str(path))
    legacy = tmp_path / "SMPL_NEUTRAL.pkl"
    with legacy.open("wb") as handle:
        pickle.dump(dict(v_template=np.zeros((24, 3)), shapedirs=directions[:24],
                         J_regressor=np.eye(24), kintree_table=np.array([parents, np.arange(24)])), handle)
    output = export_human_pose(case, tmp_path / "motion.npz", resources=resources,
                               smpl_model=legacy, dna_annotations=tmp_path,
                               dna_reader_root=tmp_path, actorshq_smplx=tmp_path, frames=1)
    with np.load(output) as m:
        skel = PartMMSkeleton(m["rest_joints"], m["parents"], m["names"])
        _, xyz = forward_kinematics(skel, PartMMQuery(m["local_rotations"], m["root_translation"]))
        np.testing.assert_allclose(xyz[0, [0, 10]], [[5., 4., 0.], [7., 4., 0.]], atol=1e-12)
        np.testing.assert_array_equal(m["parents"], parents)
        np.testing.assert_array_equal(m["rest_joints"][22:, 1], [1., 2.])


@pytest.mark.parametrize("levels", [1, 3])
def test_first_frame_contact_does_not_mix_independent_legs(levels):
    joints = np.array([[0., 0., 0.], [.1, -.1, 0.], [-.1, -.1, 0.],
                       [.1, -1., 0.], [-.1, -1., 0.]])
    points = np.array([[0., 0., 0.], [0., -.7, 0.], [-.1, -.7, 0.]])
    source = PartMMQuery.identity(3, 5)
    quarter = np.array([1., 0., 0., 1.]) / np.sqrt(2.)
    source.local_rotations[1, 1] = quarter
    transforms = np.tile(np.eye(4), (3, 3, 1, 1))
    transforms[1, 1, :2, :3] = [[0., -1., 0.], [1., 0., 0.]]
    transforms[1, 1, :2, 3] = [0., -.2]
    bundle = PartMMInput(joints, [-1, 0, 0, 1, 2], source.local_rotations,
                         source.root_translation, transforms, points, np.eye(3))
    query = PartMMQuery.identity(3, 5)
    query.local_rotations[:, 2] = quarter
    config = PartMMConfig(num_parts=3, patch_size=1, num_neighbors=1,
                          pyramid_levels=levels, alignment_mode="edge_wise",
                          binding_mode="trajectory")
    result = PartMotionMatcher(bundle, config).animate(query)
    np.testing.assert_allclose(result.points[:, 1], np.tile([0., -.7, 0.], (3, 1)), atol=1e-12)
    np.testing.assert_allclose(result.points[:, 2], np.tile([.5, -.1, 0.], (3, 1)), atol=1e-12)


def test_smplx_lbs_uses_body_channels_and_preserves_mass():
    from experiments.multiview_gaussian import human_lbs

    with pytest.raises(ValueError):
        human_lbs.compact_body_weights(np.eye(24))
    weights = np.eye(55)
    compact = human_lbs.compact_body_weights(weights)
    np.testing.assert_array_equal(compact.sum(1), np.ones(55))
    np.testing.assert_array_equal(compact.argmax(1), list(range(22)) + [15]*3 + [22]*15 + [23]*15)


def test_corrected_motion_selects_trajectory_binding_without_changing_legacy():
    from experiments.multiview_gaussian import human_partmm
    from experiments.multiview_gaussian.human_pose import ACTORSHQ_SMPLX

    config = PartMMConfig(alignment_mode="edge_wise")
    assert human_partmm.motion_config(config, ACTORSHQ_SMPLX).binding_mode == "trajectory"
    assert human_partmm.motion_config(config, "").binding_mode == "reference"
    with pytest.warns(UserWarning, match="Legacy ActorsHQ motion"):
        human_partmm.motion_config(config, "", "actorshq")
    explicit = PartMMConfig(binding_mode="reference")
    assert human_partmm.motion_config(explicit, ACTORSHQ_SMPLX).binding_mode == "reference"
