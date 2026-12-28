import numpy as np
import pytest

from experiments.multiview_gaussian.local_partmm import (
    _bounded_displacement,
    _drift_map,
    predict_local,
)
from test_local_partmm import motion


def test_drift_keeps_rigid_and_adjacent_rotation_only_trajectories():
    n, f = 144, 36
    t = np.linspace(0, 8 * np.pi, n + f)
    x = np.stack([np.sin(t), np.cos(t), np.zeros_like(t)], 1)
    votes = np.zeros((f, n), np.float32)
    votes[np.arange(f), np.arange(f) + 18] = 1
    rotation = np.zeros_like(votes)
    trend = _drift_map(x, votes, rotation)
    np.testing.assert_allclose(trend.sum(1), 0, atol=1e-6)
    rigid = np.full((n, 1, 3), 0.326, np.float32)
    pure = (0.05 * x[:n, None]).astype(np.float32)
    for v in (rigid, pure):
        np.testing.assert_allclose(_bounded_displacement(trend, v), 0, atol=1e-6)
    x[n:] = np.nan
    np.testing.assert_array_equal(trend, _drift_map(x, votes, rotation))


def test_drift_follows_persistent_displacement_with_bound():
    m = motion(frames=120)
    x = np.repeat(m["rest_joints"][None, [4, 8]], 96, axis=0).astype("f")
    x[48:, 0, 0] += 0.025
    x[48:, 1, 0] += 0.5
    old, _ = predict_local(x, m, articulation_residual=True)
    pred, diag = predict_local(x, m, articulation_residual=True, carry_drift=True)
    assert diag["max_training_frame"] == 95
    assert np.abs(old[:, 0] - x[-1, 0]).max() > 0.01
    assert np.abs(pred[:, 0] - x[-1, 0]).max() < 0.005
    assert np.linalg.norm(pred - old, axis=2).max() < 0.050001


def test_drift_requires_eligible_motion_and_residual():
    m = motion()
    x = np.zeros((16, 2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="articulation"):
        predict_local(x, m, carry_drift=True)
    m["dataset"] = "actorshq"
    with pytest.raises(ValueError, match="DNA"):
        predict_local(x, m, articulation_residual=True, carry_drift=True)
