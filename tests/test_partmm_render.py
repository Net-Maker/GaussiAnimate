import numpy as np
import pytest
import torch

from experiments.multiview_gaussian.partmm_render import refine_splats, render_with_support
from experiments.multiview_gaussian.partmm_eval import _prediction_frames


def test_close_only_local_holes_and_remove_lonely_splats():
    a = torch.zeros(1, 48, 64)
    a[:, 8:40, 8:40] = 1
    a[:, 16, 16] = 0
    a[:, 38, 56] = 1
    rgb = a * torch.tensor([0.8, 0.4, 0.2])[:, None, None]
    before = rgb.clone()
    im = refine_splats(rgb, a)
    assert torch.equal(rgb, before)
    assert im[:, 16, 16].min() > 0.18
    assert im[:, 38, 56].max() < 0.03
    assert not im[:, 14, 60].any()
    torch.testing.assert_close(im[:, 24, 24], rgb[:, 24, 24])


def test_flat_partial_alpha_and_black_remain_unchanged():
    a = torch.full((1, 32, 32), 0.5)
    for v in [0.0, 0.25, 0.5]:
        x = torch.full((3, 32, 32), v)
        torch.testing.assert_close(refine_splats(x, a), x)
    with pytest.raises(ValueError):
        refine_splats(x, a[0])


def test_same_positions_and_camera_gain_applied_once():
    points = np.zeros((2, 3), dtype=np.float32)
    colors = np.full_like(points, .25)
    trace = []

    def raster(xyz, rgb, rot, scale, op, cam):
        trace.append((xyz, cam))
        return torch.full((3, 24, 24), float(rgb.mean()))

    out = render_with_support(raster, points, colors, None, None, None, 'cam',
                              np.log([[2., 1., .5]]), np.array([[.1, .1, .1]]), 0)
    assert len(trace) == 2 and all(x is points and cam == 'cam' for x, cam in trace)
    torch.testing.assert_close(out[:, 0, 0], torch.tensor([.6, .35, .225]))


def test_compact_predictions_never_reindex_frames(tmp_path):
    seq = np.arange(36).reshape(6, 2, 3)
    np.save(tmp_path / 'test_warped_sequence.npy', seq[4:])
    np.save(tmp_path / 'frame_ids.npy', [4, 5])
    np.testing.assert_array_equal(_prediction_frames(tmp_path, [4, 5], seq.shape), seq[4:])
    np.save(tmp_path / 'frame_ids.npy', [5, 4])
    with pytest.raises(ValueError):
        _prediction_frames(tmp_path, [4, 5], seq.shape)
    np.save(tmp_path / 'warped_sequence.npy', seq)
    np.testing.assert_array_equal(_prediction_frames(tmp_path, [4, 5], seq.shape), seq[4:])
