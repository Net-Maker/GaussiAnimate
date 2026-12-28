import numpy as np
import pytest
import torch

from experiments.multiview_gaussian.coverage_fusion import (
    CoverageFusion, load_fusion, render_fused, weight_digest,
)


def test_odd_sizes_black_and_invalid_shapes():
    model = CoverageFusion()
    x = torch.zeros(2, 4, 29, 37)
    y = model(x, x)
    assert y.shape == (2, 3, 29, 37)
    assert torch.count_nonzero(y) == 0
    with pytest.raises(ValueError, match="matching"):
        model(x, x[..., :-1])
    with pytest.raises(ValueError, match="matching"):
        model(x[:, :3], x[:, :3])


def test_convex_color_and_no_distant_paint():
    model = CoverageFusion()
    with torch.no_grad():
        model.head.weight.normal_(std=2)
        x = torch.zeros(1, 4, 101, 99)
        y = x.clone()
        a = torch.rand(16, 18)
        b = torch.rand(16, 18)
        x[:, 3, :16, :18] = a
        y[:, 3, :16, :18] = b
        x[:, 0, :16, :18] = a * 0.6
        y[:, 2, :16, :18] = b * 0.9
        out = model(x, y)[0]
    assert out.min() >= 0 and out[0].max() <= 0.60001 and out[2].max() <= 0.90001
    assert torch.count_nonzero(out[1]) == torch.count_nonzero(out[:, 75:, :]) == 0


def test_matching_coverage_and_single_exposure():
    attrs = [object() for _ in range(4)]
    first = np.zeros((2, 3), np.float32)
    second = first + 1
    color = np.full_like(first, 0.4)
    calls = []

    def raster(xyz, rgb, *args):
        assert list(args) == attrs
        calls.append((xyz, rgb))
        coverage = 0.25 if xyz is first else 0.75
        return torch.full((3, 4, 8), coverage * float(rgb[0, 0]))

    def average(a, b):
        assert torch.all(a[:, 3] == 0.25) and torch.all(b[:, 3] == 0.75)
        return (a[:, :3] + b[:, :3]) / 2

    image = render_fused(average, raster, first, second, color, *attrs,
                         cam_m=np.log([[1.] * 3, [2.] * 3]),
                         cam_c=[[0.] * 3, [0.1] * 3], cam_id=1)
    assert len(calls) == 4 and calls[0][0] is first and calls[2][0] is second
    assert calls[0][1] is calls[2][1] is color
    assert np.all(calls[1][1] == 1) and np.all(calls[3][1] == 1)
    assert torch.allclose(image, torch.full_like(image, 0.5))
    with pytest.raises(ValueError, match="matching point"):
        render_fused(average, raster, first, second[:1], color, *attrs)


def test_weight_schema_and_roundtrip(tmp_path):
    path = tmp_path / "fusion.npz"
    model = CoverageFusion()
    data = {k: v.tolist() for k, v in model.state_dict().items()}
    data = {k: np.array(v, dtype=np.float32) for k, v in data.items()}
    np.savez(path, **data)
    assert len(weight_digest(path)) == 64
    loaded = load_fusion(path)
    assert not loaded.training
    for a, b in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(a, b)
    for bad in (np.zeros(3, np.float32), np.ones(6, np.float64), np.full(6, np.nan, np.float32)):
        data["head.bias"] = bad
        np.savez(path, **data)
        with pytest.raises(ValueError, match="parameter"):
            load_fusion(path)
    del data["head.bias"]
    np.savez(path, **data)
    with pytest.raises(ValueError, match="keys"):
        load_fusion(path)
