import json
import numpy as np
import pytest
import torch
from experiments.multiview_gaussian.cloth_guide import estimate_guide, signed_distance
from experiments.multiview_gaussian.guide_cache import training_mask
from experiments.multiview_gaussian.guided_matte import (
    GuidedMatte,
    PoseRenderer,
    digest,
    load_matte,
)


@pytest.mark.parametrize("calibrated,channels", [(False, 4), (True, 8)])
def test_black_and_odd_sizes(calibrated, channels):
    model = GuidedMatte(calibrated)
    x = torch.zeros(2, 4, 31, 33)
    cue = torch.ones(2, channels, 8, 9)
    y = model(x, x, cue)
    assert y.shape == (2, 3, 31, 33) and y.count_nonzero() == 0
    with pytest.raises(ValueError, match="grid"):
        model(x, x, cue[..., :-1])
    with pytest.raises(ValueError, match="equal"):
        model(x[:, :3], x, cue)


def test_calibration_uses_only_observed_prefix():
    with pytest.raises(ValueError, match="training"):
        training_mask(None, None, 2, 2, 0)
    with pytest.raises(ValueError, match="relative"):
        training_mask(None, {"fn": [["../bad.jpg"]]}, 1, 0, 0)
    assert np.all(signed_distance(np.zeros((4, 4), np.uint8)) == -64)
    mesh = np.tile(
        np.float32([[24, 24, 2], [104, 24, 2], [24, 104, 2], [104, 104, 2]]), (3, 3, 1)
    )
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    weights = np.zeros((12, 22), np.float32)
    weights[:, 0] = 1
    fk = np.tile(np.eye(4, dtype=np.float32), (3, 22, 1, 1))
    meta = dict(
        w=65,
        h=63,
        k=np.tile(np.eye(3), (3, 1, 1, 1)),
        w2c=np.tile(np.eye(4), (3, 1, 1, 1)),
    )
    seen = []

    def fetch(frame, camera):
        assert 0 <= frame < 2 and camera == 0
        seen.append(frame)
        mask = np.zeros((63, 65), np.uint8)
        mask[8:56, 8:56] = 1
        return mask

    args = (mesh, faces, weights, fk, meta, 2, 0)
    ((t, profile),) = list(estimate_guide(*args, [2], fetch))
    assert seen == [0, 1] and t == 2 and profile.shape == (16, 17, 4)
    assert profile.dtype == np.uint8 and profile[:, :, 3].max() > 0
    for query in [[1], [2, 2], [3], [-1], []]:
        with pytest.raises(ValueError):
            list(estimate_guide(*args, query, fetch))
    assert seen == [0, 1]


def test_pose_renderer_provenance_and_exposure(tmp_path):
    p = tmp_path
    file = p / "1_7.npz"
    np.savez(file, guide=np.ones((3, 4, 8), np.uint8) * 255)
    (p / "cam").write_bytes(b"cam")
    local = dict(case="mock", training_frames=1, frames=2, motion_sha256="motion")
    (p / "metadata.json").write_text(json.dumps(local))
    meta = dict(
        sequence="mock",
        mode="calibrated",
        training_frames=1,
        frames=2,
        cameras=[7],
        height=11,
        width=15,
        motion_sha256="motion",
        camera_sha256=digest(p / "cam"),
        views={file.name: digest(file)},
        training_masks={"0_7": "xyz"},
    )
    state = {k: v.numpy() for k, v in GuidedMatte().state_dict().items()}
    np.savez(p / "weights.npz", **state)

    def renderer():
        (p / "manifest.json").write_text(json.dumps(meta))
        return PoseRenderer(p, p / "weights.npz", "mock", p, p / "cam", [1], [7], "cpu")

    render = renderer()
    calls = []

    def raster(pos, rgb, *args):
        calls.append(pos)
        return torch.tensor(rgb, dtype=torch.float32)[:, None, None].expand(3, 11, 15)

    xyz = np.zeros((4, 3))
    raw = (1, 7, raster, xyz, xyz + 1, [0.1, 0.05, 0.0], None, None, None, None)
    image = render(*raw)
    assert len(calls) == 4 and image[2].count_nonzero() == 0
    gain = np.zeros((8, 3))
    gain[7] = np.log(2)
    bias = np.zeros((8, 3))
    bias[7] = 0.02
    torch.testing.assert_close(render(*raw, gain, bias, 7), image * 2 + 0.02)
    for key, bad in [
        ("training_masks", {"1_7": "xyz"}),
        ("motion_sha256", "other"),
        ("camera_sha256", "other"),
        ("views", {}),
        ("training_frames", 0),
    ]:
        val = meta[key]
        meta[key] = bad
        with pytest.raises(ValueError):
            renderer()
        meta[key] = val
    file.write_bytes(b"bad")
    with pytest.raises(ValueError, match="contents"):
        render(*raw)
    state["logits.bias"][0] = np.nan
    np.savez(p / "bad.npz", **state)
    with pytest.raises(ValueError, match="parameter"):
        load_matte(p / "bad.npz")
