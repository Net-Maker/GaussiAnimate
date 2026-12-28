import json
from pathlib import Path
import numpy as np
import pytest
import torch
from experiments.multiview_gaussian.fit_surface_color import (
    fitting_statistics,
    Appearance,
)
from experiments.multiview_gaussian.surface_color import (
    solve_weight,
    check_schedule,
    SurfaceColor,
)
from experiments.multiview_gaussian.guided_matte import (
    PoseRenderer,
    GuidedMatte,
    digest,
)


def test_constrained_calibration():
    assert solve_weight([7.0, 7.0, 2.0, -0.1]) == 0
    assert solve_weight([7.0, 7.0, 2.0, 0.2]) == pytest.approx(0.2)
    assert solve_weight([0, 0, 0, 0]) == 0
    with pytest.raises(ValueError):
        solve_weight([1, 1, float("nan"), 0])
    mask = np.ones((7, 10), np.uint8)
    obs = np.full((7, 10, 3), 128, np.uint8)
    stats = fitting_statistics(
        np.zeros((7, 10, 3), "f"),
        np.ones((2, 3, 4), "f"),
        np.full(3, 0.75, "f"),
        np.full(3, 0.1, "f"),
        obs,
        mask,
    )
    assert solve_weight(stats) == pytest.approx((128 / 255.0 - 0.1) / 0.75, abs=1e-6)


@pytest.mark.parametrize(
    "atlas,camera",
    [([0], [0]), ([5], [2]), ([0], [5]), ([-1], [1]), ([1, 1], [2]), ([0], [])],
)
def test_schedule_blocks_test_and_overlap(atlas, camera):
    with pytest.raises(ValueError):
        check_schedule(5, atlas, camera)


def test_no_target_access_on_invalid_inputs():
    def invalid(*args):
        raise AssertionError("should fail before reading images")

    with pytest.raises(ValueError, match="training"):
        Appearance(
            None,
            None,
            [0, 40, 80, 120],
            144,
            [144],
            [160],
            160,
            180,
            invalid,
            invalid,
            None,
            None,
        )


def sample(p):
    camera = p / "camera.json"
    camera.write_text("{}")
    state = GuidedMatte().state_dict()
    np.savez(p / "net.npz", **{k: v.numpy() for k, v in state.items()})
    case = "actorshq_unit"
    local = p / "local"
    local.mkdir()
    (local / "metadata.json").write_text(
        json.dumps(
            dict(case=case, motion_sha256="poseA", training_frames=60, frames=61)
        )
    )
    g = p / "guide"
    g.mkdir()
    name = "60_0.npz"
    np.savez(g / name, guide=np.zeros((3, 4, 8), np.uint8))
    masks = {f"{i}_0": "mask" for i in np.linspace(0, 59, 48, dtype=int)}
    spec = dict(
        height=11,
        width=15,
        sequence=case,
        cameras=[0],
        frames=61,
        training_frames=60,
        mode="calibrated",
        camera_sha256=digest(camera),
        motion_sha256="poseA",
        views={name: digest(g / name)},
        training_masks=masks,
    )
    (g / "manifest.json").write_text(json.dumps(spec))
    dst = p / "color"
    dst.mkdir()
    field = np.zeros((3, 4, 4), "f")
    field[:, :, 2] = 1.0
    field[:, :, 3] = 0.5
    np.savez(dst / name, field=field)
    record = dict(
        version=1,
        sequence=case,
        guide_sha256=digest(g / "manifest.json"),
        network_sha256=digest(p / "net.npz"),
        atlas=[48],
        calibration=[49],
        coefficients={"0": 0.25},
        shape_frames=48,
        training_masks={f"{t}_0": "h" for t in range(48)},
        training_images={"48_0": ["h", "s"], "49_0": ["h", "s"]},
        views={name: digest(dst / name)},
    )
    (dst / "manifest.json").write_text(json.dumps(record))
    return (g, p / "net.npz", case, local, camera, [60], [0], "cpu"), dst, record


def test_blend_before_one_exposure(tmp_path):
    args, dst, _ = sample(tmp_path)
    plain = PoseRenderer(*args)
    mixed = PoseRenderer(*args, surface_color_dir=dst)

    def raster(x, rgb, *args):
        return torch.as_tensor(rgb, dtype=torch.float32)[:, None, None].expand(
            3, 11, 15
        )

    xyz = np.zeros((4, 3))
    inputs = (60, 0, raster, xyz, xyz + 1, [0.1, 0.05, 0.0], None, None, None, None)
    orig = plain(*inputs)
    gain = np.float32([[0.03, 0.04, 0.05]])
    bias = np.float32([[0.1, 0.2, 0.3]])
    value = mixed(*inputs, gain, bias, 0)
    expected = 0.75 * orig
    expected[2] += 0.25 * 0.8 / 1.3
    expected = (
        expected * torch.from_numpy(gain[0]).exp()[:, None, None]
        + torch.from_numpy(bias[0])[:, None, None]
    )
    torch.testing.assert_close(value, expected)
    assert "surface_color_sha256" not in plain.protocol
    assert mixed.protocol["surface_color_coefficients"] == {"0": 0.25}
    with (dst / "60_0.npz").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="mismatched"):
        mixed(*inputs)


@pytest.mark.parametrize(
    "key,v",
    [
        ("coefficients", {"0": 1.1}),
        ("network_sha256", "bad"),
        ("guide_sha256", "bad"),
        ("views", {}),
        ("atlas", [60]),
        ("training_masks", {"60_0": "invalid"}),
        ("training_images", {}),
    ],
)
def test_identity_and_prefix(tmp_path, key, v):
    args, dst, record = sample(tmp_path)
    record[key] = v
    (dst / "manifest.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        PoseRenderer(*args, surface_color_dir=dst)
