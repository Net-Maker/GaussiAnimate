from pathlib import Path
import subprocess
import shutil

import numpy as np
import pytest

from experiments.multiview_gaussian import donor_outline as donor
from experiments.multiview_gaussian.donor_cache import read_clouds
from experiments.multiview_gaussian.surface_color import donor_frames, check_donors


@pytest.fixture(scope="module")
def projection(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("Building the optional projector requires a C++ compiler")
    path = tmp_path_factory.mktemp("projection") / "project.so"
    src = Path(donor.__file__).with_name("donor_projection.cpp")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-fno-math-errno",
            str(src),
            "-o",
            str(path),
        ],
        check=True,
    )
    return donor.projector(path)


@pytest.mark.parametrize("end", [80, 96, 144, 192])
def test_prefix_only(end, tmp_path):
    ids = donor_frames(end)
    assert len(set(ids)) == 8
    assert not set(ids).intersection(np.linspace(0, end - 1, 48, dtype=int))
    frames = 2 * end
    p = tmp_path / "test.npz"
    x = np.arange(frames * 6, dtype="f").reshape(frames, 2, 3)
    x[ids[-1] + 1 :] = np.nan
    np.savez_compressed(
        p,
        means3D=x,
        log_scales=np.zeros((2, 3), "f"),
        logit_opacities=np.zeros((2, 1), "f"),
    )
    positions = read_clouds(p, frames, end)
    assert positions[0] == ids
    np.testing.assert_array_equal(positions[1], x[ids])
    with pytest.raises(ValueError, match="split"):
        read_clouds(p, frames, frames)
    with pytest.raises(ValueError):
        donor_frames(48)


def test_donor_manifest():
    spec = dict(motion_sha256="f" * 64)
    data = dict(
        method="cloud_projection_v1",
        motion=spec["motion_sha256"],
        xyz="a" * 64,
        scale="b" * 64,
        opacity="c" * 64,
        parent="d" * 64,
        frames=donor_frames(96),
    )
    check_donors(dict(shape_frames=96, training_donors=data), spec)
    check_donors({}, spec)
    for change in (
        {"motion": "c" * 64},
        {"frames": data["frames"][:-1] + [120]},
        {"xyz": "bad"},
        {"method": "unknown"},
    ):
        with pytest.raises(ValueError):
            check_donors(
                dict(shape_frames=96, training_donors=dict(data, **change)), spec
            )


def test_rigid_transport_and_camera(projection):
    v = np.float32([[0, 0, 1]])
    axis = np.eye(3, dtype="f")[None]
    xyz = np.float32([[[0.04, 0, 1]]])
    c = donor.CloudSet(xyz, [v], [axis], np.full((1, 1), 0.005, "f"), np.ones(1, "f"))
    r = np.float32([[[0, -1, 0], [1, 0, 0], [0, 0, 1]]])
    p = c.transport(v + 0.02, r)
    np.testing.assert_allclose(p, [[[0.02, 0.06, 1.02]]], atol=1e-7)
    k = np.float32([[1000, 0, 129.5], [0, 1000, 129.5], [0, 0, 1]])
    e = np.eye(4, dtype="f")
    e[:3, 3] = -0.02
    cov = c.cover(p, k, e, 64, 64, projection)
    assert np.unravel_index(cov.argmax(), cov.shape) == (0, 42, 32)
    assert 0 <= cov.min() < cov.max() <= 1
    e[2, 3] = -3
    assert c.cover(p, k, e, 64, 64, projection).max() == 0
    with pytest.raises(ValueError):
        c.cover(p, k[:-1], e, 64, 64, projection)
    with pytest.raises(ValueError):
        donor.CloudSet(xyz, [v], [axis], np.ones((1, 1, 2), "f"), np.ones(1, "f"))


def test_swap_does_not_collapse_feet(projection):
    v = np.float32([[-0.04, 0, 1], [0.04, 0, 1]])
    r = np.stack([np.eye(3, dtype="f")] * 2)
    x = np.stack([np.repeat(v, 35, axis=0)] * 2)
    x += np.random.default_rng(991).normal(0, 0.0005, x.shape).astype("f")
    x[1] = x[1, ::-1].copy()
    k = np.float32([[1000, 0, 128], [0, 1000, 128], [0, 0, 1]])
    e = np.eye(4, dtype="f")

    def coverage(x, collapse=False):
        cloud = donor.CloudSet(
            x, [v, v], [r, r], np.full((70, 1), 0.002, "f"), np.ones(70, "f")
        )
        y = cloud.transport(v, r)
        np.testing.assert_allclose(x, y, atol=1e-6)
        if collapse:
            y = np.stack([y.mean(0)] * 2)
        return cloud.cover(y, k, e, 64, 64, projection).mean(0)

    new = coverage(x)
    np.testing.assert_allclose(new, coverage(x[:, ::-1]), atol=1e-6)
    np.testing.assert_allclose(new[32, [22, 32, 42]], [1, 0, 1], atol=0.02)
    np.testing.assert_allclose(
        coverage(x, True)[32, [22, 32, 42]], [0, 1, 0], atol=0.02
    )
