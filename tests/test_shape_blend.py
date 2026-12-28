import json
import numpy as np
import torch
import pytest
from experiments.multiview_gaussian.shape_blend import ShapeBlend, blend_shape
from experiments.multiview_gaussian.guided_matte import digest
from experiments.multiview_gaussian.shape_hull import held_mean, intersect
from experiments.multiview_gaussian.surface_color import blend_field


def test_no_camera_vote_outside_crop_and_no_same_block_vote():
    uv = np.float32([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    v = [
        (uv, np.ones(3), np.ones((2, 2), "f")),
        (uv + np.float32([0.0, 1.0]), np.ones(3), np.zeros((2, 2), "f")),
    ]
    support, seen = intersect(v, 3)
    np.testing.assert_array_equal(support, [0.0, 1.0, 1.0])
    assert seen.all()
    x = np.ones((4, 7), "f")
    counts = x.copy()
    old = held_mean(x, counts, 2)
    x[2] = 0
    np.testing.assert_array_equal(held_mean(x, counts, 2), old)
    assert np.all(held_mean(x, counts, -1) < old)


def test_composition_boundaries():
    image = torch.zeros(1, 3, 6, 9)
    surface = torch.rand_like(image)
    a = image[:, :1]
    q = a.clone()
    for k in [0.0, 0.4, 1.0]:
        z = blend_shape(image, a, image, q, surface, a, k, [0.3, 0.7])
        assert torch.equal(z, image)
        p = blend_shape(image, a, image, q, surface, 1 - a, k, [0.0, 1.0])
        assert torch.equal(p, surface)
    with pytest.raises(ValueError):
        blend_shape(image, a, image, q, surface, a, 0.3, [0.8, 0.5])


def sample(tmp_path):
    case = "actorshq_demo"
    src = tmp_path / "source"
    src.mkdir()
    d = tmp_path / "hull"
    d.mkdir()
    cal = list(range(11, 27, 2))
    imgs = {f"{t}_0": ["a" * 64, "b" * 64] for t in cal}
    name = "30_0.npz"
    meta = dict(
        sequence=case,
        shape_frames=10,
        calibration=cal,
        atlas=[10],
        training_images=imgs,
        coefficients={"0": 0.37},
        training_masks={"1_0": "x"},
        ray_texture={"motion": "m"},
        views={name: "v"},
    )
    src_file = src / "manifest.json"
    src_file.write_text(json.dumps(meta))
    np.savez_compressed(d / name, prob=np.ones((9, 11), "f"))
    record = dict(
        method="pose_hull_mix_v1",
        case=case,
        parent=digest(src_file),
        cameras=[0],
        training_frames=30,
        shape_frames=10,
        calibration=cal,
        motion="m",
        weights={"0": [0.0, 0.0]},
        training_masks=meta["training_masks"],
        training_images=imgs,
        fit="a" * 64,
        views={name: digest(d / name)},
    )

    def read():
        (d / "manifest.json").write_text(json.dumps(record))
        return ShapeBlend(d, src, case, [0], 30)

    return read, record, d / name


def test_identity_and_digest(tmp_path):
    read, record, view = sample(tmp_path)
    rng = np.random.default_rng(717)
    image = torch.from_numpy(rng.random((1, 3, 35, 43), dtype="f"))
    texture = rng.random((9, 11, 4), dtype="f")
    args = (image, image[:, :1], texture, 30, 0)
    assert torch.equal(read()(*args), blend_field(image, texture, 0.37))
    record["weights"] = {"0": [0.0, 1.0]}
    output = read()(*args)
    target = torch.nn.functional.interpolate(
        torch.from_numpy(texture[:, :, :3]).permute(2, 0, 1)[None],
        scale_factor=4.0,
        mode="bilinear",
        align_corners=False,
    )[..., :35, :43]
    torch.testing.assert_close(output, target, rtol=0, atol=1.0e-7)
    view.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        read()(*args)


@pytest.mark.parametrize(
    "wrong",
    [
        "parent",
        "case",
        "motion",
        "training_masks",
        "training_images",
        "training_frames",
        "calibration",
        "missing",
        "weights",
        "nan",
    ],
)
def test_mismatched_inputs(tmp_path, wrong):
    read, record, _ = sample(tmp_path)
    if wrong == "calibration":
        record["calibration"][-1] = 30
    elif wrong == "missing":
        record["views"] = {}
    elif wrong == "weights":
        record["weights"]["0"] = [0.4, 0.8]
    elif wrong == "nan":
        record["weights"]["0"] = [0.0, float("nan")]
    else:
        record[wrong] = "wrong"
    with pytest.raises(ValueError):
        read()


def test_foreground_budget_and_simplex_optimum():
    from experiments.multiview_gaussian.fit_shape_blend import CameraFit, simplex

    rng = np.random.default_rng(31)
    for _ in range(100):
        a = rng.normal(size=(5, 2))
        h = a.T @ a
        b = rng.normal(size=2) * 5
        x = simplex(h, b)
        r = h @ x - b
        assert min(x) >= 0 and x.sum() <= 1.0 + 1.0e-9
        assert (
            min(
                r @ (v - x)
                for v in [np.zeros(2), np.array([0.0, 1.0]), np.array([1.0, 0.0])]
            )
            >= -1.0e-8
        )
    fit = CameraFit()
    fit.h[:] = np.eye(2)
    fit.b[0] = np.array([4.0, 6.0])
    fit.b[1] = np.array([-0.25, 0.2])
    weights, q = fit.solve()
    assert q["objective_change"][1] <= 1.0e-7
    np.testing.assert_allclose(weights, [0.0, 0.4], atol=1.0e-6)
