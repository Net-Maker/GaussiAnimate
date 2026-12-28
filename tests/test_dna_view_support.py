import json
import numpy as np
import torch
import pytest

from experiments.multiview_gaussian.dna_view_support import (
    SupportNet,
    mix_support,
    render_support,
)
from experiments.multiview_gaussian.guided_matte import (
    digest,
    GuidedMatte,
    PoseRenderer,
)
from experiments.multiview_gaussian.surface_color import blend_field


def test_neutral_and_empty_support():
    r = np.random.RandomState(7)
    field = r.rand(3, 4, 4).astype("f")
    img = torch.rand(1, 3, 11, 15)
    alpha = torch.rand(1, 1, 11, 15)
    rgba = torch.cat([img, alpha], dim=1)
    cue = torch.rand(1, 8, 3, 4)
    out = render_support(
        SupportNet(),
        img,
        alpha,
        rgba,
        rgba,
        torch.from_numpy(field).permute(2, 0, 1)[None],
        cue,
        0.5,
    )
    torch.testing.assert_close(out, blend_field(img, field, 0.5))
    zero = torch.zeros_like(alpha)
    color, matte = mix_support(
        img * 0, zero, rgba * 0, 0.7, 4 * torch.ones_like(rgba[:, :2])
    )
    assert not color.any() and not matte.any()


def sample(folder):
    name = "dna_sample"
    cams = [0, 12, 24, 36]
    cam = folder / "camera.json"
    cam.write_text("{}")
    folder0 = folder / "prediction"
    folder0.mkdir()
    info = dict(
        case=name,
        dataset="dna_rendering",
        motion_sha256="native",
        training_frames=64,
        frames=65,
        pivot_training_frames=64,
    )
    (folder0 / "metadata.json").write_text(json.dumps(info))
    weights = folder / "net.npz"
    np.savez(weights, **{k: v.numpy() for k, v in GuidedMatte().state_dict().items()})
    guide, dst = folder / "guide", folder / "support"
    guide.mkdir()
    dst.mkdir()
    views = {}
    maps = {}
    a = np.full((3, 4, 4), 0.5, "f")
    for c in cams:
        key = f"64_{c}.npz"
        np.savez(guide / key, guide=np.zeros((3, 4, 8), np.uint8))
        views[key] = digest(guide / key)
        np.savez(dst / key, field=a)
        maps[key] = digest(dst / key)
    guide_data = dict(
        height=11,
        width=15,
        cameras=cams,
        training_frames=64,
        frames=65,
        sequence=name,
        mode="calibrated",
        camera_sha256=digest(cam),
        motion_sha256="native",
        views=views,
        training_masks={
            f"{t}_{c}": "mask" for t in np.linspace(0, 63, 48, dtype=int) for c in cams
        },
    )
    (guide / "manifest.json").write_text(json.dumps(guide_data))
    np.savez(
        dst / "support.npz",
        **{k: v.numpy() for k, v in SupportNet().state_dict().items()},
    )
    spec = dict(
        version=2,
        sequence=name,
        shape_frames=48,
        atlas=list(range(48, 64, 2)),
        calibration=list(range(49, 64, 2)),
        network_sha256=digest(weights),
        guide_sha256=digest(guide / "manifest.json"),
        support_sha256=digest(dst / "support.npz"),
        coefficients={str(c): 0.3 for c in cams},
        training_masks={f"{t}_{c}": "mask" for t in range(48) for c in cams},
        training_images={
            f"{t}_{c}": ["img", "mask"] for t in range(48, 64) for c in cams
        },
        views=maps,
    )
    (dst / "manifest.json").write_text(json.dumps(spec))
    args = (guide, weights, name, folder0, cam, [64], cams, "cpu")
    return args, dst, spec, a


def test_neutral_before_one_exposure(tmp_path):
    args, dst, _, field = sample(tmp_path)
    pred = PoseRenderer(*args, dna_support_dir=dst)
    plain = PoseRenderer(*args)

    def raster(x, rgb, *args):
        return torch.as_tensor(rgb, dtype=torch.float32)[:, None, None].expand(
            3, 11, 15
        )

    xyz = np.zeros((5, 3))
    values = (64, 0, raster, xyz, xyz + 1, [0.12, 0.02, 0.23], None, None, None, None)
    gain = np.float32([[0.03, 0.04, 0.05]])
    bias = np.float32([[0.1, 0.2, 0.3]])
    image = pred(*values, gain, bias, 0)
    truth = blend_field(plain(*values)[None], field, 0.3)[0]
    torch.testing.assert_close(
        image,
        truth * torch.from_numpy(gain[0]).exp()[:, None, None]
        + torch.from_numpy(bias[0])[:, None, None],
    )
    with pytest.raises(ValueError):
        PoseRenderer(*args, surface_color_dir=dst)
    with pytest.raises(ValueError):
        PoseRenderer(*args, dna_support_dir=dst, surface_color_dir=dst)
    with (dst / "64_0.npz").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError):
        pred(*values)


@pytest.mark.parametrize(
    "error", ["legacy", "weight", "target", "view", "guide", "nan"]
)
def test_reject_mismatches(tmp_path, error):
    args, dst, spec, _ = sample(tmp_path)
    if error == "legacy":
        path = args[3] / "metadata.json"
        data = json.loads(path.read_text())
        del data["pivot_training_frames"]
        path.write_text(json.dumps(data))
    elif error == "target":
        spec["calibration"][-1] = 64
    elif error == "weight":
        spec["support_sha256"] = "bad"
    elif error == "guide":
        spec["guide_sha256"] = "bad"
    elif error == "view":
        del spec["views"]["64_0.npz"]
    elif error == "nan":
        np.savez(
            dst / "support.npz",
            **{k: v.numpy() * np.nan for k, v in SupportNet().state_dict().items()},
        )
        spec["support_sha256"] = digest(dst / "support.npz")
    (dst / "manifest.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        PoseRenderer(*args, dna_support_dir=dst)


def test_training_calibration_order_and_prefix():
    from experiments.multiview_gaussian.fit_dna_view_support import validate_bank

    xy = [(t, c) for t in range(97, 112, 2) for c in [0, 12, 24, 36]]
    bank = np.zeros((32, 28, 48, 48), dtype="f")
    exp = np.ones((32, 2, 3), dtype="f")
    w = np.zeros(32, dtype="f")
    validate_bank(bank, exp, w, xy, 112, 96)
    for v, p in [(xy, 111), (xy[::-1], 112), (xy[:-1] + [(120, 36)], 120)]:
        with pytest.raises(ValueError):
            validate_bank(bank, exp, w, v, p, 96)
    w[-1] = 0.7
    with pytest.raises(ValueError):
        validate_bank(bank, exp, w, xy, 120, 96)
