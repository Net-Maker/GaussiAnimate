from types import SimpleNamespace
import numpy as np
import pytest

from experiments.multiview_gaussian.ray_texture import RayTexture
from experiments.multiview_gaussian.surface_color import check_ray_texture


def setup_scene():
    geom = SimpleNamespace(start=0, n=4, cams=[0, 1, 2, 3])
    geom.rest = np.zeros((24, 3), "f")
    geom.rest[1:, 0] = np.arange(1, 24) * 0.1
    geom.v = np.broadcast_to(geom.rest, (4, 24, 3)).copy()
    geom.v[:, :, 2] = 2
    geom.fk = np.broadcast_to(np.eye(4, dtype="f"), (4, 22, 4, 4))
    geom.weights = np.zeros((24, 22), "f")
    geom.weights[:, 0] = 1
    k = np.float32([[100, 0, 5.5], [0, 100, 1.5], [0, 0, 1]])
    geom.meta = dict(k=[[k] * 4] * 4, w2c=[[np.eye(4)] * 4] * 4)
    body = np.zeros((1, 3, 4), "B")
    body[0, 1] = [255, 128, 128, 128]
    rgb = np.zeros((4, 12, 3), "B")
    for i in range(3):
        rgb[:, i * 4 : i * 4 + 4, i] = 255
    return geom, body, rgb, np.ones(rgb.shape[:2], "B")


def test_distinguish_exterior_pixels_sharing_anchor():
    geom, body, image, mask = setup_scene()
    tex = RayTexture(geom, [1], 2)
    tex.observe(body, 1, 0, image, mask, np.ones(3), np.zeros(3))
    tex.finish()
    prob = np.ones((1, 3), "f")
    old, new = tex.colors(body, 3, 0, prob)
    np.testing.assert_array_equal(old[0, 0], old[0, 2])
    np.testing.assert_allclose(new[0], np.eye(3), atol=0.012)
    no_color = tex.colors(body, 3, 0, prob * 0)[1]
    np.testing.assert_array_equal(no_color, old)
    zero = tex.colors(body * 0, 3, 0, prob)
    np.testing.assert_array_equal(*zero)


def test_only_permit_training_observations():
    geom, body, image, mask = setup_scene()
    with pytest.raises(ValueError):
        RayTexture(geom, [1, 2], 2)
    tex = RayTexture(geom, [1], 2)
    for t in (0, 2, 3):
        with pytest.raises(ValueError, match="atlas"):
            tex.observe(body, t, 0, image, mask, 1, 0)


def test_validate_training_ray_provenance():
    spec = dict(motion_sha256="0" * 64)
    info = dict(
        method="surface_ray_knn_v1",
        motion=spec["motion_sha256"],
        frames=[1],
        parent="1" * 64,
        features="2" * 64,
        observations="3" * 64,
    )
    record = dict(sequence="actorshq_synthetic", atlas=[1], ray_texture=info)
    check_ray_texture(record, spec)
    with pytest.raises(ValueError, match="ActorsHQ"):
        check_ray_texture(dict(record, sequence="dna_wrong"), spec)
    for k, v in [("frames", [3]), ("motion", "bad"), ("features", "x" * 64)]:
        with pytest.raises(ValueError):
            check_ray_texture(dict(record, ray_texture=dict(info, **{k: v})), spec)
