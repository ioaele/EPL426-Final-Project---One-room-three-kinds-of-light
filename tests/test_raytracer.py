"""Tests for the ray tracer of Chapter 3 (Elisavet)."""
import os

import numpy as np
import pytest

from renderer import raytracer as RT
from renderer.image import save_png
from renderer.loadScene import loadScene
from tools.compare_images import compare_images

ROOT = os.path.join(os.path.dirname(__file__), "..")
CORNELL = os.path.join(ROOT, "project-files", "scenes", "cornell.json")
REF = os.path.join(ROOT, "project-files", "reference")


@pytest.fixture(scope="module")
def cornell():
    scene = loadScene(CORNELL)
    return scene, RT.prepare_scene(scene, "sah")


@pytest.mark.parametrize("depth,ref", [(None, "whitted.png"), (0, "whitted_depth0.png")])
def test_whitted_matches_reference(cornell, tmp_path, depth, ref):
    scene, g = cornell
    img = RT.render(scene, g, mode="whitted", max_depth=depth)
    out = tmp_path / "out.png"
    save_png(img, out)
    n, frac, ok = compare_images(out, os.path.join(REF, ref))
    assert ok, f"{100 * frac:.2f}% of pixels differ"


def test_moving_ball_is_found_at_its_moved_position(cornell):
    scene, g = cornell
    args = (g["v0"], g["v1"], g["v2"], g["ns"], g["accel"],
            g["s_nmin"], g["s_nmax"], g["s_left"], g["s_right"], g["s_start"], g["s_count"], g["s_order"],
            g["m_nmin"], g["m_nmax"], g["m_left"], g["m_right"], g["m_start"], g["m_count"], g["m_order"],
            g["m_vel"], g["tri_off"], g["node_off"], g["order_off"])
    # the mirror ball (centre (0.45, 0.45, -0.75), r 0.45) moves with velocity (0.7, 0, 0)
    o = np.array([0.45, 0.45, 5.0])
    d = np.array([0.0, 0.0, -1.0])
    t0, tri0, _, _ = RT.scene_nearest(o, d, np.inf, 0.0, *args)
    assert tri0 >= g["ns"] and abs(t0 - (5.0 - (-0.75) - 0.45)) < 0.01      # hits the ball at t = 0
    o1 = o + np.array([0.7, 0.0, 0.0])                                          # where it is at t = 1
    t1, tri1, _, _ = RT.scene_nearest(o1, d, np.inf, 1.0, *args)
    assert tri1 >= g["ns"] and abs(t1 - t0) < 0.01
    t2, tri2, _, _ = RT.scene_nearest(o, d, np.inf, 1.0, *args)               # ball has moved away
    assert tri2 < g["ns"]


def test_glossy_direction_stays_near_mirror_and_outside():
    np.random.seed(1)
    R = np.array([0.0, 0.6, 0.8])
    ng = np.array([0.0, 1.0, 0.0])
    for _ in range(200):
        d = RT.glossy_direction(R, ng, 120.0)
        assert abs(np.linalg.norm(d) - 1.0) < 1e-9
        assert np.dot(d, ng) > 0.0
        assert np.dot(d, R) > 0.8          # gloss 120: close to the mirror direction


def test_distributed_noise_falls_with_more_rays(cornell):
    scene, g = cornell
    ref = np.load(os.path.join(REF, "soft_reference.npy"))
    errors = []
    for spp in (1, 2, 4):
        img = RT.render(scene, g, mode="distributed", spp=spp, jitter=True)
        errors.append(np.sqrt(np.mean((img - ref) ** 2)))
    assert errors[0] > errors[1] > errors[2]
