"""Tests for tools/make_logo.py (renders into a temp folder, never into assets/)."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "make_logo.py"


def _load():
    spec = importlib.util.spec_from_file_location("make_logo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def logo_mod():
    return _load()


@pytest.fixture(scope="module")
def rendered(logo_mod, tmp_path_factory):
    out = tmp_path_factory.mktemp("logo")
    path = logo_mod.make_logo(out, 256)
    return path, mpimg.imread(path)


def test_file_written(rendered):
    path, _ = rendered
    assert path.name == "logo.png" and path.is_file()


def test_shape(rendered):
    assert rendered[1].shape == (256, 256, 4)


def test_corners_transparent_centre_opaque(rendered):
    img = rendered[1]
    for y, x in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert img[y, x, 3] < 0.05
    assert img[128, 128, 3] > 0.95


def test_has_cyan_and_coral(rendered):
    img = rendered[1]
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    assert np.any((g > 0.8) & (b > 0.8))
    assert np.any((r > 0.8) & (g < 0.5))


def test_deterministic(logo_mod):
    assert np.array_equal(logo_mod.render(128), logo_mod.render(128))


def test_default_size_is_1024(logo_mod):
    assert inspect.signature(logo_mod.render).parameters["n"].default == 1024
    assert inspect.signature(logo_mod.make_logo).parameters["n"].default == 1024


def test_committed_logo_png():
    img = mpimg.imread(ROOT / "assets" / "logo.png")
    assert img.shape == (1024, 1024, 4)
    assert img[0, 0, 3] < 0.05 and img[-1, -1, 3] < 0.05


def test_svg_gone_and_readme_points_to_png():
    assert not (ROOT / "assets" / "logo.svg").exists()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "assets/logo.png" in readme
    assert "logo.svg" not in readme


def test_source_has_no_network_or_fonts():
    src = SCRIPT.read_text(encoding="utf-8")
    for banned in ("http", "urlopen", ".text(", "fontsize"):
        assert banned not in src


def test_make_logo_creates_nested_out_dir(logo_mod, tmp_path):
    out = tmp_path / "a" / "b" / "c"
    path = logo_mod.make_logo(out, 64)
    assert out.is_dir() and path == out / "logo.png" and path.is_file()


def test_make_logo_overwrites_existing(logo_mod, tmp_path):
    (tmp_path / "logo.png").write_bytes(b"not a png")
    path = logo_mod.make_logo(tmp_path, 64)
    assert mpimg.imread(path).shape == (64, 64, 4)


def test_make_logo_repeatable_bytes(logo_mod, tmp_path):
    a = logo_mod.make_logo(tmp_path / "x", 96).read_bytes()
    b = logo_mod.make_logo(tmp_path / "y", 96).read_bytes()
    assert a == b


@pytest.mark.parametrize("n", [200, 333, 512])
def test_render_odd_sizes(logo_mod, n):
    img = logo_mod.render(n)
    assert img.shape == (n, n, 4)
    assert np.isfinite(img).all()
    assert img.min() >= 0.0 and img.max() <= 1.0


@pytest.mark.parametrize("n", [64, 100, 200, 333, 1024])
def test_mask_exact_shape_and_range(logo_mod, n):
    m = logo_mod.mask(lambda ax: logo_mod.dot(ax, (0, 0), 0.5), n)
    assert m.shape == (n, n)
    assert m.min() >= 0.0 and m.max() <= 1.0
    assert m[n // 2, n // 2] > 0.9 and m[0, 0] < 0.05


@pytest.mark.parametrize("n", [64, 200, 333])
def test_rounded_alpha_symmetric_and_bounded(logo_mod, n):
    a = logo_mod.rounded_alpha(n)
    assert a.shape == (n, n)
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert np.allclose(a, a[::-1, :], atol=1e-9)
    assert np.allclose(a, a[:, ::-1], atol=1e-9)
    assert a[n // 2, n // 2] == 1.0 and a[0, 0] == 0.0


def test_beat_pts_scales_and_aligns(logo_mod):
    x1, y1 = logo_mod.beat_pts(0.0, 1.0)
    x2, y2 = logo_mod.beat_pts(1.0, 2.0)
    assert len(x1) == len(y1) == len(x2) == len(y2)
    assert np.allclose(np.array(x2), 1.0 + 2 * np.array(x1))
    assert np.allclose(np.array(y2), 2 * np.array(y1))


def test_finish_clips_out_of_range_input(logo_mod):
    img = np.full((8, 8, 3), 5.0)
    img[0, 0] = -3.0
    out = logo_mod.finish(img, 8)
    assert out.shape == (8, 8, 4)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out[0, 0, 0] == 0.0


def test_neon_blank_mask_leaves_image_unchanged(logo_mod):
    img = np.full((32, 32, 3), 0.2)
    out = logo_mod.neon(img, np.zeros((32, 32)), logo_mod.CYAN)
    assert np.allclose(out, img)


def test_regenerated_matches_committed_png(logo_mod, tmp_path):
    path = logo_mod.make_logo(tmp_path)
    new = mpimg.imread(path)
    old = mpimg.imread(ROOT / "assets" / "logo.png")
    assert new.shape == old.shape == (1024, 1024, 4)
    # Exact equality is not used: other matplotlib/scipy versions (for example on CI)
    # can differ by tiny rounding amounts, so we allow a small tolerance instead.
    diff = np.abs(new.astype(float) - old.astype(float))
    assert diff.mean() < 0.01
    assert diff.max() < 0.1
