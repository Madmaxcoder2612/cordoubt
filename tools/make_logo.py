"""Draw the Cordoubt logo (original work, shapes only, AI-assisted code).

The idea: one ECG line splits at a glowing node. One path becomes a clean
heartbeat (the answer). The other bends into a coral question mark ("can't
tell"), because the model says so when it is unsure.

This is original work, drawn from plain lines and circles. It uses no fonts, no
outside images and no network access.

Run from the repository root:
    python tools/make_logo.py

Writes assets/logo.png (1024 x 1024, transparent rounded corners).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / "assets"
SIZE = 1024
CYAN = to_rgb("#38e1ff")
CORAL = to_rgb("#ff6b6b")
WHITE = np.array([1.0, 1.0, 1.0])


def mask(draw, n: int) -> np.ndarray:
    """Draw shapes in white on black and return them as an n x n array of 0 to 1."""
    if n == SIZE:
        fig = plt.figure(figsize=(n / 100, n / 100), dpi=100)
    else:
        fig = plt.figure(figsize=(10.24, 10.24), dpi=n / 10.24)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.axis("off")
    fig.patch.set_facecolor("black")
    draw(ax)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    a = np.asarray(canvas.buffer_rgba())[..., 0].astype(float) / 255
    plt.close(fig)
    a = a[:n, :n]  # guard against a one-pixel rounding overshoot
    if a.shape != (n, n):  # and against a one-pixel undershoot: pad with black
        a = np.pad(a, ((0, n - a.shape[0]), (0, n - a.shape[1])))
    assert a.shape == (n, n), f"mask is {a.shape}, expected {(n, n)}"
    return a


def background(n: int) -> np.ndarray:
    """Make the dark navy backdrop with a soft centre light and a faint grid."""
    yy, xx = np.mgrid[1.25:-1.25:n * 1j, -1.25:1.25:n * 1j]
    r = np.clip(np.hypot(xx, yy - 0.05) / 1.55, 0, 1)[..., None]
    inner = np.array([0x15, 0x1B, 0x38]) / 255
    outer = np.array([0x04, 0x05, 0x0E]) / 255
    img = inner * (1 - r) + outer * r
    grid = mask(
        lambda ax: [
            (ax.axvline(v, color="w", lw=1), ax.axhline(v, color="w", lw=1))
            for v in np.arange(-1.0, 1.01, 0.25)
        ],
        n,
    )
    return img + 0.035 * grid[..., None]


def rounded_alpha(n: int) -> np.ndarray:
    """Make the see-through mask that rounds the corners of the square."""
    yy, xx = np.mgrid[1.25:-1.25:n * 1j, -1.25:1.25:n * 1j]
    s, rc = 1.2, 0.45
    dx = np.maximum(np.abs(xx) - (s - rc), 0)
    dy = np.maximum(np.abs(yy) - (s - rc), 0)
    d = np.hypot(dx, dy) - rc
    return np.clip(0.5 - d * n / 2.5, 0, 1)


def neon(img, m, color, strength=1.0, scale=1.0) -> np.ndarray:
    """Add a blurred glow around the shape m, then paint the shape with a bright core."""
    color = np.array(color)
    glow = (
        2.2 * gaussian_filter(m, 55 * scale)
        + 1.8 * gaussian_filter(m, 16 * scale)
        + 1.0 * gaussian_filter(m, 5 * scale)
    )
    img = img + strength * glow[..., None] * color
    img = img * (1 - m[..., None]) + m[..., None] * color
    hot = np.clip((gaussian_filter(m, 3.0 * scale) - 0.86) / 0.1, 0, 1) * (m > 0.5)
    return img * (1 - 0.75 * hot[..., None]) + 0.75 * hot[..., None] * WHITE


def beat_pts(x0, s):
    """Return the x and y points of one heartbeat that starts at x0 and has size s."""
    pts = [(0, 0), (0.05, 0.06), (0.09, 0), (0.13, -0.08), (0.17, 0.62), (0.21, -0.25), (0.25, 0), (0.33, 0.1), (0.40, 0)]
    return [x0 + dx * s for dx, _ in pts], [dy * s for _, dy in pts]


def line(ax, x, y, lw=9) -> None:
    """Draw a thick line with round ends through the points x, y."""
    ax.plot(x, y, color="w", lw=lw, solid_capstyle="round", solid_joinstyle="round")


def dot(ax, xy, r) -> None:
    """Draw a filled circle at xy with radius r."""
    ax.add_patch(plt.Circle(xy, r, color="w"))


def finish(img, n: int) -> np.ndarray:
    """Soften the brightest spots, add the rounded transparency and return the RGBA array."""
    img = np.clip(img, 0, None)
    img = img / (1 + 0.35 * np.maximum(img - 0.75, 0))  # gentle highlight roll-off
    return np.dstack([np.clip(img, 0, 1), rounded_alpha(n)])


def render(n: int = SIZE) -> np.ndarray:
    """Draw the whole logo at n x n pixels and return it as an RGBA array."""
    scale = n / 1024
    img = background(n)
    nx = -0.42  # x position of the glowing node where the line splits
    bx, by = beat_pts(0.08, 1.0)
    m_clean = mask(lambda ax: line(ax, [-1.0, nx, 0.08] + bx + [0.98], [0.0, 0.0, 0.0] + by + [0.0]), n)
    a = np.linspace(np.pi * 1.0, -np.pi * 0.5, 80)
    qx, qy = -0.02 + 0.2 * np.cos(a), -0.42 + 0.2 * np.sin(a)
    px = np.concatenate([np.linspace(nx, qx[0], 10), qx, [qx[-1]]])
    py = np.concatenate([np.linspace(0.0, qy[0], 10), qy, [qy[-1] - 0.14]])
    m_doubt = mask(lambda ax: (line(ax, px, py), dot(ax, (qx[-1], qy[-1] - 0.32), 0.055)), n)
    m_node = mask(lambda ax: dot(ax, (nx, 0.0), 0.06), n)
    img = neon(img, m_clean, CYAN, scale=scale)
    img = neon(img, m_doubt, CORAL, scale=scale)
    img = neon(img, m_node, WHITE, strength=0.8, scale=scale)
    return finish(img, n)


def make_logo(out_dir: Path = ASSETS, n: int = SIZE) -> Path:
    """Render the logo and save it as logo.png in out_dir; return the file path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rgba = render(n)
    path = out_dir / "logo.png"
    plt.imsave(path, rgba, metadata={"Software": None})  # no version stamp, so output is repeatable
    return path


def main() -> None:
    """Write assets/logo.png and say where it went."""
    print(f"wrote {make_logo()}")


if __name__ == "__main__":
    main()
