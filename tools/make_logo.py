"""Draw the Cordoubt logo (original work, shapes only, no fonts or outside images).

Run from the repository root:
    python tools/make_logo.py

Writes assets/logo.svg and assets/logo.png. The idea: a heart whose outline is
drawn by an ECG trace, and the trace ends in a question mark, because the model
doubts itself.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "assets"
BG = "#1b2a41"  # navy
GREEN = "#ff6b6b"  # coral heart (name kept from the first version)
LIGHT = "#f4f6fb"


def heart(t):
    """Classic parametric heart, scaled to roughly [-1, 1]."""
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return x / 17, (y + 2) / 17


def ecg_trace():
    """A flat line with two heartbeats, then a rising tail that becomes a question mark."""
    xs, ys = [-0.86], [0.0]
    beat = [(0.00, 0.0), (0.05, 0.06), (0.09, 0.0), (0.13, -0.08), (0.17, 0.55), (0.21, -0.22), (0.25, 0.0), (0.33, 0.1), (0.40, 0.0)]
    for start in (-0.80, -0.30):
        for dx, dy in beat:
            xs.append(start + dx)
            ys.append(dy)
    xs.append(0.18)
    ys.append(0.0)
    # question-mark hook: an arc rising from the line, then a short stem down
    a = np.linspace(np.pi * 1.05, -np.pi * 0.45, 60)
    cx, cy, r = 0.42, 0.30, 0.22
    hx, hy = cx + r * np.cos(a), cy + r * np.sin(a)
    # join the flat line smoothly to the start of the arc
    xs += list(np.linspace(0.18, hx[0], 6)[1:])
    ys += list(np.linspace(0.0, hy[0], 6)[1:])
    xs += list(hx)
    ys += list(hy)
    xs += [hx[-1], hx[-1]]
    ys += [hy[-1], hy[-1] - 0.16]
    return np.array(xs), np.array(ys), (hx[-1], hy[-1] - 0.36)


def draw(path_svg: Path, path_png: Path) -> None:
    fig = plt.figure(figsize=(4, 4), dpi=128)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((-1.2, -1.2), 2.4, 2.4, boxstyle="round,pad=0,rounding_size=0.45", fc=BG, ec="none"))
    t = np.linspace(0, 2 * np.pi, 400)
    hx, hy = heart(t)
    ax.plot(hx * 1.0, hy * 1.0 - 0.05, color=GREEN, lw=9, solid_capstyle="round", solid_joinstyle="round")
    x, y, dot = ecg_trace()
    ax.plot(x * 0.74, y * 0.74 - 0.08, color=LIGHT, lw=6.5, solid_capstyle="round", solid_joinstyle="round")
    ax.add_patch(Circle((dot[0] * 0.74, dot[1] * 0.74 - 0.08), 0.055, fc=LIGHT, ec="none"))
    OUT.mkdir(exist_ok=True)
    fig.savefig(path_svg, transparent=True, metadata={"Title": "Cordoubt logo", "Creator": None, "Date": None})
    fig.savefig(path_png, transparent=True, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    matplotlib.rcParams["svg.fonttype"] = "none"
    matplotlib.rcParams["svg.hashsalt"] = "cordoubt"  # stable ids, so the file does not change on every run
    draw(OUT / "logo.svg", OUT / "logo.png")
    print(f"wrote {OUT / 'logo.svg'} and {OUT / 'logo.png'}")
