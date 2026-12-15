"""Draw three RGB-D captures and side views reconstructed only from their pixels."""

import json

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from capture import EYE, camera


def plot():
    with np.load("frames.npz") as data:
        colors = data["rgba"]
        depth = data["depth"]
    _, rays = camera()
    with open("results.json") as f:
        stats = json.load(f)["frames"]
    times = [r["time_ms"] for r in stats]
    cmap = mpl.colormaps["viridis_r"]
    norm = Normalize(0.25, 0.72, clip=True)
    fig = plt.figure(figsize=(13, 10.35), dpi=144, facecolor="white")
    ink = "#112438"
    muted = "#586a7c"

    def label(x, y, s, size, weight="regular", color=ink, ha="left"):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            weight=weight,
            ha=ha,
            va="center",
            family="DejaVu Sans",
        )

    label(0.025, 0.96, "Does the camera still see the target?", 22, "bold")
    label(
        0.025,
        0.919,
        "A MuJoCo cloth falls over a 4 × 3 cm green marker. Each column comes from one Viser capture.",
        12,
        color=muted,
    )
    w = 0.284
    h = w * 13 * 0.75 / 10.35
    positions = [0.109, 0.408, 0.707]
    for col, t in enumerate([0, 155, 410]):
        i = times.index(t)
        l = positions[col]
        colx = l + 0.5 * w
        rgb = colors[i]
        z = depth[i]
        label(colx, 0.859, f"{t} ms", 14, "bold", ha="center")
        frac = stats[i]["marker_visible"]
        label(
            colx, 0.832, f"{frac:.0%} of target visible", 11, color=muted, ha="center"
        )
        for row in range(3):
            bottom = [0.548, 0.27, 0.018][row]
            ax = fig.add_axes((l, bottom, w, h if row != 2 else h * 0.9))
            ax.set_facecolor("#f3f6f9")
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():
                edge.set_visible(False)
            if row == 0:
                ax.imshow(rgb, interpolation="nearest")
            elif row == 1:
                ax.imshow(
                    np.ma.masked_equal(z, 0),
                    cmap=cmap,
                    norm=norm,
                    interpolation="nearest",
                )
            else:
                # Rotate the captured points 65 degrees, with no extra view of
                # the mesh or hole filling. Draw farther samples first.
                points = EYE + rays[z > 0] * z[z > 0, None]
                angle = np.deg2rad(65)
                right = np.array([np.cos(angle), np.sin(angle), 0])
                look = np.array([-np.sin(angle), np.cos(angle), -0.3])
                look = look / np.linalg.norm(look)
                up = np.cross(right, look)
                inds = np.argsort(points @ look)[::-1]
                points = points[inds] - np.array([0, 0, 0.125])
                ax.scatter(
                    points @ right,
                    points @ up,
                    c=rgb[z > 0][inds, :3] / 255,
                    s=0.8,
                    edgecolors="none",
                    marker="o",
                )
                ax.set_xlim(-0.289, 0.289)
                ax.set_ylim(-0.195, 0.195)
                ax.set_aspect("equal")
    label(0.019, 0.692, "Color", 12, "bold")
    label(0.019, 0.441, "Depth", 12, "bold")
    label(0.019, 0.164, "Scan", 12, "bold")
    label(0.019, 0.14, "Side view", 10, color=muted)
    cax = fig.add_axes((0.022, 0.29, 0.011, 0.114))
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0.25, 0.48, 0.72]
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, width=0, pad=1, colors=muted)
    cb.ax.invert_yaxis()
    label(0.022, 0.27, "meters", 9, color=muted)
    fig.savefig("cloth.png", dpi=144, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
