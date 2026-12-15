"""Figure 1. Seven-metric radar chart at the paper's column width."""

import numpy as np
from matplotlib.patches import Patch
from outline import outline_fonts
from common import OUT, COLORS, plt, save, scores, setup

# Display limits recovered from the published polygon positions. They are not
# additional evaluation scores. Changing these limits changes the scale.
OUTER = np.array([23.70, 30.568, 37.16, 6.72, 1.61, 96.164, 97.559])
GAMMA = 1.2
TASKS = [0, 5, 6]

FS = 9.0  # Minimum text size required by AAAI.
W = 3.3125 * 72  # \columnwidth in PDF points.
R = 50.0  # Radius of the outer ring in points.
RMAX = 1.0257  # Radial limit of the polar axes.
CY = 62.0  # Centre height in points.
H = 129.0
LABEL_R = 1.10
LABELS = {"PickScore": "PickScore", "OCR_pct": "OCR", "GenEval_pct": "GenEval"}


def draw():
    setup()
    names, data = scores()
    base = data["SD3.5-M base"]

    def radii(v):
        return np.clip((v - base) / (OUTER - base), 0, 1) ** GAMMA

    fig = plt.figure(figsize=(W / 72, H / 72))
    side = 2 * R * RMAX
    ax = fig.add_axes([(W / 2 - side / 2) / W, (CY - side / 2) / H, side / W, side / H], polar=True)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, RMAX)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)
    ax.patch.set_alpha(0)
    angles = np.linspace(0, 2 * np.pi, 8)
    theta = angles[:-1]
    ring = np.linspace(0, 2 * np.pi, 240)
    for r in (0.25, 0.5, 0.75):
        ax.plot(ring, np.full_like(ring, r), color="0.82", lw=0.5)
    for t in theta:
        ax.plot([t, t], [0, 1], color="0.82", lw=0.5)
    ax.plot(ring, np.ones_like(ring), color="0.35", lw=0.8)

    handles = []
    for name, color in COLORS.items():
        r = radii(data[name])
        ours = name == "CARE-OPD"
        ax.fill(theta, r, color=color, alpha=0.13 if ours else 0.10, lw=0, zorder=3)
        ax.plot(angles, np.r_[r, r[0]], color=color, lw=1.3 if ours else 1.0, alpha=0.95, zorder=4)
        handles.append(
            Patch(facecolor=color, alpha=0.75, edgecolor="none", label=name + (" (ours)" if ours else ""))
        )

    marker = dict(ls="none", marker="o", ms=3.6, color="black", zorder=5)
    teacher = radii(data["Teachers"])
    ax.plot(theta[TASKS], teacher[TASKS], **marker)
    ax.plot(0, 0, **marker)
    ax.text(np.pi, 0.2, "SD3.5-M (base)", fontsize=FS, color="0.13", ha="center", va="center", zorder=6)

    valign = ("bottom", "bottom", "center", "top", "top", "center", "bottom")
    for i, (t, name) in enumerate(zip(theta, names)):
        ax.text(
            t,
            LABEL_R,
            LABELS.get(name, name),
            ha="center" if i == 0 else ("left" if i <= 3 else "right"),
            va=valign[i],
            fontsize=FS,
            color="#222222",
            zorder=7,
        )
    # Legends sit in the two upper corners. The caption explains the black teacher dots.
    common = dict(frameon=False, fontsize=FS, handlelength=1.2, handletextpad=0.4,
                  labelspacing=0.15, borderaxespad=0.1, borderpad=0.1)
    fig.legend(handles=handles[:2], loc="upper left", bbox_to_anchor=(0, 1), **common)
    fig.legend(handles=handles[2:], loc="upper right", bbox_to_anchor=(1, 1), **common)
    save(fig, "radar_seven_9pt", dpi=300)
    outline_fonts(OUT / "radar_seven_9pt.pdf")


if __name__ == "__main__":
    draw()
