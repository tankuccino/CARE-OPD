"""Figure 2. CARE-OPD training diagram at the paper's full text width.

Coordinates are in PDF points with the origin at the lower left.
"""

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import Affine2D

from outline import outline_fonts
from common import OUT, plt, save, setup

INK, RED = "#20203a", "#d73131"
FROZEN, TRAINABLE, COMPUTE = ("#f3f3f6", "#8a9098"), ("#fbe8e8", RED), ("#fbeede", "#c8892a")
REF, TEACHER = "#878e99", "#6b7280"

W, H = 504, 151
FS = 9.0  # Minimum text size required by AAAI.
LW = 1.0  # Box and arrow strokes. AAAI asks for at least 0.5 pt.
BH = 27  # Box height.
R = 5.5  # Corner radius of the pipeline boxes.
# Darker text-only shades, at least 5:1 contrast on their backgrounds (WCAG AA is 4.5:1).
# Fills, outlines and arrows keep the original colors.
RED_TEXT, BROWN_TEXT, REF_TEXT, TEACHER_TEXT = "#b22323", "#785723", "#575d66", "#454b57"

# Columns: prompt, rollout, the three networks, and the two compute boxes.
PROMPT, ROLLOUT, NET, COMP = (3, 70), (87, 70), (175, 86), (285, 126)
# Rows: student, reference, teacher.
ROW_S, ROW_R, ROW_T = 19, 56, 90
# Extrapolation panel at the top right.
PANEL = (295, 87, 202, 59)


def box(ax, x, y, w, h, colors, radius=9.6, lw=1.8, ls="-", z=1):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw,
        facecolor=colors[0],
        edgecolor=colors[1],
        linestyle=ls,
        zorder=z,
    )
    # Draw the perimeter clockwise from the upper left to anchor the dashes.
    patch.set_transform(Affine2D().scale(1, -1).translate(0, 2 * y + h) + ax.transData)
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, bend=0, *, color=INK, lw=1.8, dashed=False, size=14):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=f"arc3,rad={bend}",
            arrowstyle="-|>",
            mutation_scale=size,
            lw=lw,
            color=color,
            zorder=5,
            linestyle=(0, (5, 3)) if dashed else "-",
        )
    )


def label(ax, x, y, text, size=13.2, color=INK, italic=False, align="left"):
    ax.text(
        x,
        y,
        text,
        fontsize=size,
        ha=align,
        va="baseline",
        color=color,
        style="italic" if italic else "normal",
        zorder=8,
    )


def two_lines(x, w, y, top, bottom):
    cx = x + w / 2
    label(AX, cx, y + 16.8, top, FS, align="center")
    label(AX, cx, y + 6.3, bottom, FS, align="center")


def extrapolation_panel():
    x0, y0, w, h = PANEL
    bg = box(AX, x0, y0, w, h, ("white", "none"), radius=4.8, lw=0, z=1.2)
    gradient = np.linspace([255, 252, 248], [245, 220, 198], 256)[None, ...] / 255
    im = AX.imshow(
        gradient,
        extent=(x0, x0 + w, y0, y0 + h),
        interpolation="bilinear",
        aspect="auto",
        zorder=1.3,
    )
    im.set_clip_path(bg)
    box(AX, x0, y0, w, h, ("none", RED), radius=4.8, lw=0.85, ls=(0, (5, 3)), z=2)

    # Centres keep the spacing ratio of the submitted figure.
    x_ref, x_target = 344.5, 443.5
    x_teacher = x_ref + (x_target - x_ref) * 54.74508816 / 139.63073048
    sigma = (x_teacher - x_ref) * 15.28556676 / 54.74508816
    half = 3.42 * sigma
    base, peak = y0 + 12.5, 13.0
    for i, (centre, c) in enumerate([(x_ref, REF), (x_teacher, TEACHER), (x_target, RED)]):
        x = centre + np.linspace(-half, half, 400)
        y = base + peak * np.exp(-0.5 * ((x - centre) / sigma) ** 2)
        AX.fill(
            np.r_[x[0], x, x[-1]],
            np.r_[base, y, base],
            facecolor=(*to_rgb(c), 0.62 if i == 0 else 0.50),
            edgecolor=c,
            lw=0.9,
            zorder=3 + i * 0.2,
        )
        AX.plot([centre] * 2, [base, base + peak], color=c, lw=0.8, ls=(0, (2.2, 2.2)), zorder=3.1 + i * 0.2)

    label(AX, (x_ref + x_target) / 2, y0 + 49, r"Extrapolate along $\mu_m-\mu_{\mathrm{ref}}$", FS, align="center")
    arrow(AX, (x_ref, y0 + 42), (x_target, y0 + 42), lw=LW, size=7)
    for x in (x_teacher, x_target):
        AX.plot([x, x], [y0 + 38, y0 + 46], color=INK, lw=0.9, zorder=6)
    label(AX, x_ref - 4, y0 + 39, "low reward", FS, BROWN_TEXT, True, "right")
    label(AX, x_target + 5, y0 + 39, "high reward", FS, BROWN_TEXT, True)
    label(AX, x_teacher, y0 + 29.5, r"$\lambda{=}1$", FS, align="center")
    label(AX, x_target, y0 + 29.5, r"$\lambda_m{>}1$", FS, align="center")
    label(AX, x_ref, y0 + 3.5, r"$\mu_{\mathrm{ref}}$", FS, REF_TEXT, align="center")
    label(AX, x_teacher, y0 + 3.5, r"$\mu_m$ (teacher)", FS, TEACHER_TEXT, align="center")
    label(AX, x_target, y0 + 3.5, r"$\tilde{\mu}$ (target)", FS, RED_TEXT, align="center")


def draw():
    global AX
    setup()
    fig = plt.figure(figsize=(W / 72, H / 72))
    AX = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H))
    AX.set_axis_off()

    # Shaded region for calibrated reward extrapolation.
    box(AX, 165, ROW_R - 7, 501 - 165 + 2, H - 2 - (ROW_R - 7), ("#fdf4f4", "none"), radius=7.5, lw=0)
    label(AX, 171, H - 11.5, "Calibrated reward extrapolation", FS, RED_TEXT, True)

    white = ("white", FROZEN[1])
    nx, nw = NET
    for dx, dy in [(9.2, 7.2), (4.6, 3.6)]:
        box(AX, nx + dx, ROW_T + dy, nw, BH, FROZEN, radius=R, lw=0.85)
    for (x, w), y, style in [
        (PROMPT, ROW_R, white),
        (ROLLOUT, ROW_R, white),
        (NET, ROW_T, FROZEN),
        (NET, ROW_R, FROZEN),
        (NET, ROW_S, TRAINABLE),
        (COMP, ROW_R, COMPUTE),
        (COMP, ROW_S, COMPUTE),
    ]:
        box(AX, x, y, w, BH, style, radius=R, lw=LW, z=2)
    extrapolation_panel()

    two_lines(*PROMPT, ROW_R, r"Prompt $c\sim\mathcal{D}_m$", r"Teacher slot $m$")
    two_lines(*ROLLOUT, ROW_R, "Student rollout", r"$z_0\rightarrow z_{j^*}$")
    two_lines(*NET, ROW_T, r"Teacher $m$ (frozen)", r"$\mu_m(z_{j^*})$")
    two_lines(*NET, ROW_R, "Reference (frozen)", r"$\mu_{\mathrm{ref}}(z_{j^*})$")
    two_lines(*NET, ROW_S, "Student (trainable)", r"$\mu_\theta(z_{j^*})$")
    two_lines(
        *COMP,
        ROW_R,
        "Compute extrapolation target",
        r"$\tilde{\mu}=\mu_{\mathrm{ref}}+\lambda_m(\mu_m-\mu_{\mathrm{ref}})$",
    )
    two_lines(*COMP, ROW_S, "Compute loss", r"$\frac{1}{2}\|\mu_\theta-\tilde{\mu}\|^2$")
    label(AX, ROLLOUT[0] + ROLLOUT[1] - 4, ROW_R + BH + 6.5, "Dense/single-point supervision", FS, INK, True, "right")

    p_right = PROMPT[0] + PROMPT[1]
    r_right = ROLLOUT[0] + ROLLOUT[1]
    n_right = NET[0] + NET[1]
    mid = ROW_R + BH / 2
    arrow(AX, (p_right, mid), (ROLLOUT[0], mid), lw=LW, size=8)
    arrow(AX, (r_right, mid + 6.5), (NET[0], ROW_T + BH / 2), -0.25, lw=LW, size=8)
    arrow(AX, (r_right, mid), (NET[0], mid), lw=LW, size=8)
    arrow(AX, (r_right, mid - 6.5), (NET[0], ROW_S + BH / 2), 0.25, lw=LW, size=8)
    arrow(AX, (n_right, ROW_T + 5), (COMP[0], ROW_R + BH - 8), -0.2, lw=LW, size=8)
    arrow(AX, (n_right, mid), (COMP[0], mid), lw=LW, size=8)
    arrow(AX, (n_right, ROW_S + BH / 2), (COMP[0], ROW_S + BH / 2), lw=LW, size=8)
    cx = COMP[0] + COMP[1] / 2
    arrow(AX, (cx, ROW_R - 0.6), (cx, ROW_S + BH + 0.6), lw=LW, size=7)
    sx = NET[0] + NET[1] / 2
    arrow(AX, (cx, ROW_S - 0.6), (sx, ROW_S - 0.6), -0.135, color=RED, lw=0.95, dashed=True, size=8)

    label(AX, 275, ROW_T - 2.5, r"$\mu_m$", FS)
    gap_mid = (n_right + COMP[0]) / 2  # Centre of the short arrows into the compute boxes.
    label(AX, gap_mid, mid - 9, r"$\mu_{\mathrm{ref}}$", FS, align="center")
    label(AX, gap_mid, ROW_S + BH / 2 + 4, r"$\mu_\theta$", FS, align="center")
    label(AX, cx + 4, ROW_S + BH + 1.8, r"$\tilde{\mu}$", FS)
    bx = (cx + sx) / 2
    AX.add_patch(plt.Rectangle((bx - 38, 2.5), 76, 11.5, fc="white", ec="none", zorder=7))
    label(AX, bx, 5.5, r"Backprop: update $\theta$", FS, RED_TEXT, align="center")

    for y, style, name in [(33, TRAINABLE, "Trainable"), (20, FROZEN, "Frozen")]:
        box(AX, 6, y, 11.6, 8.9, style, radius=2.4, lw=LW)
        label(AX, 22, y + 2.2, name, FS, "black")
    save(fig, "method_9pt", dpi=300)
    outline_fonts(OUT / "method_9pt.pdf")


if __name__ == "__main__":
    draw()
