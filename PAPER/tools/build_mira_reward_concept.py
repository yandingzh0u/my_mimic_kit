"""Build the CVPR-style single-column geometric concept figure for MIRA."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle, Wedge
import numpy as np


OUTPUT = Path(__file__).resolve().parents[1] / 'figures/mira_reward_concept.pdf'

# Restrained, publication-grade palette modeled on clean geometric contour schematics.
INK = '#1E293B'
AXIS_COL = '#2B3A4A'
CONTOUR_COLS = ['#0B6B63', '#15827A', '#3B86B4', '#8AB5D4']
SHADE_FILL = '#D9F0EC'
SHADE_EDGE = '#0F766E'
GRAD_COL = '#B83B2A'
CONE_FILL = '#F8E6E3'
CONE_EDGE = '#C4685B'


def mira_reward_and_grad(z1: np.ndarray, z2: np.ndarray):
    """Exact smooth, nonlinear, monotone, 1-Lipschitz MIRA reward on R_{>=0}^2."""
    # f(z) = a * sqrt(c1*z1^2 + c2*z2^2 + c12*z1*z2 + eps) - b0
    # Smooth curved contours in the first quadrant, strictly increasing in both z1, z2,
    # with ||grad f||_2 <= 0.90 < 1 everywhere on R_{>=0}^2.
    a, c1, c2, c12, eps, b0 = 0.90, 0.72, 0.96, 0.24, 0.08, 2.35
    q = c1 * z1**2 + c2 * z2**2 + c12 * z1 * z2 + eps
    s = np.sqrt(q)
    f = a * s - b0
    df_dz1 = a * (c1 * z1 + 0.5 * c12 * z2) / s
    df_dz2 = a * (c2 * z2 + 0.5 * c12 * z1) / s
    # D(z) = sigmoid(-f(z)), r(z) = -log(1 - D(z)) = log(1 + exp(-f(z)))
    D = 1.0 / (1.0 + np.exp(f))
    r = np.logaddexp(0.0, -f)
    dr_dz1 = -D * df_dz1
    dr_dz2 = -D * df_dz2
    return r, dr_dz1, dr_dz2


def main() -> None:
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

    fig, ax = plt.subplots(figsize=(3.50, 2.42), facecolor='white')
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
    ax.set_xlim(-0.20, 3.24)
    ax.set_ylim(-0.28, 2.44)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')

    # --- 1. Smooth closed-arc MIRA reward contours in the first quadrant ---
    g1 = np.linspace(0.0, 2.55, 440)
    g2 = np.linspace(0.0, 2.08, 380)
    Z1, Z2 = np.meshgrid(g1, g2)
    R, _, _ = mira_reward_and_grad(Z1, Z2)

    # Representative states cleanly spaced so all 4 contours fit strictly inside axes.
    zb = np.array([1.36, 0.96])
    za = np.array([0.74, 0.52])
    r_zb, gz1, gz2 = mira_reward_and_grad(zb[0], zb[1])
    r_za, _, _ = mira_reward_and_grad(za[0], za[1])
    r_inner, _, _ = mira_reward_and_grad(0.36, 0.26)
    r_outer, _, _ = mira_reward_and_grad(1.66, 1.18)

    levels = [float(r_outer), float(r_zb), float(r_za), float(r_inner)]
    cols_asc = list(reversed(CONTOUR_COLS))
    widths_asc = [1.15, 1.38, 1.48, 1.68]

    # Gentle layered fill strictly inside the outermost curved contour (pure white outside).
    ax.contourf(
        Z1, Z2, R,
        levels=[levels[0], levels[1], levels[2], levels[3], float(R.max()) + 0.01],
        colors=['#F2F8FC', '#E7F3F8', '#DEF1EE', '#CEE9E4'],
        alpha=0.56,
        zorder=1,
    )
    ax.contour(
        Z1, Z2, R,
        levels=levels,
        colors=cols_asc,
        linewidths=widths_asc,
        zorder=3,
    )

    # --- 2. Shaded lower-error domination region {z : 0 <= z <= z_b} ---
    dom_box = Rectangle(
        (0.0, 0.0), zb[0], zb[1],
        facecolor=SHADE_FILL, edgecolor='none', alpha=0.44, zorder=2,
    )
    ax.add_patch(dom_box)
    ax.plot([zb[0], zb[0]], [0.0, zb[1]], color=SHADE_EDGE, linestyle=(0, (3.2, 2.2)),
            linewidth=0.95, zorder=4)
    ax.plot([0.0, zb[0]], [zb[1], zb[1]], color=SHADE_EDGE, linestyle=(0, (3.2, 2.2)),
            linewidth=0.95, zorder=4)

    # --- 3. Clean arrowed axes (zero ticks, zero parentheses) ---
    arrow_kw = dict(arrowstyle='-|>,head_length=4.6,head_width=2.3',
                    color=AXIS_COL, linewidth=1.05, mutation_scale=1.0, zorder=5)
    ax.add_patch(FancyArrowPatch((0.0, 0.0), (2.78, 0.0), **arrow_kw))
    ax.add_patch(FancyArrowPatch((0.0, 0.0), (0.0, 2.24), **arrow_kw))

    ax.text(2.78, -0.13, 'Position error', fontsize=8.4, color=INK, ha='right', va='top')
    ax.text(0.0, 2.29, 'Rotation error', fontsize=8.4, color=INK, ha='left', va='bottom')

    # --- 4. Origin (Zero error) & states z_a, z_b ---
    ax.scatter([0.0], [0.0], s=32, facecolor='#0B6B63', edgecolor='white',
               linewidth=0.75, zorder=8)
    ax.text(-0.04, -0.13, 'Zero error', fontsize=8.0, color='#0B6B63',
            fontweight='bold', ha='left', va='top')

    ax.scatter([za[0]], [za[1]], s=26, facecolor=SHADE_EDGE, edgecolor='white',
               linewidth=0.70, zorder=8)
    ax.text(za[0] - 0.07, za[1] - 0.06, r'$\mathbf{z}_a$', fontsize=9.0,
            color=INK, ha='right', va='top', zorder=9)

    ax.scatter([zb[0]], [zb[1]], s=28, facecolor=INK, edgecolor='white',
               linewidth=0.72, zorder=8)
    ax.text(zb[0] + 0.07, zb[1] + 0.01, r'$\mathbf{z}_b$', fontsize=9.0,
            color=INK, ha='left', va='bottom', zorder=9)

    # Exact inward MIRA gradient arrow at z_b.
    g_vec = np.array([float(gz1), float(gz2)])
    g_norm = float(np.linalg.norm(g_vec))
    assert 0.50 <= g_norm <= 1.0, f'Expected clean 0.5 <= ||grad r||_2 <= 1, got {g_norm:.3f}'
    g_end = zb + 0.56 * g_vec
    ax.add_patch(FancyArrowPatch(
        tuple(zb), tuple(g_end),
        arrowstyle='-|>,head_length=4.8,head_width=2.5',
        color=GRAD_COL, linewidth=1.48, mutation_scale=1.0, zorder=9,
    ))
    ax.text(g_end[0] - 0.06, g_end[1] - 0.09, r'$\nabla_{\mathbf{z}} r(\mathbf{z}_b)$',
            fontsize=8.0, color=GRAD_COL, ha='center', va='top', zorder=9)

    # --- 5. Zero-overlap contour & monotone-region annotations ---
    ax.text(0.98, 2.02, 'MIRA reward\ncontours', fontsize=7.5, color='#156B7A',
            ha='left', va='center', linespacing=1.12, zorder=7)
    ax.annotate(
        '', xy=(0.56, 1.44), xytext=(0.94, 1.96),
        arrowprops=dict(arrowstyle='->', color='#3B86B4', linewidth=0.75,
                        connectionstyle='arc3,rad=0.14'),
        zorder=7,
    )

    # Lower-error monotone region label placed cleanly in the open pocket above dashed line.
    ax.text(0.06, 1.15, 'Lower-error region', fontsize=6.9, color=SHADE_EDGE,
            fontweight='bold', ha='left', va='bottom', zorder=7)
    ax.text(0.06, 1.00, r'$r(\mathbf{z}_a) \geq r(\mathbf{z}_b)$', fontsize=7.8,
            color=INK, ha='left', va='bottom', zorder=7)

    # Clean inner / outer reward labels in 100% open areas (zero line crossings!).
    ax.text(0.06, 0.56, 'Higher\nreward', fontsize=7.2, color='#0B6B63',
            ha='left', va='center', linespacing=1.08, zorder=7)
    ax.text(2.26, 0.36, 'Lower\nreward', fontsize=7.4, color='#4B7A9E',
            ha='left', va='center', linespacing=1.08, zorder=7)
    ax.annotate(
        '', xy=(2.03, 0.62), xytext=(2.25, 0.45),
        arrowprops=dict(arrowstyle='->', color='#6B99BB', linewidth=0.75,
                        connectionstyle='arc3,rad=-0.12'),
        zorder=7,
    )

    # --- 6. CVPR-style zoomed geometric callout for MIRA's admissible gradient ---
    cx, cy = 2.94, 1.72
    rad = 0.58

    wedge = Wedge((cx, cy), rad, 180, 270, facecolor=CONE_FILL, edgecolor='none',
                  alpha=0.90, zorder=4)
    ax.add_patch(wedge)
    arc = Arc((cx, cy), 2 * rad, 2 * rad, angle=0, theta1=180, theta2=270,
              color=CONE_EDGE, linestyle=(0, (3.0, 2.0)), linewidth=1.05, zorder=5)
    ax.add_patch(arc)
    ax.plot([cx - rad - 0.08, cx + 0.08], [cy, cy], color='#64748B', linewidth=0.82, zorder=5)
    ax.plot([cx, cx], [cy - rad - 0.08, cy + 0.08], color='#64748B', linewidth=0.82, zorder=5)
    ax.scatter([cx], [cy], s=14, color=INK, zorder=7)

    zoom_end = (cx + rad * g_vec[0], cy + rad * g_vec[1])
    ax.add_patch(FancyArrowPatch(
        (cx, cy), zoom_end,
        arrowstyle='-|>,head_length=4.6,head_width=2.3',
        color=GRAD_COL, linewidth=1.55, mutation_scale=1.0, zorder=8,
    ))
    ax.text(cx - rad - 0.11, cy, r'$-1$', fontsize=7.2, color='#64748B',
            ha='right', va='center', zorder=7)
    ax.text(cx, cy - rad - 0.11, r'$-1$', fontsize=7.2, color='#64748B',
            ha='center', va='top', zorder=7)

    ax.text(cx - 0.30, cy + 0.34, 'MIRA gradient bound', fontsize=7.9,
            color=INK, fontweight='bold', ha='center', va='bottom', zorder=7)
    ax.text(cx - 0.30, cy + 0.16, r'$\nabla_{\mathbf{z}} r \leq \mathbf{0},\;\|\nabla_{\mathbf{z}} r\|_2 \leq 1$',
            fontsize=8.0, color=GRAD_COL, ha='center', va='bottom', zorder=7)

    ax.add_patch(FancyArrowPatch(
        (zb[0] + 0.06, zb[1] + 0.08), (cx - rad * 0.72, cy - rad * 0.56),
        arrowstyle='-|>,head_length=3.8,head_width=1.9',
        connectionstyle='arc3,rad=-0.22',
        linestyle=(0, (3.2, 2.2)),
        color=CONE_EDGE, linewidth=0.95, mutation_scale=1.0, zorder=6,
    ))

    fig.savefig(OUTPUT, bbox_inches='tight', pad_inches=0.03,
                metadata={'Title': 'MIRA reward geometry in nonnegative physical error space',
                          'CreationDate': None})
    plt.close(fig)
    print(f'Saved {OUTPUT} (exact ||grad r(z_b)||_2 = {g_norm:.3f} <= 1)')


if __name__ == '__main__':
    main()
