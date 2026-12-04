#!/usr/bin/env python3
"""Plot paired Soccer reset offsets from frozen-policy evaluations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

PAPER = Path(__file__).resolve().parents[2]
ROOT = PAPER / 'build/appendix_soccer_offsets'
METHODS = ['MIRA', 'ADD', 'DeepMimic', 'AMP', 'guide']
RADII = np.array([0, .015, .03, .06, .09])


def main():
    records = [json.loads((ROOT / m / 'summary.json').read_text()) for m in METHODS]
    offsets = np.array(records[0]['offset_protocol']['offsets_m'])
    for d in records:
        np.testing.assert_allclose(d['offset_protocol']['offsets_m'], offsets)
        assert d['offset_protocol']['train_radius_m'] == .03
    selector = [np.isclose(np.linalg.norm(offsets, axis=1), r) for r in RADII]
    counts = np.array([[sum(x['success'] for x, use in zip(d['episodes'], mask) if use)
                        for mask in selector] for d in records])
    total = np.array([mask.sum() for mask in selector])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.03, 2.36), layout='constrained',
                              gridspec_kw=dict(width_ratios=[1.37, 1]))
    colors = LinearSegmentedColormap.from_list('coverage', ['#f3f5f3', '#8ac8bf', '#086c64'])
    rates = counts / total
    a.imshow(rates, cmap=colors, vmin=0, vmax=1, aspect='auto')
    a.set_xticks(range(5), ('0', '1.5', '3', '6', '9'), fontsize=8)
    a.xaxis.set_ticks_position('top')
    a.set_yticks(range(5), ('MIRA', 'ADD', 'DeepMimic', 'AMP', 'Guide'), fontsize=8)
    a.set_title('A   Valid shots by offset radius [cm]', loc='left', fontsize=10, weight='bold', pad=7)
    a.axvline(2.5, color='#26424a', linestyle='--', linewidth=1.1)
    for (i, j), n in np.ndenumerate(counts):
        a.text(j, i, f'{n}/{total[j]}', color='white' if rates[i,j] > .7 else '#253e43',
               ha='center', va='center', fontsize=8)
    a.set_xticks(np.arange(6)-.5, minor=True)
    a.set_yticks(np.arange(6)-.5, minor=True)
    for ax in (a, b):
        ax.spines[['top','right','bottom','left']].set_visible(False)
    a.grid(which='minor', color='white', linewidth=.8)
    a.tick_params(which='both', length=0)
    a.annotate('within training radius', (.2,-.10), xycoords='axes fraction',
               va='top', ha='center', fontsize=7.4, color='#38575b')
    a.annotate('outside training radius', (.80,-.10), xycoords='axes fraction',
               va='top', ha='center', fontsize=7.4, color='#38575b')
    pick = selector[-1]
    directions = np.unique(np.round(offsets[pick], 8), axis=0)
    angles = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2 * np.pi)
    ordered = np.argsort(np.rint(angles / (np.pi/4)).astype(int) % 8)
    directions = directions[ordered]
    by_direction = {}
    for idx, color, sym, shift, label in ((0, '#087b70', 'o', -.11, 'MIRA'),
                                            (4, '#7661a4', 'D', .11, 'Guide')):
        vals = []
        for v in directions:
            mask = np.isclose(offsets, v, atol=1e-7).all(axis=1)
            ang = [x['direction_deg'] for x, use in zip(records[idx]['episodes'], mask) if use and x['success']]
            vals.append(np.median(ang))
        by_direction[METHODS[idx]] = vals
        b.scatter(np.arange(8)+shift, vals, color=color, marker=sym, s=24, label=label, zorder=3)
    b.set_title('B   Ball heading error at 9 cm', loc='left', fontsize=10, weight='bold', pad=7)
    b.set_xticks(range(8), ('0°','45°','90°','135°','180°','225°','270°','315°'), fontsize=6.7)
    b.set_xlabel('Offset direction in world XY', fontsize=8)
    b.set_ylabel('Median angle [deg]', fontsize=8)
    b.grid(axis='y', color='#d9e2e3', linewidth=.65)
    b.set_xlim(-.5,7.5)
    b.tick_params(length=0, labelsize=7.3)
    b.set_ylim(bottom=0)
    b.legend(ncol=2, frameon=False, loc='upper left', fontsize=8, borderaxespad=.2)
    fig.savefig(PAPER/'figures/mira_appendix_soccer_offsets.pdf')
    report = dict(
        measured_radii_m=RADII.tolist(),
        training_reset_radius_m=.03,
        repeated_lanes_per_offset=int(selector[0].sum()),
        directions_deg_at_nonzero_radius=list(range(0, 360, 45)),
        trials_per_radius=total.tolist(),
        methods={m: dict(successes_per_radius=counts[i].tolist(),
                         checkpoint_sha256=records[i]['model_sha256'],
                         completion=records[i]['completed'])
                 for i, m in enumerate(METHODS)},
        median_ball_heading_error_deg_at_9cm=by_direction,
        raw_data_root='PAPER/build/appendix_soccer_offsets',
    )
    (PAPER/'results/soccer_ball_offset_grid.json').write_text(json.dumps(report, indent=2) + "\n")


if __name__ == '__main__':
    main()
