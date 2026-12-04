#!/usr/bin/env python3
"""Show starting-phase coverage and lateral-pulse recovery counts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

PAPER = Path(__file__).resolve().parents[2]
RUN = PAPER / 'build/appendix_challenges'
METHODS = ('MIRA', 'ADD', 'DeepMimic', 'AMP')


def matrix(ax, values, cells, rows, columns, title, scale=(0, 1), color='teal'):
    upper = '#0b756b' if color == 'teal' else '#326a8a'
    cm = LinearSegmentedColormap.from_list(color, ['#f2f5f4', '#9ecac3', upper])
    ax.imshow(values, cmap=cm, vmin=scale[0], vmax=scale[1], aspect='auto')
    ax.set_title(title, loc='left', fontweight='bold', fontsize=9.8, pad=7)
    ax.set(xticks=np.arange(len(columns)), yticks=np.arange(len(rows)))
    ax.set_xticklabels(columns, fontsize=7.5)
    ax.set_yticklabels(rows, fontsize=7.8)
    ax.tick_params(which='both', length=0)
    ax.xaxis.set_ticks_position('top')
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(len(columns)+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(rows)+1)-.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=1)
    for (i, j), v in np.ndenumerate(values):
        dark = v > scale[0] + .62 * (scale[1]-scale[0])
        ax.text(j, i, cells[i][j], ha='center', va='center', fontsize=8,
                color='white' if dark else '#20373d')


def main():
    phase = json.loads((RUN/'phase.json').read_text())
    push = json.loads((RUN/'push.json').read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.02, 2.68), layout='constrained',
                              gridspec_kw=dict(width_ratios=[1.20, 1]))
    phase_rows = []
    pvals = []
    for motion in ('drop_turn3329', 'platform20', 'Backflip'):
        rows = phase[motion]
        bins = rows['MIRA']['bins']
        observed = [(v['completed'], v['n']) for v in bins]
        assert all([(v['completed'], v['n']) for v in other['bins']] == observed
                   for other in rows.values())
        phase_rows.append([f'{v}/{n}' for v, n in observed])
        pvals.append([v/n for v, n in observed])
    matrix(a, np.array(pvals), phase_rows, ['Jump Down', 'Turning Run', 'Backflip*'],
           ['0–20%', '20–40%', '40–60%', '60–80%', '80–100%'],
           'C   Suffix completion by starting phase', (.9, 1))
    a.set_xlabel('* Backflip: MIRA only. Terrain: same counts per method.', fontsize=7.3, labelpad=7)
    colors = ('#087b70', '#bd681f', '#537a9d', '#657077')
    for i, (method, color) in enumerate(zip(METHODS, colors)):
        vals = push['methods'][method]['by_level']['300']
        x = [vals['finished'], vals['recovered']]
        b.plot(x, [i-.11,i+.11], color=color, lw=1.1, alpha=.65)
        b.scatter(x[:1], [i-.11], s=28, c=color, zorder=3)
        b.scatter(x[1:], [i+.11], s=28, facecolor='white', edgecolor=color,
                  linewidth=1.4, zorder=3)
        for dx, dy in zip(x, (-.11,.11)):
            b.text(dx+1.5, i+dy, str(dx), fontsize=7.2, va='center', color=color)
    b.set_title('D   Turning Run at 300 N', loc='left', fontweight='bold', fontsize=9.8, pad=7)
    b.set_yticks(range(4), METHODS, fontsize=7.8)
    b.set_ylim(3.48,-.48)
    b.set_xlim(0, 72)
    b.set_xticks((0,16,32,48,64))
    b.set_xlabel('Trials out of 64', fontsize=7.5)
    b.tick_params(length=0, labelsize=7.5)
    b.grid(axis='x', color='#d9e2e3', lw=.65)
    b.spines[['top','left','right','bottom']].set_visible(False)
    b.scatter([], [], c='#355761', s=25, label='Finished')
    b.scatter([], [], facecolor='white', edgecolor='#355761', s=25, label='Recovered')
    b.legend(loc='upper left', frameon=False, fontsize=7.4, ncol=1, handletextpad=.35)
    archive = dict(phase=phase, lateral_pulse=push,
                   raw_data_root='PAPER/build/appendix_challenges')
    (PAPER/'results/appendix_phase_and_push.json').write_text(
        json.dumps(archive, indent=2, allow_nan=False) + "\n")
    fig.savefig(PAPER/'figures/mira_appendix_challenges.pdf')


if __name__ == '__main__':
    main()
