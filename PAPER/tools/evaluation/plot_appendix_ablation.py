#!/usr/bin/env python3
"""Render matched Backflip errors as signed per-metric changes."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

PAPER = Path(__file__).resolve().parents[2]
COLS = ['Root\npos.', 'Root\nrot.', 'Body\npos.', 'Body\nrot.', 'Joint\nvel.', 'Root\nvel.', 'Root ang.\nvel.']
VARIANTS = {'signed': 'Signed weights', 'no_sqrt': r'No $\sqrt{d_g}$ scaling',
            'no_b': 'No diagonal normalization'}


def main():
    data = json.loads((PAPER/'generated/mira_supplement_results.json').read_text())['ablations']
    fig, axes = plt.subplots(2, 1, figsize=(7.02, 3.12), layout='constrained')
    fig.set_constrained_layout_pads(h_pad=.10)
    cmap = ListedColormap(['#d8ecea', '#f1f4f3', '#fae8cd', '#f5c894', '#e99a6d', '#9b4428'])
    norm = BoundaryNorm([-100, -2, 5, 25, 60, 125, np.inf], cmap.N, clip=True)
    for ax, n, keys in zip(axes, ('60', '26'), (('signed', 'no_sqrt'), tuple(VARIANTS))):
        vals = np.array([data[k]['windows'][n] for k in keys])
        rel = 100 * (vals / np.asarray(data['mira']['windows'][n]) - 1)
        ax.imshow(rel, aspect='auto', cmap=cmap, norm=norm, interpolation='nearest')
        ax.set_title(f'Steps 1–{n}', loc='left', fontsize=10.5, weight='bold', pad=7)
        ax.set_xticks(range(7), COLS, fontsize=8)
        ax.set_yticks(range(len(keys)), [VARIANTS[k] for k in keys], fontsize=8)
        ax.tick_params(length=0)
        for line in ax.spines.values():
            line.set_visible(False)
        ax.set_xticks(np.arange(8)-.5, minor=True)
        ax.set_yticks(np.arange(len(keys)+1)-.5, minor=True)
        ax.grid(which='minor', color='white', linewidth=1.5)
        ax.tick_params(which='minor', length=0)
        for (row, col), x in np.ndenumerate(rel):
            ax.text(col, row, f'{x:+.0f}%', ha='center', va='center',
                    fontsize=8.5, color='white' if x >= 125 else '#233437')
    fig.savefig(PAPER/'figures/mira_appendix_ablation_effects.pdf')


if __name__ == '__main__':
    main()
