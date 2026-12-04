#!/usr/bin/env python3
"""Plot the recorded five-motion P95 tracking errors against the best baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


PAPER = Path(__file__).resolve().parents[2]
METRICS = (
    'Root position', 'Root rotation', 'Body position', 'Body rotation',
    'Joint velocity', 'Root linear velocity', 'Root angular velocity',
)
BASELINES = ('ADD', 'AMP', 'DeepMimic')


def build(source: Path, output: Path) -> None:
    summary = json.loads(source.read_text())
    nominal = summary['nominal_five_motion_macro']
    expected_columns = [
        'root_pos_err', 'root_rot_err', 'body_pos_err', 'body_rot_err',
        'dof_vel_err', 'root_vel_err', 'root_ang_vel_err',
    ]
    if nominal['columns'] != expected_columns:
        raise ValueError(f'Unexpected ERR column order: {nominal["columns"]}')
    p95 = summary['instantaneous_error_quantiles']['P95']
    means = p95['means']
    if len(p95['per_motion']) != 5 or any(len(means[m]) != len(METRICS) for m in ('MIRA', *BASELINES)):
        raise ValueError('Expected the five matched motion rollouts and seven errors per method')

    baselines = [min(BASELINES, key=lambda method: means[method][i]) for i in range(len(METRICS))]
    gains = [100 * (1 - value / means[baseline][i])
             for i, (value, baseline) in enumerate(zip(means['MIRA'], baselines))]
    strongest = max(range(len(gains)), key=gains.__getitem__)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    ink, muted, teal, highlight = '#202931', '#526269', '#3f7781', '#164b55'
    fig, ax = plt.subplots(figsize=(7.10, 3.32))
    fig.subplots_adjust(left=.238, right=.812, top=.852, bottom=.182)
    rows = range(len(METRICS))
    ax.barh(rows, gains, height=.53,
            color=[highlight if i == strongest else teal for i in rows], zorder=2)
    ax.set(xlim=(0, 52), ylim=(6.58, -.58), xticks=(0, 10, 20, 30, 40, 50), yticks=())
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='x', labelsize=8, length=0, pad=4, colors=muted)
    ax.set_axisbelow(True)
    ax.grid(axis='x', lw=.55, color='#dbe2e4')
    ax.axvline(0, lw=.8, color='#64757a', zorder=1, clip_on=False)
    ax.set_xlabel('Reduction in P95 tracking error', fontsize=9, color=ink, labelpad=7)

    row_coordinates = ax.get_yaxis_transform()
    for i, (metric, value, baseline) in enumerate(zip(METRICS, gains, baselines)):
        emphasized = i == strongest
        ax.text(-.035, i, metric, transform=row_coordinates, ha='right', va='center',
                fontsize=9, color=ink, weight='bold' if emphasized else 'normal')
        ax.text(value + 1.05, i, f'{value:.1f}%', ha='left', va='center', fontsize=9,
                color=highlight, weight='bold')
        ax.text(1.145, i, baseline, transform=row_coordinates, ha='center', va='center',
                fontsize=8.5, color=muted)
    ax.text(1.145, 1.10, 'Strongest baseline', transform=ax.transAxes, ha='center',
            va='center', fontsize=8.3, color=muted, weight='bold')
    ax.plot([1.025, 1.025], [-.4, 6.4], transform=row_coordinates,
            color='#dbe2e4', lw=.65, clip_on=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={'Title': 'P95 tracking error reduction', 'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=PAPER / 'results/appendix_tracking_errors.json')
    parser.add_argument('--output', type=Path, default=PAPER / 'figures/mira_p95_error_reduction.pdf')
    args = parser.parse_args()
    build(args.source, args.output)
