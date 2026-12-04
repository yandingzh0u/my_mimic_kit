"""Build empirical tracking-error CEDs and the Soccer speed/support comparison."""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

from build_mira_appendix_filmstrip import digest
from build_mira_experiments import GENERATED, METHODS, PAPER
from build_mira_supplement import AUDIT, support_labels

# The evaluator package imports Torch eagerly; the recorded-data loader does not.
sys.path.insert(0, str(PAPER / 'tools/evaluation'))
from build_mira_precision import COLS, METHODS as MATCHED_METHODS, THRESHOLDS, data_by_motion


OUTPUT = PAPER / 'figures/mira_main_tracking_quality.pdf'
MOTION = 'soccer_cmu_10_02'
WIDTH, HEIGHT = 7.125, 2.88
BASELINES = tuple(method for method in METHODS if method != 'MIRA')
CED_SPECS = (
    ('Root position', 'cm', 'root_pos_err', 100., 10.),
    ('Body position', 'cm', 'body_pos_err', 100., 6.),
    ('Root rotation', 'deg', 'root_rot_err', 180 / np.pi, 10.),
)
PALETTE = {
    'Reference': '#283238', 'AMP': '#6B7280', 'DeepMimic': '#3B6998',
    'ADD': '#C25E00', 'MIRA': '#0F766E',
}
STYLES = {'Reference': (0, (4, 2)), 'AMP': ':', 'DeepMimic': '-.',
          'ADD': (0, (5, 2)), 'MIRA': '-'}
INK, MUTED, GRID = '#243238', '#536469', '#DCE5E7'


def read_ced():
    recordings = list(data_by_motion(retain_trials=True))
    if len(recordings) != 5 or set(MATCHED_METHODS) != set(METHODS):
        raise ValueError('Expected the four methods on five matched tracking motions')
    result = []
    for title, unit, key, factor, limit in CED_SPECS:
        selected = round(THRESHOLDS[key] * factor, 12)
        thresholds = np.linspace(0., limit, 601)
        if np.count_nonzero(thresholds == selected) != 1:
            raise ValueError(f'The CED threshold grid must include {selected} {unit}')
        per_motion = []
        for _, trials in recordings:
            values = trials[..., COLS.index(key)].reshape(len(MATCHED_METHODS), -1)
            sorted_errors = np.sort(values, axis=1)
            # Strict threshold, as in the precision table. Average each motion
            # first, then give all five motions equal weight.
            per_motion.append([100 * np.searchsorted(errors, thresholds / factor, side='left') / errors.size
                               for errors in sorted_errors])
        curves = dict(zip(MATCHED_METHODS, np.mean(per_motion, axis=0), strict=True))
        result.append((title, unit, thresholds, selected, curves))
    return result


def read_soccer():
    quality = json.loads((GENERATED / 'mira_supplement_results.json').read_text())['motion_quality']
    protocol = quality['protocol']
    steps = quality['steps'][MOTION]
    episodes = protocol['episodes_per_motion_and_method']
    if episodes != 256 or protocol['aligned_start'] != 'phase0':
        raise ValueError('Expected 256 Soccer rollouts aligned at phase zero')
    runs = {}
    reference = None
    for method in METHODS:
        path = AUDIT / f'{MOTION}_{method}.npz'
        if digest(path) != quality['sources'][MOTION][method]['sha256']:
            raise ValueError(f'Soccer trace provenance mismatch: {path}')
        with np.load(path) as trace:
            hz = int(trace['hz'])
            active = trace['active'][:steps + 1]
            if hz != 60 or active.shape != (steps + 1, episodes) or not active.all():
                raise ValueError(f'Unexpected Soccer evaluation window: {path}')
            plant, ground = support_labels(trace, steps, hz, protocol)

            def speed(key):
                xy = trace[key][:steps + 1:2, :, 0, :2].astype(np.float64)
                return 30 * np.linalg.norm(np.diff(xy, axis=0), axis=-1).mean(axis=1)

            ref = (speed('ref_body'), plant.mean(axis=1) >= .5)
            if reference is not None and not all(np.array_equal(a, b) for a, b in zip(ref, reference)):
                raise ValueError(f'Soccer references differ across methods: {path}')
            reference = ref
            runs[method] = (speed('body'), ground.mean(axis=1) >= .5)
    return {'Reference': reference, **runs}, steps / hz, hz


def apply_line_style(name):
    return {'color': PALETTE[name], 'linestyle': STYLES[name],
            'linewidth': 1.65 if name == 'MIRA' else 1.12,
            'zorder': 5 if name == 'MIRA' else 4 if name == 'Reference' else 3}


def comparison_panel(fig, ceds):
    left, width, gap = .515, .975, .166
    shared = None
    for i, (title, units, thresholds, selected, curves) in enumerate(ceds):
        x = left + i * (width + gap)
        ax = fig.add_axes([x / WIDTH, .240, width / WIDTH, .488], sharey=shared)
        if shared is None:
            shared = ax
        ax.set(title=title, xlabel=f'Threshold [{units}]',
               xlim=(0, thresholds[-1]), xticks=(0, selected, thresholds[-1]),
               ylim=(0, 103), yticks=(0, 25, 50, 75, 100))
        ax.xaxis.label.set_fontsize(7)
        ax.tick_params(axis='both', pad=2.4, labelsize=7.2)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        if i == 0:
            ax.set_ylabel('Frames below threshold', fontsize=7.8, labelpad=2)
        else:
            ax.tick_params(axis='y', labelleft=False, left=False)
            ax.spines['left'].set_visible(False)
        ax.grid(axis='y')
        ax.axvline(selected, color='#829498', linestyle=(0, (2, 2)), linewidth=.65, zorder=2)
        for method in (*BASELINES, 'MIRA'):
            ax.step(thresholds, curves[method], where='post', **apply_line_style(method))
        j = np.flatnonzero(thresholds == selected).item()
        best = max(BASELINES, key=lambda method: curves[method][j])
        for method in (best, 'MIRA'):
            ax.scatter(selected, curves[method][j], s=11, color=PALETTE[method],
                       edgecolor='white', linewidth=.35, zorder=6)
        gain = round(curves['MIRA'][j], 1) - round(curves[best][j], 1)
        fig.text((x + width / 2) / WIDTH, .080, f'{gain:+.1f} pp', ha='center', va='bottom',
                 fontsize=8.2, weight='bold', color=PALETTE['MIRA'])
        difference = curves['MIRA'] - np.maximum.reduce([curves[method] for method in BASELINES])
        print(f'{title} at {selected:g} {units}: {curves["MIRA"][j]:.4f}% MIRA, '
              f'{curves[best][j]:.4f}% {best}; {gain:+.4f} pp. '
              f'Minimum MIRA advantage over displayed range: {difference.min():+.4f} pp.')
    fig.text((left + (3 * width + 2 * gap) / 2) / WIDTH, .019, 'Gain over best baseline at marked threshold',
             va='bottom', ha='center', fontsize=7.3, color=MUTED)


def soccer_panel(fig, runs, duration, hz):
    left, width = 4.535 / WIDTH, 2.520 / WIDTH
    speed_axis = fig.add_axes([left, .560, width, .221])
    foot_axis = fig.add_axes([left, .166, width, .295], sharex=speed_axis)
    names = ('Reference', *BASELINES, 'MIRA')
    for i, name in enumerate(names):
        speed, contact = runs[name]
        times = (np.arange(speed.size) + .5) / 30
        speed_axis.plot(times, speed, **apply_line_style(name))
        for j, y in enumerate((4 - i, -2 - i)):
            foot_axis.axhline(y, color='#EAF0F1', linewidth=2.5, zorder=1)
            edges = np.diff(np.r_[False, contact[:, j], False].astype(np.int8))
            start, stop = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            foot_axis.hlines(np.full(start.size, y), start / hz, stop / hz, color=PALETTE[name],
                             linewidth=2.6 if name == 'MIRA' else 1.85, zorder=3)
    speed_axis.set(ylabel='Root speed [m/s]', ylim=(0, None))
    speed_axis.yaxis.set_major_locator(MultipleLocator(.5))
    speed_axis.tick_params(axis='x', labelbottom=False, bottom=False)
    speed_axis.grid(axis='y')
    foot_axis.set(yticks=[2, -4], yticklabels=['Left foot', 'Right foot'],
                  ylim=(-7.0, 4.98), xlim=(0, duration), xlabel='Reference time [s]')
    foot_axis.tick_params(axis='y', length=0, pad=5, labelsize=7.55)
    foot_axis.xaxis.set_major_locator(MultipleLocator(.5))
    foot_axis.grid(axis='x')
    foot_axis.spines['left'].set_visible(False)
    foot_axis.text(0, 1.105, 'Foot support', transform=foot_axis.transAxes, va='bottom',
                   fontsize=7.8, color=INK, weight='bold')


def main():
    ceds = read_ced()
    runs, duration, hz = read_soccer()
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.0, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#85969A',
        'axes.axisbelow': True, 'axes.labelcolor': INK, 'axes.titlesize': 9.0,
        'axes.linewidth': .55, 'grid.color': GRID, 'grid.linewidth': .60,
        'xtick.major.size': 2.35, 'ytick.major.size': 2.35, 'xtick.color': MUTED,
        'ytick.color': MUTED, 'savefig.facecolor': 'white',
    })
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor='white')
    fig.text(.014, .975, '(a)  Cumulative tracking errors', va='top', color=INK, weight='bold', fontsize=9.4)
    fig.text(4.04 / WIDTH, .975, '(b)  Soccer: speed and support', va='top', color=INK,
             weight='bold', fontsize=9.4)
    handles = [Line2D([], [], label=name, **apply_line_style(name)) for name in ('MIRA', *BASELINES, 'Reference')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.529, .858),
               ncols=len(handles), frameon=False, fontsize=7.6, borderpad=0,
               handlelength=1.6, handletextpad=.46, columnspacing=1.55)
    fig.add_artist(Line2D([3.91 / WIDTH] * 2, [.142, .805], transform=fig.transFigure,
                         color=GRID, linewidth=.75))
    comparison_panel(fig, ceds)
    soccer_panel(fig, runs, duration, hz)
    fig.savefig(OUTPUT, metadata={'Title': 'MIRA tracking accuracy and soccer timing', 'CreationDate': None})
    plt.close(fig)
    print(f'{OUTPUT}: 3 empirical CEDs and 4 matched Soccer traces; {WIDTH:.3f} × {HEIGHT:.3f} in')


if __name__ == '__main__':
    main()
