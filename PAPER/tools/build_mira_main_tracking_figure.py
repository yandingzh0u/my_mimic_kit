"""Build empirical tracking-error CEDs and Soccer speed/support comparison for all methods."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

from build_mira_appendix_filmstrip import digest
from build_mira_experiments import GENERATED, PAPER
from build_mira_supplement import AUDIT, support_labels

sys.path.insert(0, str(PAPER / 'tools/evaluation'))
from build_mira_precision import COLS, METHODS as PPO_METHODS, THRESHOLDS, data_by_motion


ROOT = PAPER.parent
AUDIT_WM = PAPER / 'build/mira_motion_metric_audit_wm'
OUTPUT = PAPER / 'figures/mira_main_tracking_quality.pdf'
OUTPUT_PNG = PAPER / 'figures/mira_main_tracking_quality.png'
MOTION = 'soccer_cmu_10_02'
WIDTH, HEIGHT = 7.125, 2.94

FIVE_MOTIONS = ('sofa003', 'carry_box', 'soccer_cmu_10_02', 'drop_turn3329', 'platform20')
MATCHED_STEPS = {
    'sofa003': 171,
    'carry_box': 197,
    'soccer_cmu_10_02': 129,
    'drop_turn3329': 86,
    'platform20': 88,
}
WM_DIRS = {
    'MIRA': {
        'sofa003': 'output/mira_wm_sofa003_400_4096_seed0',
        'carry_box': 'output/mira_wm_carry_box_400_4096_seed0',
        'soccer_cmu_10_02': 'output/mira_wm_soccer_cmu_10_02_400_4096_seed0',
        'drop_turn3329': 'output/mira_wm_drop_turn3329_400_4096_seed0',
        'platform20': 'output/mira_wm_platform20_400_4096_seed0',
    },
    'SuperMimic': {
        m: f'output/supermimic_gaussian_{m}_400_4096_seed0' for m in FIVE_MOTIONS
    },
}

BASELINES = ('AMP', 'DeepMimic', 'ADD', 'SuperMimic')
CED_SPECS = (
    ('Root position', 'cm', 'root_pos_err', 100., 10.),
    ('Body position', 'cm', 'body_pos_err', 100., 6.),
    ('Root rotation', 'deg', 'root_rot_err', 180 / np.pi, 10.),
)
PALETTE = {
    'Reference': '#1E293B',
    'AMP': '#64748B',
    'DeepMimic': '#2563EB',
    'ADD': '#D95F02',
    'SuperMimic': '#7C3AED',
    'MIRA': '#0F766E',
}
STYLES = {
    'Reference': (0, (3.4, 1.8)),
    'AMP': (0, (1.4, 1.4)),
    'DeepMimic': '-.',
    'ADD': (0, (4.8, 1.8)),
    'SuperMimic': (0, (2.4, 1.3)),
    'MIRA': '-',
}
INK, MUTED, GRID, SUBTLE_BG = '#0F172A', '#475569', '#E2E8F0', '#F8FAFC'


def read_ced():
    recordings = list(data_by_motion(retain_trials=True))
    ppo_by_motion = {motion: trials for motion, trials in recordings}
    result = []
    for title, unit, key, factor, limit in CED_SPECS:
        selected = round(THRESHOLDS[key] * factor, 12)
        thresholds = np.linspace(0., limit, 601)
        if np.count_nonzero(thresholds == selected) != 1:
            raise ValueError(f'The CED threshold grid must include {selected} {unit}')
        per_motion = {m: [] for m in (*BASELINES, 'MIRA')}
        for motion in FIVE_MOTIONS:
            # PPO baselines (AMP, DeepMimic, ADD)
            trials = ppo_by_motion[motion]
            col_i = COLS.index(key)
            for bname in ('AMP', 'DeepMimic', 'ADD'):
                m_idx = PPO_METHODS.index(bname)
                vals = np.sort(trials[m_idx, ..., col_i].reshape(-1))
                per_motion[bname].append(100 * np.searchsorted(vals, thresholds / factor, side='left') / vals.size)
            # World-model methods (SuperMimic, MIRA)
            steps = MATCHED_STEPS[motion]
            for wname in ('SuperMimic', 'MIRA'):
                ts = np.load(ROOT / WM_DIRS[wname][motion] / 'eval_phase0/timeseries.npz', allow_pickle=True)
                names = [str(x) for x in ts['tracking_error_names']]
                vals = np.sort(ts['tracking_error'][:steps, :, names.index(key)].reshape(-1))
                per_motion[wname].append(100 * np.searchsorted(vals, thresholds / factor, side='left') / vals.size)
        curves = {m: np.mean(per_motion[m], axis=0) for m in per_motion}
        result.append((title, unit, thresholds, selected, curves))
    return result


def read_soccer():
    quality = json.loads((GENERATED / 'mira_supplement_results.json').read_text())['motion_quality']
    protocol = quality['protocol']
    steps = quality['steps'][MOTION]
    episodes = protocol['episodes_per_motion_and_method']
    runs = {}
    reference = None

    def load_trace(path: Path):
        nonlocal reference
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
            if reference is None:
                reference = ref
            return (speed('body'), ground.mean(axis=1) >= .5)

    for method in ('AMP', 'DeepMimic', 'ADD'):
        path = AUDIT / f'{MOTION}_{method}.npz'
        if digest(path) != quality['sources'][MOTION][method]['sha256']:
            raise ValueError(f'Soccer trace provenance mismatch: {path}')
        runs[method] = load_trace(path)
    for method in ('SuperMimic', 'MIRA'):
        runs[method] = load_trace(AUDIT_WM / f'{MOTION}_{method}.npz')
    return {'Reference': reference, **runs}, steps / 60, 60


def apply_line_style(name):
    return {
        'color': PALETTE[name],
        'linestyle': STYLES[name],
        'linewidth': 1.95 if name == 'MIRA' else 1.35 if name in ('Reference', 'SuperMimic') else 1.18,
        'zorder': 7 if name == 'MIRA' else 6 if name == 'SuperMimic' else 5 if name == 'Reference' else 3,
    }


def comparison_panel(fig, ceds):
    left, width, gap = .52, .985, .175
    shared = None
    for i, (title, units, thresholds, selected, curves) in enumerate(ceds):
        x = left + i * (width + gap)
        ax = fig.add_axes([x / WIDTH, .162, width / WIDTH, .545], sharey=shared)
        if shared is None:
            shared = ax
        ax.set_facecolor('white')
        ax.set(xlim=(0, thresholds[-1]), xticks=(0, selected, thresholds[-1]),
               ylim=(0, 104), yticks=(0, 25, 50, 75, 100))
        ax.set_title(title, fontsize=8.3, weight='bold', color=INK, pad=5.5)
        ax.set_xlabel(f'Threshold [{units}]', fontsize=7.4, labelpad=3.0, color=INK)
        ax.tick_params(axis='both', pad=2.5, labelsize=7.1)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        if i == 0:
            ax.set_ylabel('Frames below threshold', fontsize=7.7, labelpad=3.0, color=INK)
        else:
            ax.tick_params(axis='y', labelleft=False, left=False)
            ax.spines['left'].set_visible(False)
        ax.grid(axis='y', color=GRID, linewidth=.55)
        ax.axvline(selected, color='#94A3B8', linestyle=(0, (2.2, 2.0)), linewidth=.75, zorder=2)

        ax.fill_between(thresholds, curves['MIRA'], 0, step='post',
                        color=PALETTE['MIRA'], alpha=0.065, zorder=1)
        for method in ('AMP', 'DeepMimic', 'ADD', 'SuperMimic', 'MIRA'):
            ax.step(thresholds, curves[method], where='post', **apply_line_style(method))

        j = np.flatnonzero(thresholds == selected).item()
        best = max(BASELINES, key=lambda method: curves[method][j])
        for method in (best, 'MIRA'):
            ax.scatter(selected, curves[method][j], s=16 if method == 'MIRA' else 13,
                       color=PALETTE[method], edgecolor='white', linewidth=.55, zorder=8)
        gain = round(curves['MIRA'][j], 1) - round(curves[best][j], 1)
        ax.text(0.965, 0.055, f'{curves["MIRA"][j]:.1f}%', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=6.8, weight='bold', color='#0F766E',
                bbox=dict(boxstyle='round,pad=0.18,rounding_size=0.16',
                          facecolor='#E6F4F1', edgecolor='#99D6CE', linewidth=0.60),
                zorder=9)
        print(f'{title} at {selected:g} {units}: MIRA={curves["MIRA"][j]:.2f}%, '
              f'SuperMimic={curves["SuperMimic"][j]:.2f}%, best_base={best} ({curves[best][j]:.2f}%); {gain:+.1f} pp')


def soccer_panel(fig, runs, duration, hz):
    left, width = 4.50 / WIDTH, 2.54 / WIDTH
    speed_axis = fig.add_axes([left, .505, width, .225])
    foot_axis = fig.add_axes([left, .162, width, .265], sharex=speed_axis)

    speed_axis.axvspan(1.50, duration, color='#F1F5F9', zorder=0)
    foot_axis.axvspan(1.50, duration, color='#F1F5F9', zorder=0)

    strip_order = ('Reference', 'MIRA', 'SuperMimic', 'ADD', 'DeepMimic', 'AMP')
    for name in ('AMP', 'DeepMimic', 'ADD', 'SuperMimic', 'Reference', 'MIRA'):
        speed, _ = runs[name]
        times = (np.arange(speed.size) + .5) / 30
        speed_axis.plot(times, speed, **apply_line_style(name))

    for i, name in enumerate(strip_order):
        _, contact = runs[name]
        for j, y in enumerate((4.5 - i * 0.78, -1.6 - i * 0.78)):
            foot_axis.axhline(y, color='#E8EEF2', linewidth=2.0, zorder=1)
            edges = np.diff(np.r_[False, contact[:, j], False].astype(np.int8))
            start, stop = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            foot_axis.hlines(np.full(start.size, y), start / hz, stop / hz,
                             color=PALETTE[name],
                             linewidth=2.35 if name in ('MIRA', 'Reference') else 1.70,
                             zorder=4 if name == 'MIRA' else 3)

    speed_axis.set(ylim=(0, 2.75))
    speed_axis.set_ylabel('Root speed [m/s]', fontsize=7.5, labelpad=3.0, color=INK)
    speed_axis.yaxis.set_major_locator(MultipleLocator(.5))
    speed_axis.tick_params(axis='x', labelbottom=False, bottom=False)
    speed_axis.tick_params(axis='y', labelsize=7.0, pad=2.2)
    speed_axis.grid(axis='y', color=GRID, linewidth=.55)

    foot_axis.axhline(-0.45, color='#CBD5E1', linewidth=.6, linestyle='-', zorder=2)
    foot_axis.set(yticks=[2.55, -3.55], yticklabels=['Left foot', 'Right foot'],
                  ylim=(-6.2, 5.2), xlim=(0, duration))
    foot_axis.set_xlabel('Reference time [s]', fontsize=7.4, labelpad=3.0, color=INK)
    foot_axis.tick_params(axis='y', length=0, pad=5, labelsize=7.3, colors=INK)
    foot_axis.tick_params(axis='x', labelsize=7.0, pad=2.5)
    foot_axis.xaxis.set_major_locator(MultipleLocator(.5))
    foot_axis.grid(axis='x', color=GRID, linewidth=.50)
    foot_axis.spines['left'].set_visible(False)
    foot_axis.text(0.0, 1.05, 'Foot support: Ref., MIRA, SuperMimic, ADD, DM, AMP',
                   transform=foot_axis.transAxes, va='bottom', ha='left',
                   fontsize=6.4, color=MUTED)


def main():
    ceds = read_ced()
    runs, duration, hz = read_soccer()
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.0, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#94A3B8',
        'axes.axisbelow': True, 'axes.labelcolor': INK, 'axes.titlesize': 8.4,
        'axes.linewidth': .60, 'grid.color': GRID, 'grid.linewidth': .55,
        'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.color': MUTED,
        'ytick.color': MUTED, 'savefig.facecolor': 'white',
    })
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor='white')

    legend_order = ('MIRA', 'SuperMimic', 'ADD', 'DeepMimic', 'AMP', 'Reference')
    handles = [Line2D([], [], label=name, **apply_line_style(name)) for name in legend_order]
    leg = fig.legend(
        handles=handles, loc='upper center', bbox_to_anchor=(.50, .988),
        ncols=len(handles), frameon=True, fancybox=True,
        facecolor=SUBTLE_BG, edgecolor=GRID, framealpha=1.0,
        fontsize=7.3, borderpad=0.34, handlelength=1.65, handletextpad=.45, columnspacing=1.18,
    )
    leg.get_frame().set_linewidth(0.75)

    fig.text(.014, .855, '(a) Cumulative tracking error distributions',
             va='top', color=INK, weight='bold', fontsize=8.7)
    fig.text(3.98 / WIDTH, .855, '(b) Soccer: root speed and foot support',
             va='top', color=INK, weight='bold', fontsize=8.7)
    fig.add_artist(Line2D([3.86 / WIDTH] * 2, [.08, .855], transform=fig.transFigure,
                          color=GRID, linewidth=.85))

    comparison_panel(fig, ceds)
    soccer_panel(fig, runs, duration, hz)

    fig.savefig(OUTPUT, metadata={'Title': 'MIRA tracking accuracy and soccer timing', 'CreationDate': None})
    fig.savefig(OUTPUT_PNG, dpi=220)
    plt.close(fig)
    print(f'Saved {OUTPUT}')


if __name__ == '__main__':
    main()
