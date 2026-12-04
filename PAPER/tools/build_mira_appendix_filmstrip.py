"""Lay out the six benchmark motions using verified Isaac Lab RGB captures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


PAPER = Path(__file__).resolve().parents[1]
CAPTURES = PAPER / 'artifacts/screenshots'
FRESH = CAPTURES / 'mira_appendix_20261204'
BUILD = PAPER / 'build/appendix_render_20261204'
OUTPUT = PAPER / 'figures/mira_appendix_sim_frames.pdf'

# One crop per motion preserves the displayed scale throughout its sequence.
# The three numbers are the crop center (x, y) and width in image fractions.
MOTIONS = (
    ('Sofa Sit', 'samp_sofa003', FRESH / 'sofa', (.50, .53, .94), 6),
    ('Box Carry', 'continuous_box_transport', FRESH / 'carry', (.47, .50, .84), 6),
    ('Soccer', 'cmu_10_02_physics', CAPTURES / 'mira_20261124_soccer', (.54, .50, .83), 6),
    ('Backflip', 'backflip', CAPTURES / 'mira_20261121_backflip', (.50, .50, .88), 12),
    ('Jump Down', 'drop_turn3329', FRESH / 'drop', (.50, .525, .85), 6),
    ('Turning Run', 'platform20', FRESH / 'turn', (.50, .46, .79), 6),
)
W, ASPECT = 7.125, 1.35
GAP, SECTION_GAP, LABEL_H = .024, .12, .185
TILE_W = (W - 5 * GAP) / 6
TILE_H = TILE_W / ASPECT
H = 7 * TILE_H + 6 * LABEL_H + 5 * SECTION_GAP + GAP + .018


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(directory: Path, motion: str, expected_frames: int) -> dict:
    meta = json.loads((directory / 'metadata.json').read_text())
    if (
        meta['motion'] != motion
        or meta['renderer'] != 'Isaac Lab / Isaac Sim RGB camera'
        or not meta['actual_policy_rollout']
        or not meta['deterministic_mean_action']
        or meta['training_updates'] != 2000
        or len(meta['frames']) != expected_frames
    ):
        raise ValueError(f'Unexpected capture provenance: {directory}')
    steps = [frame['step'] for frame in meta['frames']]
    if steps != sorted(set(steps)):
        raise ValueError(f'Frames are out of order: {directory}')
    return meta


def make() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(W, H), facecolor='white')
    y = .005
    provenance = []
    for i, (title, motion, directory, (cx, cy, width), count) in enumerate(MOTIONS):
        meta = load(directory, motion, count)
        fig.text(0, 1 - (y + .059) / H, f'{chr(ord("A") + i)}   {title}',
                 weight='bold', fontsize=9, color='#232b31', va='center')
        y += LABEL_H
        for j, frame in enumerate(meta['frames']):
            row, col = divmod(j, 6)
            path = directory / frame['file']
            if digest(path) != frame['sha256']:
                raise ValueError(f'Simulator camera image has changed: {path}')
            with Image.open(path) as image:
                iw, ih = image.size
                w, h = width * iw, width * iw / ASPECT
                box = tuple(round(edge) for edge in
                            (cx * iw - w / 2, cy * ih - h / 2,
                             cx * iw + w / 2, cy * ih + h / 2))
                if not (0 <= box[0] < box[2] <= iw and 0 <= box[1] < box[3] <= ih):
                    raise ValueError(f'Crop exceeds the camera image: {path}')
                crop = image.convert('RGB').crop(box)
            left, top = col * (TILE_W + GAP), y + row * (TILE_H + GAP)
            ax = fig.add_axes([left / W, 1 - (top + TILE_H) / H, TILE_W / W, TILE_H / H])
            ax.imshow(crop, aspect='auto', interpolation='antialiased')
            ax.set_axis_off()
            ax.text(.043, .056, f'{frame["time_s"]:.2f} s', transform=ax.transAxes,
                    ha='left', va='bottom', fontsize=5.4, color='#283036',
                    bbox={'facecolor': 'white', 'alpha': .89, 'edgecolor': 'none', 'pad': 1.15})
        y += (count // 6) * TILE_H + (count // 6 - 1) * GAP + SECTION_GAP
        provenance.append({'title': title, 'source': str(directory.relative_to(PAPER)),
                           'checkpoint': meta['model'], 'checkpoint_sha256': meta['model_sha256'],
                           'recorded_steps': [frame['step'] for frame in meta['frames']],
                           'recorded_frames': [frame['sha256'] for frame in meta['frames']]})

    fig.savefig(OUTPUT, dpi=340)
    fig.savefig(BUILD / 'filmstrip_preview.png', dpi=220)
    plt.close(fig)
    (BUILD / 'figure_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'{OUTPUT}: {sum(item[-1] for item in MOTIONS)} simulator frames; {W:.3f} × {H:.3f} in')


if __name__ == '__main__':
    make()
