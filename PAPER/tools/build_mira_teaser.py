"""Build the title-page strip from hashed simulator captures and evaluated ERRs."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from build_mira_appendix_filmstrip import CAPTURES, MOTIONS, PAPER, digest, load


WIDTH = 7.125
GAP, TOP = .040, .012
TILE_WIDTH = (WIDTH - 3 * GAP) / 4
TILE_HEIGHT = TILE_WIDTH / 1.68
HEIGHT = TILE_HEIGHT + 2 * TOP
OUTPUT = PAPER / 'figures/mira_teaser.pdf'
INK = '#1E2D3D'


def crop(source: Image.Image, box: tuple[float, float, float] | None) -> Image.Image:
    img = source.convert('RGB')
    if box is None:
        return img
    x, y, width = box
    iw, ih = img.size
    target_w = width * iw
    target_h = target_w * TILE_HEIGHT / TILE_WIDTH
    cx, cy = x * iw, y * ih
    bounds = tuple(round(edge) for edge in (
        cx - target_w / 2, cy - target_h / 2, cx + target_w / 2, cy + target_h / 2,
    ))
    if not (0 <= bounds[0] < bounds[2] <= iw and 0 <= bounds[1] < bounds[3] <= ih):
        raise ValueError('Crop extends beyond the original camera frame')
    return img.crop(bounds)


def main() -> None:
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor='white')

    shots = [
        (0, 5, (.48, .58, .82), None),   # Sofa Sit: stable seat
        (2, 2, (.48, .53, .65), None),   # Soccer: stride into the ball
        (3, 6, (.49, .48, .64), None),   # Backflip: airborne inversion
        (4, 7, (.51, .57, .76), 12),     # Jump Down: midair drop over sandstone ledge
    ]
    for i, (motion_index, frame_index, box, override_count) in enumerate(shots):
        title, motion, directory, _, count = MOTIONS[motion_index]
        if title == 'Jump Down':
            wide = CAPTURES / 'mira_wide_20261204/drop'
            if (wide / 'metadata.json').is_file():
                directory = wide
                count = override_count or count
            else:
                box = (.50, .52, .88)
        frame = load(directory, motion, count)['frames'][frame_index]
        path = directory / frame['file']
        if digest(path) != frame['sha256']:
            raise ValueError(f'Simulator camera image has changed: {path}')
        left = i * (TILE_WIDTH + GAP)
        ax = fig.add_axes([left / WIDTH, TOP / HEIGHT,
                           TILE_WIDTH / WIDTH, TILE_HEIGHT / HEIGHT])
        with Image.open(path) as source:
            ax.imshow(crop(source, box), aspect='auto', interpolation='none')
        ax.set_axis_off()
        ax.text(.041, .063, title, transform=ax.transAxes, ha='left', va='bottom',
                color=INK, weight='bold', fontsize=8.1,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.94, pad=2.3))

    fig.savefig(OUTPUT, dpi=420, metadata={'Title': 'MIRA simulator examples',
                                          'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    main()
