"""Compose a seven-row filmstrip from the benchmark's Isaac Lab camera captures."""
from __future__ import annotations

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from build_mira_appendix_filmstrip import MOTIONS, PAPER, digest, load


OUTPUT = PAPER / 'figures/mira_main_sim_frames.pdf'
WIDTH = 7.125
LEFT, RIGHT, TOP = .805, .014, .014
FRAME_GAP, ROW_GAP, MOTION_GAP = .020, .028, .055
COLS, ASPECT = 6, 1.69
FRAME_W = (WIDTH - LEFT - RIGHT - (COLS - 1) * FRAME_GAP) / COLS
FRAME_H = FRAME_W / ASPECT
HEIGHT = (2 * TOP + sum(count // COLS * FRAME_H + (count // COLS - 1) * ROW_GAP
                        for *_, count in MOTIONS) + (len(MOTIONS) - 1) * MOTION_GAP)

# Shared window across all frames of each motion; this preserves scale and
# movement relative to the props and terrain. Fixed cameras show the drop in
# elevation in Jump Down and the change of heading in Turning Run.
CROPS = {
    'samp_sofa003': (.50, .53, .94),
    'continuous_box_transport': (.47, .50, .84),
    'cmu_10_02_physics': (.54, .50, .83),
    'backflip': (.50, .504, .95),
    'drop_turn3329': (.50, .525, .91),
    'platform20': (.50, .46, .84),
}


def crop_image(source: Image.Image, crop: tuple[float, float, float], motion: str) -> Image.Image:
    center_x, center_y, width = crop
    iw, ih = source.size
    w = width * iw
    h = w / ASPECT
    x = center_x * iw
    y = center_y * ih
    left, top, right, bottom = (round(p) for p in (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    if not (0 <= left < right <= iw and 0 <= top < bottom <= ih):
        raise ValueError(f'Crop exceeds the original camera image: {motion}')
    rgb = source.convert('RGB')
    r, g, b = np.asarray(rgb, dtype=np.int16).transpose(2, 0, 1)
    robot = (g > r + 25) & (b > r + 25) & (g > 65)
    ys, xs = np.nonzero(robot)
    if len(xs) < 100 or not (left <= xs.min() <= xs.max() < right and
                              top <= ys.min() <= ys.max() < bottom):
        raise ValueError(f'Crop does not retain the robot silhouette: {motion}')
    return rgb.crop((left, top, right, bottom))


def main() -> None:
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor='white')
    top = TOP
    for title, motion, directory, _, count in MOTIONS:
        frames = load(directory, motion, count)['frames']
        nrows = count // COLS
        total_h = nrows * FRAME_H + (nrows - 1) * ROW_GAP
        fig.text(.010 / WIDTH, 1 - (top + total_h / 2) / HEIGHT, title,
                 ha='left', va='center', fontsize=8.0, weight='bold', color='#263749')
        for i, frame in enumerate(frames):
            row, column = divmod(i, COLS)
            x = LEFT + column * (FRAME_W + FRAME_GAP)
            y = top + row * (FRAME_H + ROW_GAP)
            path = directory / frame['file']
            if digest(path) != frame['sha256']:
                raise ValueError(f'Simulator camera image has changed: {path}')
            ax = fig.add_axes([x / WIDTH, 1 - (y + FRAME_H) / HEIGHT, FRAME_W / WIDTH, FRAME_H / HEIGHT])
            with Image.open(path) as source:
                ax.imshow(crop_image(source, CROPS[motion], motion), aspect='auto', interpolation='antialiased')
            ax.set_axis_off()
            ax.text(.042, .056, f'{frame["time_s"]:.2f} s', transform=ax.transAxes,
                    ha='left', va='bottom', fontsize=5.6, color='#263749',
                    bbox={'facecolor': 'white', 'alpha': .86, 'edgecolor': 'none', 'pad': 1.05})
        top += total_h + MOTION_GAP

    fig.savefig(OUTPUT, dpi=400, metadata={'Title': 'Six MIRA motions in simulation', 'CreationDate': None})
    plt.close(fig)
    print(f'{OUTPUT}: {sum(count for *_, count in MOTIONS)} verified simulator frames; '
          f'{WIDTH:.3f} × {HEIGHT:.3f} in')


if __name__ == '__main__':
    main()
