"""Compose the six benchmark rollouts from verified wide Isaac Lab captures."""
from __future__ import annotations

import json
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

from build_mira_appendix_filmstrip import CAPTURES, MOTIONS, PAPER, digest, load


WIDE_CAPTURES = CAPTURES / 'mira_wide_20261204'
BUILD = PAPER / 'build/capture_wide'
OUTPUT = PAPER / 'figures/mira_main_sim_frames.pdf'
PROVENANCE = PAPER / 'results/mira_main_sim_frames_provenance.json'
# Each row is a complete motion except the 12-frame Backflip, read across two rows.
ORDER = ('samp_sofa003', 'platform20', 'continuous_box_transport',
         'cmu_10_02_physics', 'drop_turn3329', 'backflip')
DIRECTORIES = dict(zip(ORDER, ('sofa', 'turn', 'carry', 'soccer', 'drop', 'backflip')))
FRAME_COUNTS = {
    'samp_sofa003': 6,
    'platform20': 12,
    'continuous_box_transport': 6,
    'cmu_10_02_physics': 6,
    'drop_turn3329': 12,
    'backflip': 12,
}
RESOLUTION = (1600, 950)
WIDTH, LEFT, RIGHT, TOP = 7.125 * 72, 1.0, 1.0, 1.0
FRAME_GAP, ROW_GAP, MOTION_GAP = 1.6, 1.6, 5.5
HEADER_H = 10.5
COLS = 6
FRAME_W = (WIDTH - LEFT - RIGHT - (COLS - 1) * FRAME_GAP) / COLS
FRAME_H = FRAME_W * RESOLUTION[1] / RESOLUTION[0]
HEIGHT = (2 * TOP
          + sum(HEADER_H + (FRAME_COUNTS[m] // COLS) * FRAME_H
                + (FRAME_COUNTS[m] // COLS - 1) * ROW_GAP for m in ORDER)
          + (len(ORDER) - 1) * MOTION_GAP)
TEXT = (.13, .19, .27)
ACCENT = (.06, .46, .43)


def check_frame(path: Path, expected_digest: str) -> None:
    if digest(path) != expected_digest:
        raise ValueError(f'Simulator camera image has changed: {path}')
    with Image.open(path) as source:
        if source.size != RESOLUTION or source.mode != 'RGB':
            raise ValueError(f'Unexpected native image dimensions or mode: {path}')
        r, g, b = np.asarray(source, dtype=np.int16).transpose(2, 0, 1)
        robot = (g > r + 55) & (b > r + 55) & (g > 90)
    ys, xs = np.nonzero(robot)
    if len(xs) < 100 or not (0 < xs.min() <= xs.max() < RESOLUTION[0] - 1
                              and 0 < ys.min() <= ys.max() < RESOLUTION[1] - 1):
        raise ValueError(f'Camera frame does not retain the full robot silhouette: {path}')


def main() -> None:
    by_motion = {motion: (title, old, old_count) for title, motion, old, _, old_count in MOTIONS}
    BUILD.mkdir(parents=True, exist_ok=True)
    provenance = []
    with fitz.open() as doc:
        page = doc.new_page(width=WIDTH, height=HEIGHT)
        top = TOP
        for motion in ORDER:
            title, old, old_count = by_motion[motion]
            count = FRAME_COUNTS[motion]
            directory = WIDE_CAPTURES / DIRECTORIES[motion]
            meta = load(directory, motion, count)
            if meta['model_sha256'] != load(old, motion, old_count)['model_sha256']:
                raise ValueError(f'Wide capture uses a different checkpoint: {directory}')
            if tuple(meta['resolution']) != RESOLUTION:
                raise ValueError(f'Expected {RESOLUTION} capture: {directory}')
            with (np.load(directory / 'rollout_body_positions.npz') as new_pose,
                  np.load(old / 'rollout_body_positions.npz') as old_pose):
                if any(not np.array_equal(new_pose[key], old_pose[key])
                       for key in ('body_pos', 'time_s')):
                    raise ValueError(f'Wide capture changed the previous simulator trajectory: {directory}')

            # Clean section title strip above the motion's frames so images span full width.
            page.draw_rect(fitz.Rect(LEFT, top + 1.4, LEFT + 2.4, top + 8.4),
                           color=None, fill=ACCENT)
            page.insert_text((LEFT + 5.2, top + 7.8), title,
                             fontname='hebo', fontsize=8.0, color=TEXT)
            top += HEADER_H

            nrows = count // COLS
            total_h = nrows * FRAME_H + (nrows - 1) * ROW_GAP
            for i, frame in enumerate(meta['frames']):
                row, column = divmod(i, COLS)
                x = LEFT + column * (FRAME_W + FRAME_GAP)
                y = top + row * (FRAME_H + ROW_GAP)
                path = directory / frame['file']
                check_frame(path, frame['sha256'])
                # Embed the original RGB image directly. Cropping or resampling
                # here would discard pixels before zooming or printing the PDF.
                page.insert_image(fitz.Rect(x, y, x + FRAME_W, y + FRAME_H), filename=str(path))
                tag = f'{frame["time_s"]:.2f} s'
                tw = fitz.get_text_length(tag, fontname='helv', fontsize=5.6)
                ty = y + FRAME_H - 3.2
                page.draw_rect(fitz.Rect(x + 2, ty - 5.9, x + tw + 5.8, ty + 1.6),
                               color=None, fill=(1, 1, 1), fill_opacity=.86)
                page.insert_text((x + 3.9, ty), tag, fontname='helv', fontsize=5.6, color=TEXT)
            top += total_h + MOTION_GAP
            provenance.append({'motion': motion, 'capture_directory': str(directory.relative_to(PAPER)),
                               'model': meta['model'], 'model_sha256': meta['model_sha256'],
                               'resolution': meta['resolution'], 'frames': meta['frames']})

        doc.set_metadata({'title': 'Six MIRA motions in Isaac Lab'})
        doc.save(OUTPUT, deflate=True, garbage=4)
        page.get_pixmap(dpi=215, alpha=False).save(BUILD / 'filmstrip_preview.png')

    PROVENANCE.write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'{OUTPUT}: {sum(FRAME_COUNTS.values())} native {RESOLUTION[0]}×{RESOLUTION[1]} '
          f'simulator frames; {WIDTH / 72:.3f} × {HEIGHT / 72:.3f} in')


if __name__ == '__main__':
    main()
