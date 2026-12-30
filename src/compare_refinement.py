"""Confirm refinement on new seeds, then measure SSIM on the existing real pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import cv2 as cv
import numpy as np

import adaptive as ar
from benchmark import full, pixel_counts, real_pairs, small_inputs, write
from blocks3d import GRID, REGIMES, make
from refine import refine

SEEDS = range(512, 896)
METHODS = ('SIFT', 'SIFT_H', 'adaptive', 'refined')


def predictions(a, b):
    pair = ar.matches(a, b, 'SIFT')
    for projective in (False, True):
        yield ar.checked_map(len(a), ar.fit_points(pair, projective))
    initial = ar.register(a, b, .01)
    yield initial
    yield refine(a, b, *initial)


def synthetic(i):
    d = make(i)
    a, b = d['a'], d['b']
    good = d['visible'].copy()
    good[:32] = good[-32:] = good[:, :32] = good[:, -32:] = False
    roof = d['height_a'] > 0
    rows = []
    for method, (mapping, mode) in zip(METHODS, predictions(a, b), strict=True):
        error = np.linalg.norm(mapping-(GRID+d['flow']), axis=2)
        rows.append(dict(scene=i, regime=REGIMES[i%4], method=method, selected=mode,
                         epe=error[good].mean(), ground=error[good & ~roof].mean(),
                         roof=error[good & roof].mean(),
                         **pixel_counts(a, ar.sample(b, mapping), d['mask'], .9)))
    return rows


def real(item):
    scene, a, b, truth = item
    gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    rows = []
    for method, (mapping, mode) in zip(METHODS, predictions(*small_inputs(a, b)), strict=True):
        moved = cv.cvtColor(ar.sample(b, full(mapping)), cv.COLOR_BGR2GRAY)
        rows.append(dict(scene=scene, method=method, selected=mode,
                         **pixel_counts(gray, moved, truth, .9)))
    return rows


def run(split, workers):
    source = iter(SEEDS) if split == 'fresh' else real_pairs(split)
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        while batch := list(islice(source, 12)):
            for group in pool.map(synthetic if split == 'fresh' else real, batch):
                rows.extend(group)
            print(split, len(rows)//len(METHODS), flush=True)
    assert len({r['scene'] for r in rows}) == {'fresh':384, 'levir':128, 'side':200}[split]
    write('refine_'+split, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', nargs='*', default=['fresh', 'levir', 'side'])
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    for split in args.split:
        run(split, args.workers)
