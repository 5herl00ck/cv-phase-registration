"""Reproduce the geometry, ablation and change-mask experiments."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

import adaptive as ar
from blocks3d import OUT, GRID, REGIMES, project, ROOT
from experiment import ROI, distance

RESULTS = ROOT / 'results' / 'adaptive'
BASE = ['raw', 'phase', 'SIFT', 'ORB', 'ECC']
PENALTIES = [0, .001, .003, .01, .03, .1]
ABLATIONS = ['no_peak', 'no_agreement', 'no_texture', 'no_neighbors']
SIDE_HASH = 'a1d9cb73093e54ff6c905ad9e6c642f2430aed892c6cd606b14f6325ab9b93fa'


def write(name, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / (name+'.csv')).open('w', newline='', encoding='utf8') as file:
        w = csv.DictWriter(file, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def penalty():
    with (RESULTS/'calibration.csv').open() as stream:
        return float(min(csv.DictReader(stream), key=lambda r: float(r['mean_epe']))['penalty'])


def city(i):
    with np.load(OUT/f'{i:04d}.npz') as f:
        d = dict(f)
    d['target'] = project(GRID+d['height_a'][:, :, None]*d['tilt'], d['H'])
    return d


def pixel_counts(a, b, mask, threshold):
    pred, truth = distance(a.astype('f'), b.astype('f')) >= threshold, mask[ROI]
    return dict(tp=int((pred & truth).sum()), fp=int((pred & ~truth).sum()),
                fn=int((~pred & truth).sum()))


def methods(a, b, lam, ablate=False):
    for name in BASE:
        start = perf_counter()
        coords, mode = ar.baseline(a, b, name)
        yield name, coords, mode, (perf_counter()-start)*1000
    start = perf_counter()
    obs = ar.observations(a.astype('f'), b.astype('f'))
    opts = ar.candidates(a, b, obs)
    coords, mode = ar.choose(opts, lam)
    yield 'adaptive', coords, mode, (perf_counter()-start)*1000
    if ablate:
        for j, name in enumerate(ABLATIONS):
            yield name, *ar.choose(ar.candidates(a, b, obs, j), lam), None
        yield 'no_local', *ar.choose(opts, lam, 'local'), None
        yield 'no_penalty', *ar.choose(opts, 0), None


def synth(task):
    i, lam = task
    d = city(i)
    a, b = d['a'], d['b']
    good = d['visible'].copy()
    good[:32] = good[-32:] = good[:, :32] = good[:, -32:] = False
    roof = good & (d['height_a'] > 0)
    if lam is None:
        opts = ar.candidates(a, b, ar.observations(a.astype('f'), b.astype('f')))
        err = {k: np.linalg.norm((m-d['target'])[good], axis=1).mean() for k, (m, _) in opts.items()}
        return [err[ar.choose(opts, p)[1]] for p in PENALTIES]
    records = []
    for method, mapping, mode, ms in methods(a, b, lam, True):
        error = np.linalg.norm(mapping-d['target'], axis=2)
        records.append(dict(scene=i, regime=REGIMES[i%4], method=method, selected=mode,
                            ms=round(ms, 3) if ms is not None else '',
                            epe=error[good].mean(), roof=error[roof].mean(),
                            ground=error[good & ~roof].mean(),
                            **pixel_counts(a, ar.sample(b, mapping), d['mask'], .9)))
    return records


def real_pairs(split):
    from dataset import pairs, checksum
    if split == 'levir':
        yield from pairs('test', color=True)
        return
    import pyarrow.parquet as pq
    path = ROOT/'data'/'side.parquet'
    assert checksum(path) == SIDE_HASH
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
        for row in batch.to_pylist():
            arrays = [cv.imdecode(np.frombuffer(row[field]['bytes'], np.uint8), flag)
                      for field, flag in zip(['t1_image', 't2_image', 'change_mask'], [1, 1, 0])]
            yield row['image_name'], *arrays[:2], arrays[2] >= 128


def small_inputs(a, b):
    return [cv.resize(cv.cvtColor(t, cv.COLOR_BGR2GRAY), (512, 512),
                      interpolation=cv.INTER_AREA) for t in (a, b)]


def full(mapping):
    return ar.grid(1024)+2*cv.resize(mapping-ar.grid(512), (1024, 1024))


def real(task):
    (scene, a, b, truth), lam, split = task
    x, y = small_inputs(a, b)
    gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    rows = []
    for method, mapping, mode, ms in methods(x, y, lam):
        moved = ar.sample(b, full(mapping))
        if method in ('adaptive', 'phase'):
            # Compress the displacements, which are often spatially constant.
            np.savez_compressed(ROOT/'tmp'/split/(scene+method+'.npz'), delta=mapping-ar.grid(512))
        counts = pixel_counts(gray, cv.cvtColor(moved, cv.COLOR_BGR2GRAY), truth, .90)
        rows.append(dict(scene=scene, method=method, selected=mode, ms=round(ms, 3), **counts))
    return rows


def run(split, workers):
    with ThreadPoolExecutor(workers) as pool:
        if split == 'city':
            scores = list(pool.map(synth, ((i, None) for i in range(128))))
            write('calibration', [dict(penalty=p, mean_epe=e)
                                 for p, e in zip(PENALTIES, np.mean(scores, axis=0))])
            lam = penalty()
            print('locked penalty', lam, flush=True)
            tasks = [(i, lam) for i in range(128, 512)]
            it = pool.map(synth, tasks)
        else:
            lam = penalty()
            (ROOT/'tmp'/split).mkdir(exist_ok=True, parents=True)
            # Bound memory by keeping at most one small batch in flight.
            def batches():
                from itertools import islice
                source = real_pairs(split)
                while batch := list(islice(source, 12)):
                    yield from pool.map(real, ((item, lam, split) for item in batch))
            it = batches()
        rows = []
        for i, batch in enumerate(it):
            rows.extend(batch)
            if i % 24 == 0:
                print(split, i, flush=True)
        assert len({r['scene'] for r in rows}) == {'city':384, 'levir':128, 'side':200}[split]
        write(split, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['city','levir','side'])
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    run(args.split, args.workers)
