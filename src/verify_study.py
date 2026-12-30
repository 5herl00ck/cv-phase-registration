"""Lightweight regression tests and audit of the published counts. No downloads."""
import csv
import numpy as np
from blocks3d import make, GRID, ROOT
from adaptive import phase, register
from benchmark import penalty
from statistics_report import read, counts, dice
from compare_refinement import synthetic
from refine import register_refined
from refinement_report import report


def verify_refinement():
    saved = read('refine_fresh')
    for i in range(512, 516):
        expected = [r for r in saved if int(r['scene']) == i]
        for r, old in zip(synthetic(i), expected, strict=True):
            assert r['method'] == old['method'] and r['selected'] == old['selected']
            for key in ('epe', 'ground', 'roof'):
                np.testing.assert_allclose(r[key], float(old[key]), atol=1e-5)
            for key in ('tp', 'fp', 'fn'):
                assert r[key] == int(old[key])
    flat = np.zeros(GRID.shape[:2], dtype='uint8')
    mapping, mode = register_refined(flat, flat)
    assert mode == 'raw' and np.array_equal(mapping, GRID)
    for row, old in zip(report(), read('refinement'), strict=True):
        assert {k: str(v) for k, v in row.items()} == old


def check():
    verify_refinement()
    for i in range(128, 132):
        example = make(i)
        with np.load(ROOT/'city3d'/f'{i:04d}.npz') as saved:
            for k in saved.files:
                np.testing.assert_array_equal(example[k], saved[k])
    d = make(129)
    est, _ = phase(d['a'].astype('f'), d['b'].astype('f'))
    np.testing.assert_allclose(est, d['H'][:2,2], atol=.2)
    flat = np.zeros((384, 384), dtype='uint8')
    coords, mode = register(flat, flat, penalty())
    assert mode == 'raw' and np.array_equal(coords, GRID)
    control = make(128)
    assert register(control['a'], control['b'], penalty())[1]=='raw'
    for name in ['city','levir','side']:
        rows = read(name)
        n = {'city':384,'levir':128,'side':200}[name]
        assert len(rows) == n*(12 if name=='city' else 6)
        for method in set(r['method'] for r in rows):
            assert len({r['scene'] for r in rows if r['method']==method})==n
        for r in read('summary'):
            if r['split']!=name:
                continue
            if r['model']=='SSIM':
                group = [s for s in rows if s['method']==r['method']]
            else:
                group = [s for s in read(name+'_net') if s['method']==r['method']
                         and s['model']==r['model']]
            assert len(group)==n
            assert abs(float(r['dice'])-dice(counts(group).sum(0))) < 1e-5
    with (ROOT/'results'/'resnet.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['feature']=='intensity']
    origin = {r['scene']:r for r in rows if r['level']=='0'}
    include = [r for r in rows if r['level']=='8' and float(r['psr'])>=4
               and int(r['tp'])+int(r['fn']) and all(
                   int(r['s'+k])-int(origin[r['scene']]['s'+k])==int(r['d'+k]) for k in 'xy')]
    adjusted = np.array([[int(r['adj_'+k]) for k in ('tp','fp','fn')] for r in include])
    delta = dice(adjusted)-dice(counts(include))
    assert (len(delta), (delta<0).sum(), (delta<=-1).sum())==(385,120,95)
    print('Examples, shift sign, fallback, refinement, scores and historical comparison verified.')


if __name__ == '__main__':
    check()
