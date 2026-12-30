"""Bootstrap differences against the refined method using identical scene indices."""
import numpy as np

from benchmark import write
from blocks3d import REGIMES
from compare_refinement import METHODS, SEEDS
from statistics_report import counts, dice, read


def summarize(label, rows):
    groups = {k: [r for r in rows if r['method'] == k] for k in METHODS}
    ref = groups['refined']
    ids = [r['scene'] for r in ref]
    n = len(ref)
    assert len(set(ids)) == n and len(rows) == n*len(METHODS)
    raw = None
    if label in ('levir', 'side'):
        baseline = [r for r in read(label) if r['method']=='raw']
        assert [r['scene'] for r in baseline] == ids
        raw = counts(baseline)
    rng = np.random.default_rng(28)
    # Keep regime counts fixed. Each row is a bootstrap sample of whole scenes.
    strata = np.array([r.get('regime', 'real') for r in ref])
    weights = np.zeros((5000, n))
    for k in np.unique(strata):
        index = strata == k
        size = index.sum()
        weights[:, index] = rng.multinomial(size, np.full(size, 1/size), size=5000)
    for name, group in groups.items():
        assert [r['scene'] for r in group] == ids
        conf = counts(group)
        np.testing.assert_array_equal(conf[:, 0]+conf[:, 2], counts(ref)[:, [0, 2]].sum(1))
        for metric in (['epe', 'ground', 'roof', 'dice'] if 'epe' in ref[0] else ['dice']):
            if metric == 'dice':
                # Pooled Dice, recomputed from counts on each resample.
                value = dice(conf.sum(0))
                change = dice(counts(ref).sum(0))-value
                samples = dice(weights@counts(ref))-dice(weights@conf)
                wins = losses = ''
            else:
                x, y = [np.array([float(r[metric]) for r in g]) for g in (group, ref)]
                value, change = x.mean(), (y-x).mean()
                samples = weights@(y-x)/n
                wins, losses = int((y < x).sum()), int((y > x).sum())
            low, high = np.percentile(samples, [2.5, 97.5])
            worse = '' if raw is None else int((dice(conf) < dice(raw)).sum())
            yield dict(split=label, n=n, metric=metric, method=name,
                       value=round(value, 6), refined_minus_method=round(change, 6),
                       lower=round(low, 6), upper=round(high, 6),
                       refined_lower_error=wins, refined_higher_error=losses,
                       worse_than_raw=worse, fallback=sum(r['selected']=='fallback' for r in group))


def report():
    fresh = read('refine_fresh')
    assert [int(r['scene']) for r in fresh if r['method']=='refined'] == list(SEEDS)
    assert all(REGIMES[int(r['scene'])%4] == r['regime'] for r in fresh)
    yield from summarize('fresh', fresh)
    for regime in REGIMES:
        yield from summarize(regime, [r for r in fresh if r['regime'] == regime])
    yield from summarize('displaced', [r for r in fresh if r['regime'] != 'identity'])
    for split in ('levir', 'side'):
        rows = read('refine_'+split)
        for method in ('SIFT', 'adaptive'):
            old, new = [[(r['scene'], r['selected'], r['tp'], r['fp'], r['fn'])
                         for r in records if r['method']==method] for records in (read(split), rows)]
            assert old == new, (split, method)
        yield from summarize(split, rows)


if __name__ == '__main__':
    write('refinement', list(report()))
