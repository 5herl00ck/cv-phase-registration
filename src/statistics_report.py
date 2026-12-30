"""Paired scene bootstrap and independent checks of saved confusion counts."""
import csv
from collections import Counter
import numpy as np
from adaptive import grid
from benchmark import RESULTS, ROOT, write, full


def read(name):
    with (RESULTS/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def counts(rows):
    return np.array([[int(r[k]) for k in ('tp','fp','fn')] for r in rows], dtype=np.float64)


def dice(array):
    tp, fp, fn = array.T
    return 200*tp/np.maximum(1,2*tp+fp+fn)


def stats(split, model, records):
    groups = {k:[r for r in records if r['method']==k] for k in dict.fromkeys(r['method'] for r in records)}
    base = groups['raw']
    n = len(base)
    assert len(set(r['scene'] for r in base))==n
    rng = np.random.default_rng(28)
    w = rng.multinomial(n, np.full(n, 1/n), size=5000).astype(float)
    ref = counts(base)
    positive = ref[:,0]+ref[:,2]>0
    totals = dice(w@ref)
    for k,g in groups.items():
        assert [r['scene'] for r in g]==[r['scene'] for r in base]
        arr = counts(g)
        assert np.array_equal(arr[:,0]+arr[:,2],ref[:,0]+ref[:,2])
        low, high = np.percentile(dice(w@arr)-totals,[2.5,97.5])
        diff = dice(arr)[positive]-dice(ref)[positive]
        summary = dict(split=split, model=model, method=k, n=n, positive=int(positive.sum()),
                       dice=dice(arr.sum(0)), delta=dice(arr.sum(0))-dice(ref.sum(0)),
                       lower=low, upper=high, improved=int((diff>0).sum()), worse=int((diff<0).sum()),
                       worse_1pp=int((diff<=-1).sum()), median_ms='', retained='', fallback='',
                       epe='', ground='', roof='')
        if 'ms' in g[0] and g[0]['ms']:
            summary['median_ms']=np.median([float(r['ms']) for r in g])
            summary['fallback']=sum(r['selected']=='fallback' for r in g)
            summary['retained']=sum(r['selected']=='raw' for r in g)
        if 'epe' in g[0]:
            for key in ('epe','roof','ground'):
                summary[key]=np.mean([float(r[key]) for r in g])
        yield {key:round(float(v),5) if isinstance(v, (float,np.floating)) else v
               for key,v in summary.items()}


def report():
    rows, choices, contrasts = [], [], []
    def add(split, cases):
        rows.extend(stats(split,'SSIM',cases))
        modes=Counter(r['selected'] for r in cases if r['method']=='adaptive')
        choices.append(dict(split=split, **{k:modes[k] for k in ('raw','shift','affine','local')}))
        arrays = {k: counts([r for r in cases if r['method']==k])
                  for k in ('raw','phase','adaptive','ECC','SIFT')}
        n = len(arrays['raw'])
        w = np.random.default_rng(28).multinomial(n, np.full(n,1/n),size=5000)
        a = arrays['adaptive']
        ref = dice(arrays['raw'])
        for k in ('phase','ECC','SIFT'):
            b = arrays[k]
            lo,hi = np.percentile(dice(w@a)-dice(w@b),[2.5,97.5])
            contrasts.append(dict(split=split, comparator=k,
                                  delta=dice(a.sum(0))-dice(b.sum(0)), low=lo,high=hi,
                                  avoided=int(((dice(b)<ref)&(dice(a)>=ref)).sum()),
                                  introduced=int(((dice(b)>=ref)&(dice(a)<ref)).sum())))
    for split in ['city','levir','side']:
        data=read(split)
        add(split,data)
        if split=='city':
            for regime in ('identity','shift','affine','oblique'):
                add(regime,[r for r in data if r['regime']==regime])
        else:
            neural=read(split+'_net')
            for model in ('mobilenet','resnet'):
                subset=[r for r in neural if r['model']==model]
                assert {r['scene'] for r in subset}=={r['scene'] for r in data}
                rows.extend(stats(split,model,subset))
    write('summary',rows)
    write('choices',choices)
    write('contrasts',contrasts)


def checkpoints():
    rows = read('landmarks')
    for r in rows:
        x,y,u,v = [int(r[k]) for k in ('x_a','y_a','x_b','y_b')]
        r['raw'] = np.hypot(u-x,v-y)
        for key in ('phase','adaptive'):
            with np.load(ROOT/'tmp'/'side'/(r['scene']+key+'.npz')) as file:
                xy = full(grid(512)+file['delta'])[y,x]
            r[key] = np.linalg.norm(xy-[u,v])
    write('landmark_errors',rows)
    print('Median errors', [np.median([r[k] for r in rows]) for k in ['raw','phase','adaptive']])


if __name__=='__main__':
    report()
    checkpoints()
