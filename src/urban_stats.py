"""Spatial resampling and summaries. No satellite data required."""
from collections import defaultdict, Counter
import numpy as np
from urban_registration import METHODS
from urban_data import read,save

TYPES = [r['type'] for r in read('types')]
SCENES = read('scenes')
BLOCK = np.array([int(r['block']) for r in SCENES])
CODES = 'RCMO'
W = np.random.default_rng(2027).multinomial(50, np.full(50,.02),size=5000)
round5 = lambda x: round(float(x),5)


def zones(rows):
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[int(r['scene'])].append([float(r[k]) for k in METHODS])
    idx = np.array(sorted(by_scene))
    med = np.array([np.median(by_scene[i],axis=0) for i in idx])
    return idx, med


def ci(sample):
    return [round5(v) for v in np.nanpercentile(sample,[2.5,97.5])]


def pool(idx,med):
    counts = W[:,BLOCK[idx]]
    den = counts.sum(1,keepdims=True)
    return (counts@med)/np.where(den>0,den,np.nan)


def report():
    errors = read('errors')
    summary, contrasts, scene_rows = [],[],[]
    for name in ('visual','review','auto','review_axis','auto_axis','visual_roof','visual_ground','visual_west','visual_east'):
        src = name.split('_')[0]
        # Each control set is summarized independently.

        pts = [r for r in errors if r['source']==src]
        if name in ('visual_west','visual_east'):
            pts = [r for r in pts if int(r['scene'])//100 == int(name=='visual_east')]
        if name.endswith('_axis'):
            pts = [r for r in pts if abs(float(r['cross']))<=4]
        if name in ('visual_roof','visual_ground'):
            pts = [r for r in pts if r['surface']==name.split('_')[1]]
        idx,m = zones(pts)
        for i,v in zip(idx,m):
            scene_rows.append(dict(group=name,scene=i,type=TYPES[i],block=BLOCK[i],
                                   **dict(zip(METHODS,map(round5,v)))))
        values, samples = {}, {}
        for typ in 'A'+CODES:
            keep = np.array([typ=='A' or TYPES[i]==typ for i in idx])
            if not keep.any():
                continue
            sel = idx[keep]
            mat = m[keep]
            avg = mat.mean(0)
            values[typ] = avg
            samples[typ] = pool(sel,mat)
            pts_sub = [r for r in pts if typ=='A' or TYPES[int(r['scene'])]==typ]
            for j,k in enumerate(METHODS):
                row = dict(group=name,type=typ,n=len(sel),points=len(pts_sub),
                           blocks=len(set(BLOCK[sel])),method=k,mean=round5(avg[j]),
                           median=round5(np.median(mat[:,j])),q90=round5(np.percentile(mat[:,j],90)),
                           better=int((mat[:,j]<mat[:,0]).sum()),worse=int((mat[:,j]>mat[:,0]).sum()))
                summary.append(row)
            if len(set(BLOCK[sel])) < 6:
                continue
            for j,k in enumerate(METHODS):
                for h in [0,2,5,6]:
                    if j<=h:
                        continue
                    lo,hi = ci(samples[typ][:,j]-samples[typ][:,h])
                    contrasts.append(dict(group=name,type=typ,comparison=k+'-'+METHODS[h],
                                          delta=round5(avg[j]-avg[h]),low=lo,high=hi))
        if 'R' in values and 'C' in values and name!='visual_ground':
            for j,k in enumerate(METHODS):
                delta = values['R'][j]-values['C'][j]
                if j:
                    gain = (values['R'][0]-values['C'][0])-delta
                    z = samples['R']-samples['C']
                    lo,hi = ci(z[:,0]-z[:,j])
                    contrasts.append(dict(group=name,type='gain_R-C',comparison=k,
                                          delta=round5(gain),low=lo,high=hi))
                lo,hi = ci(samples['R'][:,j]-samples['C'][:,j])
                contrasts.append(dict(group=name,type='R-C',comparison=k,delta=round5(delta),
                                      low=lo,high=hi))
    return summary,contrasts,scene_rows


def objects():
    rows = read('changes')
    for k in METHODS:
        a,b = [np.array([float(r[k]) for r in rows if (r['state']=='roof')==stable])
               for stable in (True,False)]
        delta = b[:,None]-a
        yield dict(method=k,stable=len(a),construction=len(b),
                   median_stable=round5(np.median(a)),median_change=round5(np.median(b)),
                   auc=round5((delta>0).mean()+.5*(delta==0).mean()))


def coverage():
    for s in ['visual','review','auto']:
        pts = [r for r in read('errors') if r['source']==s]
        for c in 'A'+CODES:
            sub = [r for r in pts if c=='A' or TYPES[int(r['scene'])]==c]
            print(s,c,len(sub),len(set(r['scene'] for r in sub)),Counter(r['surface'] for r in sub))
    for k in METHODS:
        print(k,Counter(r['mode'] for r in read('modes') if r['method']==k))


if __name__ == '__main__':
    tables = report()
    for name,rows in zip(('summary','contrasts','by_scene'),tables):
        save(name,rows)
    save('object_scores',list(objects()))
    coverage()
