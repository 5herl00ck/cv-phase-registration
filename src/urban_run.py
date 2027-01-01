"""Evaluate without fitting models to annotations. Reverse direction for winter boxes."""


import cv2 as cv
import numpy as np
from adaptive import sample
from urban_registration import methods, AXIS
from urban_data import read, save, pair

def grouped(name):
    result = [[] for _ in range(200)]
    for k,r in enumerate(read(name)):
        result[int(r['scene'])].append(dict(r,idx=k))
    return result


def landmarks(source, name):
    rows = []
    for r in source:
        x,y,u,v = [float(r[k]) for k in ('x','y','u','v')]
        if name == 'visual' and r['keep'] != '1':
            continue
        if name == 'review' and r['surface']=='unclear':
            continue
        cross = (u-x)*AXIS[1]-(v-y)*AXIS[0]
        rows.append(dict(source=name,idx=r['idx'],surface=r.get('surface','unknown'),
                         x=x,y=y,u=u,v=v,cross=round(float(cross),3)))
    return rows


def task(item):
    i,visual,review,candidates,boxes = item
    a,b = pair(i,True)
    pts = (landmarks(visual,'visual')+landmarks(review,'review')
           +landmarks(candidates,'auto'))
    choices,results = [],[]
    for name,m,mode in methods(a,b):
        choices.append(dict(scene=i,method=name,mode=mode))
        if not pts:
            continue
        xy = np.float32([[r['x'],r['y']] for r in pts])
        uv = np.float32([[r['u'],r['v']] for r in pts])
        pred = cv.remap(m,xy[:,None,:],None,cv.INTER_LINEAR)[:,0]
        assert np.isfinite(pred).all()
        for r,q,err in zip(pts,pred,np.linalg.norm(uv-pred,axis=1)):
            r[name] = round(float(err),5)
    if boxes:
        rects = []
        for r in boxes:
            x,y,u,v = [round(int(r[k])*512/352) for k in ('left','top','right','bottom')]
            rects.append(np.s_[y:v,x:u])
            results.append(dict(scene=i,idx=r['idx'],state=r['state']))
        for name,m,mode in methods(b,a,-1):
            aligned = sample(a,m)
            for sl,row in zip(rects,results):
                p,q = [im[sl].astype('d') for im in (b,aligned)]
                p -= p.mean()
                q -= q.mean()
                rho = (p*q).sum()/max(1e-8,np.linalg.norm(p)*np.linalg.norm(q))
                row[name] = round(1-rho,5)
    return [dict(scene=i,**r) for r in pts], choices, results


def run():
    data = zip(range(200),*(grouped(k) for k in ('landmarks','review','candidates','objects')))
    points, modes, changes = [],[],[]
    # Serial iteration is also suitable for small-memory Windows installations.
    for i,(p,m,c) in enumerate(map(task,data)):
        points.extend(p)
        modes.extend(m)
        changes.extend(c)
        if i%20 == 19:
            print(i+1,flush=True)
    save('errors',points)
    save('modes',modes)
    save('changes',changes)


if __name__ == '__main__':
    run()
