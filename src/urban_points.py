"""Generate candidate tie points independently of the evaluated transformation fields."""
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from urban_data import pair, save, read

R = 64
W = 12


def descriptor(im):
    x = cv.Sobel(im, cv.CV_32F, 1, 0)
    y = cv.Sobel(im, cv.CV_32F, 0, 1)
    return im, cv.magnitude(x,y)


def peak(a, b, x, y):
    x, y = int(x), int(y)
    s = np.s_[y-W:y+W+1, x-W:x+W+1]
    t = np.s_[y-W-R:y+W+R+1, x-W-R:x+W+R+1]
    u, v = [cv.matchTemplate(j[t], i[s], cv.TM_CCOEFF_NORMED) for i,j in zip(a,b)]
    z = (u+v)*.5
    _, top, _, (i,j) = cv.minMaxLoc(z)
    if top < .52 or u[j,i] < .52 or v[j,i] < .30 or max(abs(i-R),abs(j-R))==R:
        return
    z[max(0,j-4):j+5, max(0,i-4):i+5] = -2
    gap = top-float(z.max())
    if gap >= .08:
        return (x+i-R, y+j-R, top, gap)


def candidates(i):
    a,b = map(descriptor, pair(i, True))
    mask = np.zeros_like(a[0])
    mask[80:-80,80:-80] = 255
    pts = cv.goodFeaturesToTrack(a[0], 150, .012, 18, mask=mask, blockSize=5)
    points = []
    if pts is None:
        return []
    for x,y in pts[:,0].astype(int):
        match = peak(a,b,x,y)
        if not match:
            continue
        u,v,s,g = match
        if not (80<=u<432 and 80<=v<432):
            continue
        rev = peak(b,a,u,v)
        if rev and np.hypot(rev[0]-x,rev[1]-y)<=1:
            points.append(dict(scene=i,x=x,y=y,u=u,v=v,
                               score=round(min(s,rev[2]),5),gap=round(min(g,rev[3]),5)))
    return sorted(points,key=lambda r:-r['score'])


def review(pts):
    # Two strongest well separated matches plus one large displacement for inspection.
    chosen = []
    for k in range(3):
        pool = [p for p in pts if all(np.hypot(int(p['x'])-int(q['x']),
                       int(p['y'])-int(q['y']))>=85 for q in chosen)]
        if not pool:
            break
        chosen.append(pool[0] if k<2 else max(pool,key=lambda p:np.hypot(
            int(p['u'])-int(p['x']),int(p['v'])-int(p['y']))))
    return chosen


if __name__ == '__main__':
    rows, inspect = [], []
    with ThreadPoolExecutor(4) as pool:
        for i, pts in enumerate(pool.map(candidates,range(200))):
            rows.extend(pts)
            inspect.extend(review(pts))
            if i%20 == 19:
                print(i,len(rows),len(inspect),flush=True)
    save('candidates',rows)
    save('sample',inspect)
