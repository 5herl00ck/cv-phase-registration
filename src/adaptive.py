"""Translation, affine or smooth local registration. Input: equal square uint8 images.
The returned map gives sampling coordinates in B for every pixel of A.
"""
from functools import lru_cache

import cv2 as cv
import numpy as np

cv.setNumThreads(1)


@lru_cache(None)
def grid(n):
    y, x = np.indices((n, n), dtype='f')
    return np.dstack((x, y))


@lru_cache(None)
def window(n):
    return np.outer(np.hanning(n), np.hanning(n)).astype('f')


def gradient(a):
    return cv.magnitude(cv.Sobel(a, cv.CV_32F, 1, 0), cv.Sobel(a, cv.CV_32F, 0, 1))


def phase(a, b, radius=20, surface=False):
    def spectrum(im):
        return cv.dft((im-im.mean())*window(len(im)), flags=cv.DFT_COMPLEX_OUTPUT)
    cross = cv.mulSpectrums(spectrum(b), spectrum(a), 0, conjB=True)
    cross /= np.maximum(cv.magnitude(*cv.split(cross)), 1e-8)[:, :, None]
    corr = cv.idft(cross, flags=cv.DFT_SCALE | cv.DFT_REAL_OUTPUT)
    offsets = np.arange(-radius-1, radius+2)
    c = corr[np.ix_(offsets, offsets)]
    if surface:
        return c[1:-1, 1:-1]
    y, x = np.array(np.unravel_index(c[1:-1, 1:-1].argmax(), (2*radius+1,)*2))+1
    bg = c[(np.abs(offsets[:, None]-offsets[y]) > 2) | (np.abs(offsets-offsets[x]) > 2)]
    peak = c[y, x]
    q = (peak-bg.mean()) / max(float(bg.std()), 1e-8)

    def refine(l, r):
        return np.clip(.5*(r-l)/max(2*peak-l-r, 1e-8), -.5, .5)
    return np.array([offsets[x]+refine(c[y, x-1], c[y, x+1]),
                     offsets[y]+refine(c[y-1, x], c[y+1, x])], dtype='f'), float(q)


def sample(b, coords):
    return cv.remap(b, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)


def matches(a, b, algorithm):
    sift = algorithm == "SIFT"
    extractor = cv.SIFT_create(nfeatures=1200) if sift else cv.ORB_create(nfeatures=1200)
    p, x = extractor.detectAndCompute(a, None)
    q, y = extractor.detectAndCompute(b, None)
    if x is None or y is None or len(y) < 2:
        return None
    matcher = cv.BFMatcher(cv.NORM_L2 if sift else cv.NORM_HAMMING)
    good = [i for i, j in matcher.knnMatch(x, y, k=2) if i.distance < .75*j.distance]
    if len(good) < 6:
        return None
    u = np.float32([p[i.queryIdx].pt for i in good])
    v = np.float32([q[i.trainIdx].pt for i in good])
    return u, v


def fit_points(pair, projective=False):
    if pair is None:
        return None
    u, v = pair
    if projective:
        m, keep = cv.findHomography(u, v, cv.RANSAC, 2)
    else:
        m, keep = cv.estimateAffine2D(u, v, method=cv.RANSAC, ransacReprojThreshold=2)
    return m if m is not None and keep.sum() >= 6 else None


def baseline(a, b, name):
    n = len(a)
    base = grid(n)
    if name == "raw":
        return base, "raw"
    if name == "phase":
        return base+phase(a.astype('f'), b.astype('f'))[0], "shift"
    if name == "ECC":
        try:
            _, m = cv.findTransformECC(a, b, np.eye(2, 3, dtype='f'), cv.MOTION_AFFINE,
                                       (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 40, 1e-5))
        except cv.error:
            m = None
    else:
        m = fit_points(matches(a, b, name))
    return checked_map(n, m)


def checked_map(n, m):
    base = grid(n)
    if m is not None and m.shape == (3, 3):
        coords = cv.perspectiveTransform(base, m)
        if not np.isfinite(coords).all() or np.max(np.abs(coords-base)) > 40:
            return base, 'fallback'
        return coords, 'projective'
    corners = base[::n-1, ::n-1].copy()
    if m is None or not np.isfinite(m).all() or np.max(np.abs(cv.transform(corners, m)-corners)) > 40:
        return base, "fallback"
    return cv.transform(base, m), "affine"


def observations(a, b):
    # 25 overlapping windows. Smooth weights suppress ambiguous observations.
    g, h = gradient(a), gradient(b)
    rows = []
    for y in np.linspace(64, len(a)-64, 5).astype(int):
        for x in np.linspace(64, len(a)-64, 5).astype(int):
            sl = np.s_[y-64:y+64, x-64:x+64]
            u, q = phase(a[sl], b[sl])
            v, _ = phase(g[sl], h[sl])
            rows.append((x, y, *u, q, np.linalg.norm(u-v), a[sl].std()))
    r = np.array(rows)
    dist = np.linalg.norm(r[:, None, :2]-r[:, :2], axis=-1)
    near = np.argsort(dist, axis=1, kind='stable')[:, 1:5]
    dev = np.linalg.norm(r[:, 2:4]-np.median(r[near, 2:4], axis=1), axis=1)
    terms = np.stack((np.clip((r[:, 4]-3)/7, 0, 1), 1/(1+(r[:, 5]/2)**2),
                      np.minimum(r[:, 6]/24, 1), 1/(1+(dev/5)**2)), axis=1)
    return r[:, :2], r[:, 2:4], terms


def models(n, obs, drop=None):
    xy, u, terms = obs
    w = np.delete(terms, drop, axis=1).prod(axis=1) if drop is not None else terms.prod(axis=1)
    base = grid(n)
    out = {'raw': base}
    if w.sum() < 1:
        return out
    out['shift'] = base + np.average(u, axis=0, weights=w).astype('f')
    if (w > .08).sum() < 6:
        return out
    design = np.column_stack((xy, np.ones(len(xy))))
    ww = w.copy()
    for _ in range(3):
        t = np.sqrt(ww[:, None])
        beta, _, rank, _ = np.linalg.lstsq(t*design, t*u, rcond=None)
        if rank < 3:
            return out
        res = u-design@beta
        ww = w/(1+(np.linalg.norm(res, axis=1)/2.5)**2)
    affine = base+cv.transform(base, beta.T)
    if np.max(np.abs(affine-base)) > 40:
        return out
    out["affine"] = affine
    # Regularized interpolation of local residuals at the 25 grid nodes.
    node = (res*w[:, None]/(w[:, None]+.25)).reshape(5, 5, 2).astype('f')
    out["local"] = affine+cv.remap(node, (base-64)*(4/(n-128)), None,
                                   cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return out


COMPLEXITY = dict(raw=0, shift=1, affine=2, local=3)


def score(a, b):
    # Mean normalized correlation after clipping the worst 1/5 of tiles.
    def tiles(im):
        k = len(im)//8
        m = im.reshape(8, k, 8, k).transpose(0, 2, 1, 3).reshape(64, -1).astype('f')
        m -= m.mean(1, keepdims=True)
        return m/np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
    return float(np.sort((tiles(a)*tiles(b)).sum(1))[13:].mean())


def candidates(a, b, obs, drop=None):
    maps = models(len(a), obs, drop)
    return {k: (m, score(a, sample(b, m))) for k, m in maps.items()}


def choose(opts, penalty, omit=None):
    mode = max((k for k in opts if k != omit),
               key=lambda k: opts[k][1]-penalty*COMPLEXITY[k])
    return opts[mode][0], mode


def register(a, b, penalty):
    return choose(candidates(a, b, observations(a.astype('f'), b.astype('f'))), penalty)
