"""Robust photometric refinement initialized by the phase model selector."""
import cv2 as cv
import numpy as np

from adaptive import grid, sample, score, register


def refine(a, b, mapping, mode):
    if mode == 'raw':
        return mapping, mode
    n = len(a)
    center = n / 2
    # Fit the dominant plane. Local displacements are retained as a fallback.
    sl = np.s_[12:-12:2, 12:-12:2]
    xy = grid(n)[sl].copy()
    norm = np.array([[1/center, 0, -1], [0, 1/center, -1], [0, 0, 1]])
    inv = np.linalg.inv(norm)
    x, y = cv.split(xy/center-1)
    design = np.stack((x, y, np.ones_like(x)), axis=-1).reshape(-1, 3)
    delta = (mapping[sl]-xy).reshape(-1, 2)
    h = np.eye(3)
    h[:2] += np.linalg.lstsq(design, delta, rcond=None)[0].T/center
    # Compositional updates with the reference gradient. Joint gain and
    # bias estimation prevents global brightness differences driving motion.
    gain, bias = 1., 0.
    for sigma, cutoff, steps in [(1.4, 12, 4), (.55, 6, 6)]:
        ref, mov = [cv.GaussianBlur(t.astype('f'), (0, 0), sigma) for t in (a, b)]
        gx = cv.Sobel(ref, cv.CV_32F, 1, 0, scale=.125)[sl]
        gy = cv.Sobel(ref, cv.CV_32F, 0, 1, scale=.125)[sl]
        target = ref[sl]
        if mode == 'shift':
            columns = [gx, gy]
        else:
            radial = x*gx+y*gy
            columns = [x*gx, y*gx, gx, x*gy, y*gy, gy, -x*radial, -y*radial]
        columns.extend([target/128, np.ones_like(x)])
        jac = np.stack(columns, -1).reshape(-1, len(columns)).astype('d')
        texture = (1/np.sqrt(1+(gx*gx+gy*gy)/100)).ravel()
        for _ in range(steps):
            coords = cv.perspectiveTransform(xy, inv@h@norm)
            residual = (gain*sample(mov, coords)+bias-target).astype('d').ravel()
            weight = texture/np.sqrt(1+(residual/cutoff)**2)
            ok, update = cv.solve(jac*weight[:, None], -residual*weight,
                                  flags=cv.DECOMP_NORMAL | cv.DECOMP_CHOLESKY)
            if not ok or not np.isfinite(update).all():
                return mapping, mode
            vec = update.ravel()
            step = np.eye(3)
            if mode == 'shift':
                step[:2, 2] = vec[:2]/center
            else:
                step.flat[:8] += vec[:8]/center
            h = h@step
            gain *= 1+vec[-2]/128
            bias += vec[-1]
            if not .5 < gain < 2 or np.max(np.abs(vec[:-2])) > 5:
                return mapping, mode
    refined = cv.perspectiveTransform(grid(n), inv@h@norm)
    if (not np.isfinite(refined).all() or np.max(np.abs(refined-grid(n))) > 40
            or score(a, sample(b, refined)) < score(a, sample(b, mapping))):
        return mapping, mode
    return refined, 'fine_shift' if mode == 'shift' else 'projective'


def register_refined(a, b, penalty=.01):
    return refine(a, b, *register(a, b, penalty))
