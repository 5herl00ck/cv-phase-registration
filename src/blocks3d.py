"""Generate two-date Blender meshes and projected reference data on the CPU.

World axes use image conventions (+y down). Parallel oblique projection is
followed by a plane homography. Visible horizontal surfaces have known height.
Facades and ambiguous boundaries are excluded from correspondence scoring.
"""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "city"
N = 384
Y, X = np.indices((N, N), dtype=np.float32)
GRID = np.dstack((X, Y))
REGIMES = ("identity", "shift", "affine", "oblique")
cv.setNumThreads(1)


def parameters(i):
    # Four independent scenes per group of four seeds, stratified by regime.
    rng = np.random.default_rng(90731 + i)
    regime = i % 4
    h = np.eye(3)
    if regime >= 2:
        angle = rng.choice([-1, 1]) * rng.uniform(.5, 3)
        h[:2] = cv.getRotationMatrix2D((192, 192), angle, rng.uniform(.976, 1.024))
    if regime:
        h[:2, 2] += rng.uniform(-7, 7, 2)
    tilt = np.zeros(2)
    if regime == 3:
        h[2, :2] = rng.uniform(-3e-5, 3e-5, 2)
        az = rng.uniform(0, 2*np.pi)
        tilt = np.array([np.cos(az), np.sin(az)]) * rng.uniform(.18, .52)
    return rng, h, tilt


def city(rng):
    # Ground reflectance, roads, painted markings and varying vegetation.
    g = rng.normal(100, 8, (N, N)).astype('f')
    g += cv.resize(rng.normal(0, 14, (24, 24)).astype('f'), (N, N), interpolation=cv.INTER_CUBIC)
    for way in (g, g.T):
        for x in range(0, N+1, 96):
            way[:, max(0, x-9):x+10] = 146
            way[:, max(0, x-7):x+8] = 68
            for y in range(0, N, 14):
                way[y:y+7, max(0, x-1):x+1] = 172
    for _ in range(320):
        x, y = rng.integers(10, N-10, 2)
        if min(x % 96, y % 96) < 11 or max(x % 96, y % 96) > 85:
            continue
        r = int(rng.integers(2, 7))
        cv.circle(g, (x+2, y+2), r, 43, -1)
        cv.circle(g, (x, y), r, float(rng.uniform(66, 122)), -1)
        cv.circle(g, (x-1, y-1), r//2, 134, -1)
    g += rng.normal(0, 4, g.shape).astype('f')
    changed = set(rng.choice(64, int(rng.integers(5, 14)), replace=False))
    buildings = []
    for k in range(64):
        x, y = (k % 8)*48, (k//8)*48
        cx = x + (28 if x % 96 == 0 else 20)
        cy = y + (28 if y % 96 == 0 else 20)
        w, d = rng.uniform(15, 29, 2)
        xy = cv.boxPoints(((cx+rng.uniform(-2, 2), cy+rng.uniform(-2, 2)),
                           (w, d), rng.uniform(-10, 10)))
        z = rng.uniform(5, 31)
        before = bool(rng.random() < .78)
        vertices = np.column_stack((np.vstack((xy, xy)), [0.]*4+[z]*4))
        buildings.append((k+1, vertices, (before, before ^ (k in changed)), rng.uniform(132, 228)))
    return g, buildings


def mesh_for_date(city_blocks, date, use_blender):
    selected = [b for b in city_blocks if b[2][date]]
    verts = np.vstack([b[1] for b in selected]).astype('f')
    if use_blender:
        import bpy
        mesh = bpy.data.meshes.new("Blocks")
        faces = [(0, 3, 2, 1), (4, 5, 6, 7)] + [
            (j, (j+1) % 4, (j+1) % 4+4, j+4) for j in range(4)]
        mesh.from_pydata(verts.tolist(), [], [tuple(t+8*k for t in f)
                         for k in range(len(selected)) for f in faces])
        mesh.update()
        assert not mesh.validate()
        obj = bpy.data.objects.new("Buildings_" + str(date), mesh)
        bpy.context.collection.objects.link(obj)
        mesh.vertices.foreach_get("co", verts.ravel())
    return [(b[0], v, b[3]) for b, v in zip(selected, verts.reshape(-1, 8, 3))]


def poly(img, pts, value):
    cv.fillConvexPoly(img, np.rint(pts*256).astype('i'), float(value), shift=8)


def project(xy, h):
    return cv.perspectiveTransform(np.asarray(xy, 'f').reshape(-1, 1, 2), h).reshape(xy.shape)


def render(ground, objects, h, tilt, sun, rng):
    img = cv.warpPerspective(ground, h, (N, N), borderMode=cv.BORDER_REFLECT_101)
    surface = np.zeros((N, N), 'float32')
    ids = np.zeros((N, N), 'int32')
    shadows = np.ones_like(surface)
    footprint = np.zeros_like(ids)
    for key, v, color in objects:
        poly(footprint, v[:4, :2], key)
        shadow = project(v[:, :2]+v[:, 2:]*sun, h)
        poly(shadows, cv.convexHull(shadow).reshape(-1, 2), .63)
    img *= shadows
    # Draw visible walls and roofs in order of increasing height. Footprints
    # are disjoint. Only roofs and ground enter the height/flow evaluation.
    for key, v, color in sorted(objects, key=lambda x: x[1][4, 2]):
        coords = project(v[:, :2]+v[:, 2:]*tilt, h)
        hull = cv.convexHull(coords).reshape(-1, 2)
        for layer, value in ((img, color*.53), (ids, -1), (surface, -1)):
            poly(layer, hull, value)
        roof = coords[4:]
        for layer, value in ((img, color), (ids, key), (surface, v[4, 2])):
            poly(layer, roof, value)
        mid = (roof[:2] + roof[3:1:-1])*.5
        poly(img, np.vstack([roof[:2], mid[::-1]]), color*.84)
        poly(img, roof.mean(0) + .22*(roof-roof.mean(0)), color*.66)
    img = cv.GaussianBlur(img, (5, 5), .7)
    img = img*rng.uniform(.91, 1.09)+rng.normal(0, 2.2, img.shape)
    return img.clip(0, 255).astype('uint8'), ids, surface, footprint


def make(i, blender=False, save_scene=False):
    rng, h, tilt = parameters(i)
    ground, buildings = city(rng)
    if blender:
        import bpy
        bpy.ops.wm.read_factory_settings(use_empty=True)
    views, lighting = [], []
    sun = rng.uniform(-.7, .7, 2)
    for t in range(2):
        mesh = mesh_for_date(buildings, t, blender)
        lighting.append(sun + t*rng.uniform(-.19, .19, 2))
        views.append(render(ground, mesh, h if t else np.eye(3), tilt*t, lighting[-1], rng))
    a, ia, za, fa = views[0]
    b, ib, zb, fb = views[1]
    target = project(GRID + za[:, :, None]*tilt, h)
    ix, iy = np.rint(target).astype('i').transpose(2, 0, 1)
    inside = (ix>=0) & (ix<N) & (iy>=0) & (iy<N)
    visible = inside & (ia >= 0) & (ia == ib[iy.clip(0, N-1), ix.clip(0, N-1)])
    visible = cv.erode(visible.astype('uint8'), np.ones((3, 3), 'uint8')).astype(bool)
    if save_scene:
        for obj in bpy.context.scene.objects:
            obj.hide_render = obj.name.endswith("1")
            obj.hide_viewport = obj.hide_render
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f'{i:04d}.blend'))
    return dict(a=a, b=b, mask=fa != fb, height_a=za, height_b=zb, visible=visible,
                flow=(target-GRID).astype('f'), H=h, tilt=tilt, sun=sun)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=512)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--blender', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for i in range(args.start, args.start+args.count):
        data = make(i, args.blender, args.blender and i == 131)
        # Reconstruct the dense reference field from H, tilt and height_a.
        data.pop('flow')
        np.savez_compressed(OUT / f'{i:04d}.npz', **data)
        if i % 32 == 0:
            print(i, flush=True)
