"""Rebuild paired RGB crops from two WorldView-2 acquisitions. No change labels used."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

import cv2 as cv
import numpy as np
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'gaziantep'
FILES = json.loads((OUT/'sources.json').read_text())
CACHE = ROOT/'data'
RGB = CACHE/'urban'
cv.setNumThreads(1)


def save(name, rows):
    with (OUT/(name+'.csv')).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def acquire(key):
    r = FILES[key]
    p = CACHE/(key+'.tif')
    if not p.exists():
        part = p.with_suffix('.partial')
        url = r['url'].replace('s3.', 's3.us-west-2.')
        with urllib.request.urlopen(url, timeout=180) as src, part.open('wb') as dest:
            shutil.copyfileobj(src, dest)
        if digest(part) != r['sha256']:
            raise ValueError(url)
        part.replace(p)
    if digest(p) != r['sha256']:
        raise ValueError(p)
    return p


def pair(i, gray=False):
    flag = cv.IMREAD_COLOR
    images = [cv.imdecode(np.fromfile(RGB/f'{i:03d}{t}.png', np.uint8), flag) for t in 'ab']
    if gray:
        return [cv.cvtColor(im,cv.COLOR_BGR2GRAY) for im in images]
    return images


def build():
    RGB.mkdir(exist_ok=True, parents=True)
    records = []
    for side, keys in enumerate([('7324','7325'), ('7329','7330')]):
        with rasterio.open(acquire(keys[0])) as a, rasterio.open(acquire(keys[1])) as b:
            assert a.transform == b.transform and a.crs == b.crs
            assert a.crs.to_epsg() == 32637 and a.width == b.width == 17408
            print(keys, a.res, flush=True)
            for k in range(100):
                row, col = divmod(k,10)
                i = k+100*side
                x, y = (8704+(col-4.5)*1600-512, 8704+(row-4.5)*1600-512)
                cx, cy = a.transform*(x+512,y+512)
                r = dict(scene=i, tile=FILES[keys[0]]['quadkey'], x=int(x), y=int(y),
                         east=cx, north=cy, block=25*side+5*(row//2)+col//2)
                for t, ds in zip('ab', (a,b)):
                    rgb = ds.read([3,2,1], window=Window(x,y,1024,1024)).transpose(1,2,0)
                    assert rgb.shape == (1024,1024,3)
                    im = cv.resize(rgb,(512,512),interpolation=cv.INTER_AREA)
                    r['hash_'+t] = hashlib.sha256(im.tobytes()).hexdigest()
                    cv.imencode('.png', im)[1].tofile(RGB/f'{i:03d}{t}.png')
                records.append(r)
    save('scenes',records)


if __name__ == '__main__':
    build()
