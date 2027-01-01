"""Check annotation provenance, scene membership, all summaries and optional local PNGs."""
import argparse
from collections import Counter
import hashlib

import numpy as np

from urban_data import read, pair
from urban_stats import report, objects, SCENES, TYPES, CODES, BLOCK
from urban_points import review
from urban_registration import METHODS


def verify(images=False):
    assert [int(r['scene']) for r in SCENES] == list(range(200))
    assert [int(r['scene']) for r in read('types')] == list(range(200))
    assert Counter(TYPES) == dict(R=33,C=76,M=55,O=36)
    assert Counter(BLOCK) == dict.fromkeys(range(50),4)
    centers = np.array([[float(r['east']),float(r['north'])] for r in SCENES])
    gaps = np.max(np.abs(centers[:,None]-centers),axis=-1)
    np.fill_diagonal(gaps,np.inf)
    assert gaps.min()>=312.5
    visual,marked = read('visual'),read('landmarks')
    assert len(visual)==len(marked)==157
    assert [(r['scene'],r['surface']) for r in visual]==[(r['scene'],r['surface']) for r in marked]
    expected=set()
    for c in CODES:
        ids = np.where(np.array(TYPES)==c)[0]
        expected.update(ids[int((k+.5)*len(ids)/20)] for k in range(20))
    assert expected=={int(r['scene']) for r in marked}
    selected=[r for r in marked if r['keep']=='1']
    assert len({r['scene'] for r in selected})==77
    assert Counter(r['surface'] for r in selected)==dict(roof=96,ground=30)
    auto = read('candidates')
    inspected = read('review')
    assert len(auto)==1650 and len(inspected)==551
    check=[p for i in range(200) for p in review([r for r in auto if int(r['scene'])==i])]
    assert check==read('sample')==[{k:v for k,v in r.items() if k!='surface'} for r in inspected]
    assert len(read('modes'))==200*len(METHODS)
    assert len({(r['scene'],r['method']) for r in read('modes')})==200*len(METHODS)
    sources=dict(auto=auto,visual=marked,review=inspected)
    errors=read('errors')
    assert Counter(r['source'] for r in errors)==dict(auto=1650,visual=126,review=459)
    assert len(set((r['source'],r['idx']) for r in errors))==len(errors)
    for r in errors:
        p=sources[r['source']][int(r['idx'])]
        assert p.get('keep','1')=='1' and p.get('surface')!='unclear'
        assert p['scene']==r['scene']
        x,y,u,v = [float(p[k]) for k in 'xyuv']
        assert all(0<=t<512 for t in (x,y,u,v))
        assert abs(float(r['raw'])-np.hypot(u-x,v-y))<2e-5
        assert all(0<=float(r[k])<800 for k in METHODS)
    boxes=read('objects')
    assert len(set(r['scene'] for r in boxes))==23
    assert Counter(r['state'] for r in boxes)==dict(roof=36,level=16,site=11)
    assert sorted(int(r['idx']) for r in read('changes'))==list(range(63))
    for r in read('changes'):
        box=boxes[int(r['idx'])]
        assert all(box[k]==r[k] for k in ('scene','state'))
        assert 0<=int(box['left'])<int(box['right'])<=352
        assert 0<=int(box['top'])<int(box['bottom'])<=352
    for name,rows in zip(('summary','contrasts','by_scene','object_scores'),
                         (*report(),list(objects())),strict=True):
        assert read(name)==[{k:str(v) for k,v in r.items()} for r in rows],name
    if images:
        for i,r in enumerate(SCENES):
            for t,im in zip('ab',pair(i)):
                assert im.shape==(512,512,3)
                assert hashlib.sha256(im.tobytes()).hexdigest()==r['hash_'+t]
    print('Verified sampling, annotations, errors, counts, contrasts and AUC.',
          'Verified 400 crops.' if images else '')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--images',action='store_true')
    verify(parser.parse_args().images)
