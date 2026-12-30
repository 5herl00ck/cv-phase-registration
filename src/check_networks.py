"""Apply the two existing frozen classifiers to the original real pairs only."""
import argparse

import numpy as np
import torch

from adaptive import sample, grid
from benchmark import ROOT, full, real_pairs, write
from dataset import checksum
from experiment import ROI
from neural import encoder, load_head, predict, MODELS


def evaluate(split):
    # The optional local copies are official TorchVision ImageNet-1K V1 files.
    import shutil
    cache = ROOT / 'tmp' / 'torch'
    torch.hub.set_dir(str(cache))
    (cache/'checkpoints').mkdir(exist_ok=True, parents=True)
    for name in ['resnet18-f37072fd.pth', 'mobilenet_v3_small-047dcff4.pth']:
        src = ROOT/'data'/name
        if src.exists():
            assert checksum(src).startswith(src.stem.split('-')[-1])
            shutil.copyfile(src, cache/'checkpoints'/name)
    torch.set_num_threads(2)
    models = {n: (encoder(n), *load_head(n)) for n in MODELS}
    rows = []
    for i, (scene, a, b, mask) in enumerate(real_pairs(split)):
        truth = mask[ROI]
        views = {'raw': b}
        for method in ('phase', 'adaptive'):
            with np.load(ROOT/'tmp'/split/(scene+method+'.npz')) as file:
                mapping = grid(512)+file['delta']
            views[method] = sample(b, full(mapping))
        for name, (extract, head, threshold) in models.items():
            first = extract(a)
            for method, view in views.items():
                pred = predict(head, first, extract(view)) >= threshold
                rows.append(dict(scene=scene, model=name, method=method, threshold=threshold,
                                 tp=int((pred & truth).sum()), fp=int((pred & ~truth).sum()),
                                 fn=int((~pred & truth).sum())))
        if i % 20 == 0:
            print(split, i, flush=True)
    write(split+'_net', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['levir', 'side'])
    evaluate(parser.parse_args().split)
