"""Frozen ImageNet encoders with a shared per-location classification protocol."""
import argparse
import csv
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from dataset import pairs
from experiment import ROI, RESULTS, shift, write_csv

torch.set_num_threads(4)
SIZE = 384
GRID = SIZE // 8
MODELS = ("mobilenet", "resnet")


def encoder(name, size=SIZE):
    if name == "resnet":
        backbone = models.resnet18(weights="IMAGENET1K_V1")
        layers = list(backbone.children())[:-2]
        indices = (5, 6, 7)
    else:
        layers = models.mobilenet_v3_small(weights="IMAGENET1K_V1").features
        indices = (3, 8, 11)
    net = nn.Sequential(*layers).eval().to(memory_format=torch.channels_last)
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])

    @torch.no_grad()
    def extract(image):
        small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        rgb = torch.from_numpy(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        x = ((rgb.float() / 255 - mean) / std).permute(2, 0, 1).unsqueeze(0)
        features = []
        for i, layer in enumerate(net):
            x = layer(x)
            if i in indices:
                features.append(x)
            if i == indices[-1]:
                break
        return features
    return extract


def differences(a, b):
    grid = a[0].shape[-2:]
    blocks = [F.interpolate((x - y).abs(), grid, mode="bilinear", align_corners=False)
              for x, y in zip(a, b)]
    return torch.cat(blocks, 1)[0].permute(1, 2, 0).flatten(0, 1)


def classifier(width):
    return nn.Sequential(nn.BatchNorm1d(width), nn.Linear(width, 64), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(64, 1))


def train(extract):
    samples, targets = [], []
    rng = np.random.default_rng(28)
    for i, (_, first, second, mask) in enumerate(pairs("train", color=True), 1):
        diff = differences(extract(first), extract(second))
        coverage = cv2.resize(mask.astype("float32"), (GRID, GRID), interpolation=cv2.INTER_AREA)
        indices = rng.choice(GRID * GRID, 192, replace=False)
        samples.append(diff[indices])
        targets.append(coverage.ravel()[indices])
        if i % 100 == 0:
            print("train", i, flush=True)
    x = torch.cat(samples)
    y = torch.from_numpy(np.concatenate(targets))
    del samples
    head = classifier(x.size(1))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
    for epoch in range(12):
        for batch in torch.randperm(len(x)).split(1024):
            logits = head(x[batch]).flatten()
            loss = F.binary_cross_entropy_with_logits(logits, y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


@torch.no_grad()
def predict(head, a, b):
    scores = head(differences(a, b)).sigmoid().reshape(a[0].shape[-2:]).numpy()
    return cv2.resize(scores, (1024, 1024), interpolation=cv2.INTER_LINEAR)[ROI]


def calibrate(head, extract):
    hist = np.zeros((2, 101), dtype=np.int64)
    for _, first, second, mask in pairs("val", color=True):
        scores = predict(head, extract(first), extract(second))
        bins = np.floor(scores * 100).astype(int)
        for label in (0, 1):
            hist[label] += np.bincount(bins[mask[ROI] == label], minlength=101)
    fp, tp = hist[:, ::-1].cumsum(axis=1)[:, -2::-1]
    return (int(np.argmax(2 * tp / (tp + fp + hist[1].sum()))) + 1) / 100


def evaluate(model, head, extract, threshold):
    groups = defaultdict(list)
    with (RESULTS / "test.csv").open() as file:
        for row in csv.DictReader(file):
            groups[row["scene"]].append(row)
    output = []
    for i, (name, first, second, mask) in enumerate(pairs("test", color=True), 1):
        reference = extract(first)
        truth = mask[ROI]
        positives = int(truth.sum())
        cache = {}

        def counts(x, y):
            if (x, y) not in cache:
                scores = predict(head, reference, extract(shift(second, x, y)))
                predicted = scores >= threshold
                tp = int((predicted & truth).sum())
                cache[x, y] = (tp, int(predicted.sum()) - tp, positives - tp)
            return cache[x, y]

        assert len(groups[name]) == 34
        for row in groups[name]:
            dx, dy, sx, sy = [int(row[k]) for k in ("dx", "dy", "sx", "sy")]
            for prefix, values in [("", counts(dx, dy)), ("adj_", counts(dx - sx, dy - sy))]:
                for key, value in zip(("tp", "fp", "fn"), values):
                    row[prefix + key] = value
            output.append(row)
        if i % 16 == 0:
            print(model, "test", i, flush=True)
    write_csv(model + ".csv", output)


def load_head(model):
    state = torch.load(RESULTS / (model + ".pt"), weights_only=True)
    head = classifier(state["width"])
    head.load_state_dict(state["weights"])
    return head.eval(), state["threshold"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true", help="Load fitted heads and thresholds")
    args = parser.parse_args()
    for model in MODELS:
        torch.manual_seed(28)
        extract = encoder(model)
        if args.reuse:
            head, threshold = load_head(model)
        else:
            head = train(extract)
            threshold = calibrate(head, extract)
            torch.save(dict(weights=head.state_dict(), threshold=threshold, width=head[1].in_features),
                       RESULTS / (model + ".pt"))
        print(model, threshold, flush=True)
        evaluate(model, head, extract, threshold)
