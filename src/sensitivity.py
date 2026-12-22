"""Paired sensitivity checks with fixed weights and original test shifts."""
from collections import defaultdict

from dataset import pairs
from experiment import ROI, shift, write_csv
from neural import encoder, load_head, predict
from report import read_rows


def cases(model):
    return [r for r in read_rows(model)
            if r["feature"] == "intensity" and r["level"] in (0, 8)]


def scale_check():
    groups = defaultdict(list)
    for row in cases("mobilenet"):
        groups[row["scene"]].append(row)
    head, threshold = load_head("mobilenet")
    networks = {size: encoder("mobilenet", size) for size in (384, 768)}
    records = []
    for i, (name, first, second, mask) in enumerate(pairs("test", color=True), 1):
        truth = mask[ROI]
        positives = int(truth.sum())
        for size, extract in networks.items():
            ref = extract(first)
            cache = {}
            for row in groups[name]:
                item = dict(size=size, scene=name, level=row["level"], dx=row["dx"], dy=row["dy"])
                for prefix in ("", "adj_"):
                    x = row["dx"] - (row["sx"] if prefix else 0)
                    y = row["dy"] - (row["sy"] if prefix else 0)
                    if (x, y) not in cache:
                        pred = predict(head, ref, extract(shift(second, x, y))) >= threshold
                        tp = int((pred & truth).sum())
                        cache[x, y] = (tp, int(pred.sum()) - tp, positives - tp)
                    for key, value in zip(("tp", "fp", "fn"), cache[x, y]):
                        item[prefix + key] = value
                        if size == 384:
                            assert value == row[prefix + key], (name, key, value)
                records.append(item)
        if i % 16 == 0:
            print("Scenes:", i, flush=True)
    assert len(records) == 128 * 5 * 2
    write_csv("scale.csv", records)
    for size in networks:
        for level in (0, 8):
            group = [r for r in records if r["size"] == size and r["level"] == level]
            for prefix in ("", "adj_"):
                tp, fp, fn = [sum(r[prefix + key] for r in group) for key in ("tp", "fp", "fn")]
                print(size, level, prefix, 200 * tp / (2 * tp + fp + fn))


def peak_check():
    records = []
    for model in ("test", "mobilenet", "resnet"):
        rows = [r for r in cases(model) if r["level"] == 8]
        assert len(rows) == 512
        for strong in (False, True):
            group = [r for r in rows if (r["psr"] >= 4) == strong]
            bg = sum(960**2 - r["tp"] - r["fn"] for r in group)
            before, after = [sum(r[k] for r in group) / bg for k in ("fp", "adj_fp")]
            worse = sum(r["adj_fp"] > r["fp"] for r in group)
            records.append(dict(model=model, strong=strong, cases=len(group), fpr=before,
                                adjusted_fpr=after, increased_fp=worse))
            print(records[-1], flush=True)
    write_csv("peak_errors.csv", records)


if __name__ == "__main__":
    peak_check()
    scale_check()
