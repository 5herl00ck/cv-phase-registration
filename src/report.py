"""Aggregate pixel counts, resampling whole scenes for paired confidence intervals."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from dataset import pairs
from experiment import FEATURES, LEVELS, RESULTS, ROOT, ROI, distance, shift, write_csv

FIGURES = ROOT / "figures"


def read_rows(stem="test"):
    with (RESULTS / f"{stem}.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in row.keys() - {"scene", "feature"}:
            row[key] = float(row[key]) if key == "psr" else int(row[key])
    return rows


def metrics(values):
    tp, fp, fn = np.moveaxis(values, -1, 0)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def summarize(rows, gates):
    # Same bootstrap draws for every level and method, including all four directions.
    scenes = sorted({row["scene"] for row in rows})
    assert len(scenes) == 128
    rng = np.random.default_rng(28)
    weights = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=5000)
    records = []
    for level in LEVELS:
        for feature in FEATURES:
            subset = [r for r in rows if r["level"] == level and r["feature"] == feature]
            subset.sort(key=lambda r: (r["scene"], r["dx"], r["dy"]))
            directions = 4 if level else 1
            assert len(subset) == len(scenes) * directions
            base = np.array([[r[k] for k in ("tp", "fp", "fn")] for r in subset])
            adjusted = np.array([[r[k] for k in ("adj_tp", "adj_fp", "adj_fn")] for r in subset])
            psr = np.array([r["psr"] for r in subset])
            moved = np.array([r["sx"] != 0 or r["sy"] != 0 for r in subset])
            area = 960 ** 2 * len(subset)
            # PSR=4 is the smallest grid value rejecting some validation cases
            # for both representations. The unrestricted optimum was zero.
            modes = [("raw", np.inf), ("always", 0), ("selective", 4)]
            if gates[feature] not in (0, 4):
                modes.append(("validation_best", gates[feature]))
            for mode, gate in modes:
                if mode == "raw" and feature != FEATURES[0]:
                    continue
                chosen = np.where((psr >= gate)[:, None], adjusted, base)
                tp, fp, fn = chosen.sum(axis=0)
                valid = base[:, 0] + base[:, 2] > 0
                delta = metrics(chosen[valid]) - metrics(base[valid])
                draws = weights @ chosen.reshape(len(scenes), directions, 3).sum(axis=1)
                if mode == "raw":
                    raw_draws = metrics(draws)
                if mode == "always":
                    always_draws = metrics(draws)
                low, high = np.percentile(metrics(draws) - raw_draws, [2.5, 97.5])
                vs_always = [None, None]
                if mode == "selective":
                    vs_always = np.percentile(metrics(draws) - always_draws, [2.5, 97.5])
                records.append(dict(level=level, mode=mode, feature=feature if mode != "raw" else "none",
                                    gate=gate if mode != "raw" else None, accepted=int((psr >= gate).sum()),
                                    f1=metrics(chosen.sum(axis=0)), iou=tp / (tp + fp + fn),
                                    fpr=fp / (area - tp - fn), precision=tp / (tp + fp),
                                    recall=tp / (tp + fn), cases=len(subset), positive_cases=int(valid.sum()),
                                    worse=int((delta < 0).sum()), better=int((delta > 0).sum()),
                                    shifted=int(((psr >= gate) & moved).sum()),
                                    delta_raw_ci_low=low, delta_raw_ci_high=high,
                                    delta_always_ci_low=vs_always[0], delta_always_ci_high=vs_always[1]))
    return records


def plot(records):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), layout="constrained")
    styles = [
        ("raw", "none", "Без коррекции", "#354152", "o", "-"),
        ("always", "intensity", "Яркость", "#1668a6", "o", "-"),
        ("selective", "intensity", "Яркость с порогом", "#1668a6", "s", "--"),
        ("always", "gradient", "Градиент", "#bf511a", "^", "-"),
        ("selective", "gradient", "Градиент с порогом", "#bf511a", "D", "--"),
    ]
    for ax, metric, title in zip(axes, ("f1", "fpr"), ("Коэффициент Дайса, %", "Доля ложных срабатываний, %")):
        for mode, feature, label, color, marker, style in styles:
            points = [r[metric] * 100 for r in records if r["mode"] == mode and r["feature"] == feature]
            ax.plot(LEVELS, points, color=color, label=label, marker=marker, linestyle=style,
                    linewidth=1.35, markersize=4, markerfacecolor="white" if style == "--" else color)
        ax.set_xticks(LEVELS)
        ax.set_xlabel("Сдвиг, пикс.", fontsize=9)
        ax.set_title(title, fontsize=10, loc="left")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:g}".replace(".", ",")))
        ax.tick_params(labelsize=8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
               fontsize=8, frameon=False, handlelength=2.4)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "effect.png", dpi=320)
    plt.close(fig)


def plot_example(rows, threshold):
    # Use a typical gain among right shifts, with enough labelled area to see.
    cases = [r for r in rows if r["feature"] == "intensity" and r["dx"] == 8
             and r["tp"] + r["fn"] >= 0.05 * 960 ** 2]

    def gain(row):
        raw = np.array([row[k] for k in ("tp", "fp", "fn")])
        corrected = np.array([row[k] for k in ("adj_tp", "adj_fp", "adj_fn")])
        return metrics(corrected) - metrics(raw)

    cases.sort(key=gain)
    example = cases[len(cases) // 2]
    name, first, second, mask = next(pair for pair in pairs("test") if pair[0] == example["scene"])
    truth = mask[ROI]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), layout="constrained")
    axes[0].imshow(truth, cmap="gray_r", interpolation="nearest")
    axes[0].set_title("Разметка", fontsize=10)
    for ax, dx, dy, title in [(axes[1], 8, 0, "Без коррекции"),
                              (axes[2], 8 - example["sx"], -example["sy"], "После коррекции")]:
        predicted = distance(first, shift(second, dx, dy)) >= np.float32(threshold)
        codes = truth.astype(int) * 2 + predicted.astype(int)
        palette = matplotlib.colors.ListedColormap(["#ffffff", "#eb8644", "#394557", "#00776c"])
        ax.imshow(codes, cmap=palette, vmin=0, vmax=3, interpolation="nearest")
        ax.set_title(title, fontsize=10)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_color("#b3b7c1")
    fig.savefig(FIGURES / "errors.png", dpi=400)
    plt.close(fig)
    print("Example:", name, "of", len(cases), example)


if __name__ == "__main__":
    config = json.loads((RESULTS / "parameters.json").read_text(encoding="utf-8"))
    test = read_rows()
    summary = summarize(test, config["gates"])
    write_csv("summary.csv", summary)
    plot(summary)
    plot_example(test, config["threshold"])
