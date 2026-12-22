"""Generate all cross-detector figures and diagnostics from local measurements."""
import numpy as np
from matplotlib.colors import ListedColormap

from dataset import pairs
from experiment import ROI, RESULTS, LEVELS, distance, shift, write_csv
from neural import MODELS, load_head, encoder, predict
from report import FIGURES, plt, read_rows, summarize

LABELS = {"test": "Индекс сходства", "mobilenet": "MobileNetV3-Small", "resnet": "ResNet-18"}
COLORS = ("#34465b", "#067967", "#bd500d")


def geometry(rows):
    records = []
    for feature in ("intensity", "gradient"):
        base = {r["scene"]: r for r in rows if r["level"] == 0 and r["feature"] == feature}
        for level in LEVELS[1:]:
            group = [r for r in rows if r["level"] == level and r["feature"] == feature]
            for label in ("all", "weak", "strong"):
                errors = []
                for r in group:
                    if label != "all" and (r["psr"] < 4) != (label == "weak"):
                        continue
                    zero = base[r["scene"]]
                    errors.append(np.hypot(r["sx"] - zero["sx"] - r["dx"],
                                           r["sy"] - zero["sy"] - r["dy"]))
                e = np.array(errors)
                records.append(dict(feature=feature, level=level, group=label, count=len(e),
                                    exact=int((e == 0).sum()), within_one=int((e <= 1).sum()),
                                    mean_error=e.mean(), p95=np.percentile(e, 95)))
    write_csv("geometry.csv", records)


def comparison():
    all_rows = []
    controls = []
    directional = []
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6), layout="constrained")
    for ax, (model, label) in zip(axes, LABELS.items()):
        rows = read_rows(model)
        for dx, dy in [(8, 0), (-8, 0), (0, 8), (0, -8)]:
            subset = [r for r in rows if r["feature"] == "intensity" and (r["dx"], r["dy"]) == (dx, dy)]
            assert len(subset) == 128
            scores = {}
            for prefix in ("", "adj_"):
                tp, fp, fn = [sum(r[prefix + key] for r in subset) for key in ("tp", "fp", "fn")]
                scores[prefix + "f1"] = 2 * tp / (2 * tp + fp + fn)
            directional.append(dict(model=model, dx=dx, dy=dy, **scores))
        records = summarize(rows, {"intensity": 0, "gradient": 0})
        for level in LEVELS:
            negatives = [r for r in rows if r["level"] == level and r["feature"] == "intensity"
                         and r["tp"] + r["fn"] == 0]
            assert len(negatives) == (56 if level else 14)
            for key in ("fp", "adj_fp"):
                rates = np.array([r[key] / 960**2 for r in negatives])
                controls.append(dict(model=model, level=level, mode=key, mean=rates.mean(),
                                     median=np.median(rates), maximum=rates.max()))
        all_rows.extend(dict(detector=model, **row) for row in records)
        for color, feature, caption in zip(COLORS, ("none", "intensity", "gradient"),
                                           ("Без коррекции", "Яркость", "Градиент")):
            scores = [100 * r["f1"] for r in records if r["feature"] == feature and r["mode"] != "selective"]
            ax.plot(LEVELS, scores, marker="o", markersize=3, color=color, label=caption)
        ax.set_title(label, fontsize=10)
        ax.set_xticks(LEVELS)
        ax.set_xlabel("Сдвиг, пикс.", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Коэффициент Дайса, %", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
               fontsize=8, frameon=False)
    fig.savefig(FIGURES / "comparison.png", dpi=320)
    plt.close(fig)
    write_csv("comparison.csv", all_rows)
    write_csv("negatives.csv", controls)
    write_csv("directions.csv", directional)


def examples(rows):
    nets = {name: (encoder(name), *load_head(name)) for name in MODELS}
    cases = {r["scene"]: r for r in rows if r["feature"] == "intensity" and r["dx"] == 8}
    expected = {(model, r["scene"]): r for model in LABELS for r in read_rows(model)
                if r["feature"] == "intensity" and r["dx"] == 8}
    # Reuse the earlier SSIM example and a negative control with no labelled change.
    names = ["test_33.png", sorted(k for k, r in cases.items() if not r["tp"] + r["fn"])[0]]
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.8), layout="constrained")
    palette = ListedColormap(["#ffffff", "#e87930", "#34465b", "#087966"])
    for name, a, b, mask in pairs("test", color=True):
        if name not in names:
            continue
        row = cases[name]
        dx, dy = 8 - row["sx"], -row["sy"]
        truth = mask[ROI]
        ax = axes[names.index(name)]
        ax[0].imshow(truth, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax[0].set_ylabel(f"Пара {name[5:-4]}", fontsize=9)
        for j, model in enumerate(LABELS, 1):
            if model == "test":
                # Decode grayscale exactly as in the SSIM experiment.
                _, gray_a, gray_b, _ = next(p for p in pairs("test") if p[0] == name)
                prediction = distance(gray_a, shift(gray_b, dx, dy)) >= 0.9
            else:
                extract, head, threshold = nets[model]
                prediction = predict(head, extract(a), extract(shift(b, dx, dy))) >= threshold
            codes = truth.astype(int) * 2 + prediction.astype(int)
            ax[j].imshow(codes, cmap=palette, vmin=0, vmax=3, interpolation="nearest")
            _, fp, fn, tp = np.bincount(codes.ravel(), minlength=4)
            saved = expected[model, name]
            assert (tp, fp, fn) == (saved["adj_tp"], saved["adj_fp"], saved["adj_fn"])
            print(name, model, tp, fp, fn)
    for ax, title in zip(axes[0], ["Разметка", *LABELS.values()]):
        ax.set_title(title, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_color("#a3abb4")
    fig.savefig(FIGURES / "examples.png", dpi=340)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    rows = read_rows()
    geometry(rows)
    comparison()
    examples(rows)
