"""Generate 32 labelled synthetic block pairs and check absolute translation errors."""
from collections import Counter

import cv2
import numpy as np

from experiment import ROOT, FEATURES, OFFSETS, estimate, shift, spectrum, write_csv

DIRECTORY = ROOT / "synthetic"


def block(seed, replacements):
    rng = np.random.default_rng(seed)
    before = np.full((1024, 1024), 72, np.uint8)
    after = before.copy()
    changed = rng.choice(64, replacements, replace=False)
    for index in range(64):
        x, y = 128 * (index % 8), 128 * (index // 8)
        for image in (before, after):
            if image is after and index not in changed:
                image[y:y+128, x:x+128] = before[y:y+128, x:x+128]
                continue
            left, top = rng.integers(8, 42, 2)
            width, height = rng.integers(35, 78, 2)
            roof = image[y+top:y+top+height, x+left:x+left+width]
            roof[:] = int(rng.integers(125, 225))
            roof[:, :width//2] += 18
    mask = ((before != 72) ^ (after != 72)).astype(np.uint8) * 255
    return before, after, mask


def main():
    DIRECTORY.mkdir(exist_ok=True)
    records = []
    summary = Counter()
    for seed in range(28, 36):
        for count in (0, 16, 32, 48):
            pair = f"block_{seed}_{count}"
            a, b, mask = block(seed, count)
            for tag, image in zip(("a", "b", "mask"), (a, b, mask)):
                if not cv2.imwrite(str(DIRECTORY / f"{pair}_{tag}.png"), image):
                    raise OSError(pair)
            for feature in FEATURES:
                ref = spectrum(a.astype(np.float32), feature)
                for dx, dy in OFFSETS:
                    moving = shift(b, dx, dy).astype(np.float32)
                    sx, sy, psr = estimate(ref, spectrum(moving, feature))
                    summary[count, feature] += int((dx, dy) == (sx, sy))
                    records.append(dict(pair=pair, replaced=count, feature=feature,
                                        dx=dx, dy=dy, sx=sx, sy=sy, psr=psr))
    write_csv("control.csv", records)
    print(summary)


if __name__ == "__main__":
    main()
