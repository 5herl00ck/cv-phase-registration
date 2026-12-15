"""Read local LEVIR-CD ZIP files or the verified Parquet cache."""
import zipfile
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
HASHES = {
    "val": "93b55d2067e3dc25f9e133669d4094e41c7a9d4f4e6dc266d09579857aa17d1a",
    "test": "76ac39913ff20e2215b1d187599c95efa70d89175818b5b35041e1a9691e5f51",
}


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(split):
    path = ROOT / "data" / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    elif checksum(path) != HASHES[split]:
        raise ValueError(f"Unexpected checksum: {path}")
    return path


def pairs(split, color=False):
    archive = ROOT / "data" / f"{split}.zip"
    if split == "train" or not archive.with_suffix(".parquet").exists():
        with zipfile.ZipFile(archive) as source:
            for index in range(1, {"train": 445, "val": 64, "test": 128}[split] + 1):
                name = f"{split}_{index}.png"
                arrays = []
                for folder in ("A", "B", "label"):
                    raw = np.frombuffer(source.read(f"{folder}/{name}"), np.uint8)
                    mode = cv2.IMREAD_COLOR if color and folder != "label" else cv2.IMREAD_GRAYSCALE
                    image = cv2.imdecode(raw, mode)
                    if image is None or image.shape[:2] != (1024, 1024):
                        raise ValueError(name)
                    arrays.append(image if color else image.astype(np.float32))
                yield name, arrays[0], arrays[1], arrays[2] >= 128
        return
    source = pq.ParquetFile(prepare(split))
    expected = 64 if split == "val" else 128
    names = set()
    for batch in source.iter_batches(batch_size=4):
        for row in batch.to_pylist():
            name = row["image_name"]
            if name in names:
                raise ValueError(f"Duplicate scene: {name}")
            names.add(name)
            arrays = []
            for key in ("t1_image", "t2_image", "change_mask"):
                encoded = np.frombuffer(row[key]["bytes"], np.uint8)
                mode = cv2.IMREAD_COLOR if color and key != "change_mask" else cv2.IMREAD_GRAYSCALE
                image = cv2.imdecode(encoded, mode)
                if image is None or image.shape[:2] != (1024, 1024):
                    raise ValueError(f"Invalid frame: {name} {key}")
                arrays.append(image)
            before, after, mask = arrays
            # Eight masks contain a few foreground values of 156 or 254.
            if color:
                yield name, before, after, mask >= 128
            else:
                yield name, before.astype(np.float32), after.astype(np.float32), mask >= 128
    if len(names) != expected:
        raise ValueError(f"Expected {expected} pairs in {split}, found {len(names)}")
