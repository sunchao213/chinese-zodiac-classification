import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from .common import load_classes

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def read_records(root, split, classes=None):
    root = Path(root).resolve()
    if split not in ("train", "valid", "test"):
        raise ValueError("split must be train, valid or test")
    classes = classes or load_classes(root)
    records = []
    seen = set()
    for number, line in enumerate((root / f"{split}.txt").read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        path, label = line.rsplit(None, 1)
        path = path.replace("\\", "/")
        label = int(label)
        full = (root / path).resolve()
        if not full.is_relative_to(root) or len(Path(path).parts) != 3:
            raise ValueError(f"Unsafe dataset path at line {number}: {path}")
        if not 0 <= label < 12 or Path(path).parts[:2] != (split, classes[label]["folder"]):
            raise ValueError(f"Class/split mismatch at line {number}: {path}")
        if full in seen:
            raise ValueError(f"Repeated list entry: {path}")
        if not full.is_file():
            raise FileNotFoundError(full)
        seen.add(full)
        records.append((path, label))
    if not records:
        raise ValueError(f"Empty split: {split}")
    if {label for _, label in records} != set(range(12)):
        raise ValueError(f"{split} must contain all 12 classes")
    return records


def fingerprint(root, classes, splits=("train", "valid")):
    """Hash actual bytes in fixed order; do not read test during training."""
    import json
    digest = hashlib.sha256(json.dumps(classes, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for split in splits:
        for path, label in read_records(root, split, classes):
            digest.update(f"{path}\t{label}\n".encode("utf-8"))
            digest.update(hashlib.sha256((Path(root) / path).read_bytes()).digest())
    return digest.hexdigest()


def open_rgb(source):
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("P", "RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            background.alpha_composite(rgba)
            return background.convert("RGB")
        return image.convert("RGB")


def preprocess(image, size=224, augmentation="none", mean=MEAN, std=STD):
    # Preserve the whole animal instead of cutting it off with a center crop.
    image = ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR, color=(255, 255, 255))
    if augmentation not in ("none", "basic", "strong"):
        raise ValueError("Unknown augmentation")
    if augmentation != "none" and random.random() < 0.5:
        image = ImageOps.mirror(image)
    if augmentation == "strong":
        image = image.rotate(random.uniform(-10, 10), resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255))
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
        image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1))


class ImageDataset:
    """Map-style dataset accepted by Paddle DataLoader; labels come from txt, not alphabetical sorting."""

    def __init__(self, root, split, classes, size=224, augmentation="none", limit_per_class=None):
        self.root = Path(root)
        self.records = read_records(root, split, classes)
        if limit_per_class is not None:
            if limit_per_class < 1:
                raise ValueError("limit_per_class must be positive")
            counts = [0] * 12
            selected = []
            for record in self.records:
                if counts[record[1]] < limit_per_class:
                    selected.append(record)
                    counts[record[1]] += 1
            self.records = selected
        self.size, self.augmentation = size, augmentation

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        image = preprocess(open_rgb(self.root / path), self.size, self.augmentation)
        return image, np.int64(label)

