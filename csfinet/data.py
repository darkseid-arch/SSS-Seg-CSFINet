"""Manifest-based sonar datasets and synchronized geometric augmentation."""
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

CLASSES = ["water_bodies", "mountain", "land", "obstructions", "background"]
COLORS = [[255, 0, 0], [255, 255, 0], [0, 255, 0], [255, 255, 255], [0, 0, 0]]


class SegmentationDataset(Dataset):
    def __init__(self, manifest, classes=5, size=None, augment=False, palette=None, ignore=255, repeat=1):
        self.path = Path(manifest).resolve()
        self.records = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(self.records, list) or not self.records or repeat < 1:
            raise ValueError("Require nonempty manifest and repeat >=1")
        self.classes, self.size, self.augment, self.ignore, self.repeat = classes, size, augment, ignore, repeat
        self.palette = json.loads(Path(palette).read_text()) if palette else [dict(rgb=rgb, id=i) for i, rgb in enumerate(COLORS)]
        for row in self.records:
            for key in ("image", "mask"):
                if not (self.path.parent / row[key]).is_file():
                    raise FileNotFoundError(self.path.parent / row[key])

    def __len__(self):
        return len(self.records) * self.repeat

    def __getitem__(self, index):
        row = self.records[index % len(self.records)]
        with Image.open(self.path.parent / row["image"]) as source:
            image = source.convert("RGB")
        with Image.open(self.path.parent / row["mask"]) as source:
            mask = np.array(source)
        if mask.ndim == 3:
            labels = np.full(mask.shape[:2], self.ignore, dtype=np.int64)
            for item in self.palette:
                labels[(mask[..., :3] == item["rgb"]).all(-1)] = item["id"]
            mask = labels
        if mask.shape != (image.height, image.width):
            raise ValueError("Image and mask sizes differ")
        if not np.all(((mask >= 0) & (mask < self.classes)) | (mask == self.ignore)):
            raise ValueError("Mask contains invalid class IDs")
        image = torch.from_numpy(np.array(image).transpose(2, 0, 1).copy()).float() / 255
        mask = torch.from_numpy(mask.astype(np.int64).copy())
        if self.size:
            image = F.interpolate(image[None], self.size, mode="bilinear", align_corners=False)[0]
            mask = F.interpolate(mask[None, None].float(), self.size, mode="nearest")[0, 0].long()
        if self.augment:
            image, mask = augment_pair(image, mask, self.ignore)
        return image, mask


def augment_pair(image, mask, ignore=255):
    for axis in (-1, -2):
        if random.random() < 0.5:
            image, mask = image.flip(axis), mask.flip(axis)
    h, w = mask.shape
    angle, scale = random.uniform(-20, 20) * math.pi / 180, random.uniform(0.8, 1.2)
    # Scale >1 samples a smaller field, implementing a synchronized random crop.
    ca, sa = math.cos(angle) / scale, math.sin(angle) / scale
    theta = image.new_tensor([[ca, -sa, random.uniform(-0.1, 0.1)], [sa, ca, random.uniform(-0.1, 0.1)]])[None]
    grid = F.affine_grid(theta, (1, 3, h, w), align_corners=False)
    if random.random() < 0.3:
        displacement = F.interpolate(torch.randn(1, 2, 4, 4), (h, w), mode="bicubic", align_corners=False) * 0.02
        grid = grid + displacement.permute(0, 2, 3, 1)
    image = F.grid_sample(image[None], grid, mode="bilinear", padding_mode="reflection", align_corners=False)[0]
    labels = F.grid_sample(mask[None, None].float(), grid, mode="nearest", align_corners=False)[0, 0].long()
    valid = F.grid_sample(torch.ones(1, 1, h, w), grid, mode="nearest", align_corners=False)[0, 0]
    labels[valid < 0.5] = ignore
    if random.random() < 0.3:
        image = (image + torch.randn_like(image) * random.uniform(0.005, 0.03)).clamp(0, 1)
    return image, labels


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def validate_disjoint(*manifests):
    seen_images, seen_groups = set(), set()
    for manifest in manifests:
        path = Path(manifest).resolve()
        rows = json.loads(path.read_text(encoding="utf-8"))
        images = [(path.parent / row["image"]).resolve() for row in rows]
        groups = {str(row["group"]) for row in rows if row.get("group") is not None}
        if len(set(images)) != len(images) or set(images) & seen_images or groups & seen_groups:
            raise ValueError("Duplicate images or overlapping acquisition groups across splits")
        seen_images.update(images)
        seen_groups.update(groups)
