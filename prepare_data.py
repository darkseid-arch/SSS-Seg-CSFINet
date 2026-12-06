"""Generate synthetic pipeline data or deterministic source-group splits."""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

COLORS = np.array([[255, 0, 0], [255, 255, 0], [0, 255, 0], [255, 255, 255], [0, 0, 0]], dtype=np.uint8)


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def demo(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    yy, xx = np.mgrid[:args.size, :args.size]
    for split, n in (("train", 4), ("val", 2), ("test", 2)):
        records = []
        for i in range(n):
            mask = ((xx * 5 // args.size + i) % 5).astype(np.uint8)
            intensity = np.array([35, 190, 130, 230, 75])[mask]
            intensity = intensity + 10 * np.sin(yy / 4) + rng.normal(0, 8, mask.shape)
            image = np.repeat(np.clip(intensity, 0, 255)[..., None], 3, axis=2).astype(np.uint8)
            image_name, mask_name = f"{split}_{i}.png", f"{split}_{i}_mask.png"
            Image.fromarray(image).save(out / image_name)
            Image.fromarray(COLORS[mask] if split == "val" else mask).save(out / mask_name)
            records.append(dict(image=image_name, mask=mask_name, group=f"synthetic_{split}_{i}"))
        save(out / f"{split}.json", records)


def split(args):
    images = sorted(p.resolve() for p in Path(args.images).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    if len({p.stem for p in images}) != len(images):
        raise ValueError("Duplicate image stems")
    mapping = json.loads(Path(args.groups).read_text()) if args.groups else {}
    grouped = {}
    for image in images:
        group = str(mapping[image.name]) if args.groups else image.stem
        mask = Path(args.masks).resolve() / (image.stem + args.mask_suffix)
        if not mask.is_file():
            raise FileNotFoundError(mask)
        grouped.setdefault(group, []).append((image, mask))
    keys = sorted(grouped)
    if len(keys) < 3:
        raise ValueError("At least three source groups are required")
    random.Random(args.seed).shuffle(keys)
    ntrain = max(1, min(len(keys) - 2, round(0.7 * len(keys))))
    nval = max(1, min(len(keys) - ntrain - 1, round(0.2 * len(keys))))
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, chosen in zip(("train", "val", "test"), (keys[:ntrain], keys[ntrain:ntrain + nval], keys[ntrain + nval:])):
        records = [dict(image=os.path.relpath(image, out), mask=os.path.relpath(mask, out), group=group)
                   for group in chosen for image, mask in grouped[group]]
        save(out / f"{name}.json", records)
    save(out / "split_info.json", dict(seed=args.seed, groups=len(keys), source_images=len(images),
        note="Splits are made before augmentation. Group proportions approximate 7:2:1; image counts depend on group sizes."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--size", type=int, default=64)
    s = sub.add_parser("split")
    s.add_argument("--images", required=True)
    s.add_argument("--masks", required=True)
    s.add_argument("--mask-suffix", default=".png")
    s.add_argument("--groups", help="JSON mapping each image filename to its source/acquisition group")
    for p in (d, s):
        p.add_argument("--output", required=True)
        p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "demo":
        if args.size < 32:
            parser.error("Demo size must be >=32")
        demo(args)
    else:
        split(args)
