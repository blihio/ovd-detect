"""从已有标注图生成配对退化子集，沿用原图的标注和坐标。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image

from ovd import dataset


def degrade(image: Image.Image, kind: str) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    if kind == "low_light":
        rgb = 0.55 * rgb ** 1.75
    elif kind == "backlight":
        position = np.linspace(0, 1, image.width, dtype=np.float32)
        glare = (0.88 * np.exp(-((position - 0.88) / 0.20) ** 2))[None, :, None]
        rgb = (0.58 * rgb ** 1.4) * (1 - glare) + glare
    elif kind == "motion_blur":
        length = min(21, max(7, (max(image.size) // 50) | 1))
        kernel = np.zeros((length, length), dtype=np.float32)
        kernel[length // 2, :] = 1 / length
        rgb = cv2.filter2D(rgb, -1, kernel)
    elif kind == "haze":
        rgb = 0.40 * rgb + 0.60 * 0.9
    else:
        raise ValueError(f"未知退化类型 {kind!r}")
    return Image.fromarray(np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/testset/annotations.json"))
    parser.add_argument("--out", type=Path, default=Path("data/raw/degraded"))
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    images, annotations, categories = dataset.load(args.data)
    by_image = defaultdict(list)
    for annotation in annotations:
        by_image[annotation["image_id"]].append(annotation)

    by_category = defaultdict(list)
    for image_id in sorted(by_image):
        largest = max(by_image[image_id], key=lambda a: (
            (a["box"][2] - a["box"][0]) * (a["box"][3] - a["box"][1])))
        by_category[largest["label"]].append(image_id)
    kinds = ["low_light", "backlight", "motion_blur", "haze"] * 3
    if len(by_category) < len(kinds):
        parser.error("需要至少 12 个标注类别，以便每张样图取自不同主类")

    rng = random.Random(args.seed)
    selected = rng.sample(sorted(by_category), len(kinds))
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    degraded_images, degraded_annotations = {}, []
    for kind, category in zip(kinds, selected):
        image_id = rng.choice(by_category[category])
        src = Path(dataset.image_path(args.data.parent, images[image_id]))
        output_id = f"{kind}_{Path(str(image_id)).stem}.png"
        relative_path = Path("images") / output_id
        with Image.open(src) as original:
            degrade(original, kind).save(args.out / relative_path)
        degraded_images[output_id] = {**images[image_id], "id": output_id,
                                      "file": relative_path.as_posix(),
                                      "source_image_id": image_id, "degradation": kind}
        degraded_annotations.extend({**ann, "image_id": output_id} for ann in by_image[image_id])
    dataset.save(args.out / "annotations.json", degraded_images, degraded_annotations, categories)
    print(f"Generated {len(degraded_images)} paired degraded images in {args.out}")


if __name__ == "__main__":
    main()
