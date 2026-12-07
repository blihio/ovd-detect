# -*- coding: utf-8 -*-
"""数据集读写：极简 COCO 风格 JSON（类别用字符串，不用整数 id）

格式
----
{
  "images":      [{"id": "a.jpg", "file": "images/a.jpg"}],
  "annotations": [{"image_id": "a.jpg", "label": "cup",
                   "box": [x1, y1, x2, y2], "rare": false}],
  "categories":  ["cup", "book"]          # 可选，缺省从 annotations 推断
}

为什么不用标准 COCO：
    任务的类别是"任意字符串"。标准 COCO 的 category_id 必须是整数，
    会让"任意类别"的登记变得别扭；直接用字符串更贴合任务设定，
    也省掉 pycocotools 的编译麻烦。
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple


def load(path: str) -> Tuple[Dict, List[Dict], List[str]]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    images = {im["id"]: im for im in raw.get("images", [])}
    anns = raw.get("annotations", [])
    cats = raw.get("categories") or sorted({a["label"] for a in anns})
    return images, anns, list(cats)


def to_gt(anns: List[Dict]) -> List[Dict]:
    return [{"image_id": a["image_id"], "label": a["label"],
             "box": [float(v) for v in a["box"]]} for a in anns]


def rare_labels(anns: List[Dict]) -> List[str]:
    """返回被标记为 rare 的类别（用于 AP_rare）。"""
    out = []
    for a in anns:
        if a.get("rare") and a["label"] not in out:
            out.append(a["label"])
    return out


def save(path: str, images: Dict, anns: List[Dict], categories: Optional[List[str]] = None):
    payload = {
        "images": list(images.values()),
        "annotations": anns,
        "categories": categories or sorted({a["label"] for a in anns}),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def image_path(dataset_root: str, meta: Dict) -> str:
    return os.path.join(dataset_root, meta.get("file", meta["id"]))


def open_rgb(path: str):
    """Read RGB pixels, compositing transparent input onto a white background.

    Direct LA/RGBA -> RGB drops alpha and can turn an entire black-on-clear
    diagram into an all-black image. Geometry is unchanged by compositing.
    """
    from PIL import Image
    with Image.open(path) as image:
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(background, rgba).convert("RGB")
        return image.convert("RGB")
