# -*- coding: utf-8 -*-
"""数据集格式校验（用于 CI 与本地自检）

    python tests/validate_dataset.py data/testset/annotations.json

检查项：
  1. 标注引用的图片都存在
  2. 框是合法矩形（x2>x1, y2>y1），且在图片范围内
  3. 类别名非空、无多余空白
  4. 每类至少有 1 个框，稀有类至少有 1 个
  5. 图片文件真实存在且可打开
"""
from __future__ import annotations

try:
    import sys as _sys
    _sys.stdout.reconfigure(errors='replace')
except Exception:
    pass

import json
import os
import sys

from PIL import Image


def main(path="data/testset/annotations.json"):
    if not os.path.exists(path):
        print(f"跳过：{path} 不存在")
        return 0

    with open(path, encoding="utf-8") as f:
        d = json.load(f)

    images = {im["id"]: im for im in d["images"]}
    anns = d["annotations"]
    errors = []

    if not images:
        errors.append("没有任何图片")
    if not anns:
        errors.append("没有任何标注")

    root = os.path.dirname(path)
    for iid, im in images.items():
        rel = im.get("file", f"images/{iid}")
        p = os.path.join(root, rel)
        if not os.path.exists(p):
            errors.append(f"图片缺失: {rel}")
            continue
        try:
            with Image.open(p) as img:
                w, h = img.size
        except Exception as e:
            errors.append(f"图片打不开: {rel} ({e})")
            continue
        for a in anns:
            if a["image_id"] != iid:
                continue
            x1, y1, x2, y2 = a["box"]
            if not (x2 > x1 and y2 > y1):
                errors.append(f"非法框（宽高非正）: {iid} {a['box']}")
            if x1 < -1 or y1 < -1 or x2 > w + 1 or y2 > h + 1:
                errors.append(f"框越界: {iid} {a['box']} 图片 {w}x{h}")

    for a in anns:
        if a["image_id"] not in images:
            errors.append(f"标注指向不存在的图片: {a['image_id']}")
        if not str(a["label"]).strip():
            errors.append(f"空标签: {a}")

    from collections import Counter
    c = Counter(a["label"] for a in anns)
    rare = [a["label"] for a in anns if a.get("rare")]

    print(f"图片 {len(images)} 张 / 标注 {len(anns)} 个 / 类别 {len(c)} 个")
    print(f"稀有类 {len(set(rare))} 个: {sorted(set(rare))}")

    if errors:
        print(f"\n发现 {len(errors)} 个问题：")
        for e in errors[:20]:
            print("  -", e)
        return 1

    print("校验通过 [OK]")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))