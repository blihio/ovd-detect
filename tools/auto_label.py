# -*- coding: utf-8 -*-
"""半自动标注：用已有类别名驱动检测器预标，人工只需修正

    python tools/auto_label.py --images data/raw/images \
        --manifest data/raw/downloads/_manifest.csv \
        --out data/raw/labels_auto.json --box-thr 0.30

原理：从文件名 / manifest 里拿到每张图的类别（抓图时就已知），
用 Grounding DINO 以该类名为提示做检测，保留高分框作为**草稿**。

⚠ 重要：草稿标签必须人工校正后再当 GT 用。
   用同一类模型自动标注、又用同类模型评测，会形成循环论证，mAP 会虚高。
   报告里要写明「GT 由模型预标 + 人工校正」。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ovd.detectors import build_detector          # noqa: E402
from ovd.fusion import class_agnostic_nms         # noqa: E402
from ovd.prompt_parser import Query, Target       # noqa: E402


def load_manifest(path):
    """file -> category"""
    mapping = {}
    if not os.path.exists(path):
        return mapping
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            mapping[row["file"]] = row["category"]
    return mapping


def category_of(filename, manifest):
    if filename in manifest:
        return manifest[filename]
    m = re.match(r"^\d+_(.+)\.\w+$", filename)
    return m.group(1).replace("_", " ") if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--manifest", default="data/raw/downloads/_manifest.csv")
    ap.add_argument("--out", default="data/raw/labels_auto.json")
    ap.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--box-thr", type=float, default=0.30)
    ap.add_argument("--text-thr", type=float, default=0.25)
    ap.add_argument("--max-per-image", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=512,
                    help="输入短边分辨率；CPU 上 512 约 10s/张，640 约 15s/张")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    files = sorted(f for f in os.listdir(args.images)
                   if os.path.splitext(f)[1].lower() in
                   (".jpg", ".jpeg", ".png", ".webp"))

    det = build_detector("gdino", model_id=args.model, device=args.device,
                         box_threshold=args.box_thr,
                         text_threshold=args.text_thr,
                         max_side=args.imgsz)

    images, anns = [], []
    n_box = 0
    for i, fn in enumerate(files, 1):
        cat = category_of(fn, manifest)
        if not cat:
            print(f"  跳过（无法确定类别）: {fn}")
            continue
        path = os.path.join(args.images, fn)
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"  跳过（打不开）: {fn} {e}")
            continue

        q = Query(raw=cat, targets=[Target(noun_zh=cat, noun_en=cat)])
        try:
            dets = det.detect(img, q)
        except Exception as e:
            print(f"  推理失败 {fn}: {e}")
            continue
        dets = class_agnostic_nms(dets, 0.5)[: args.max_per_image]

        images.append({"id": fn, "file": f"images/{fn}",
                       "width": img.width, "height": img.height})
        for d in dets:
            anns.append({"image_id": fn, "label": cat,
                         "box": [round(float(v), 1) for v in d.box],
                         "rare": None, "score": round(float(d.score), 3)})
            n_box += 1
        print(f"  [{i}/{len(files)}] {fn:<40} {cat:<20} 预标 {len(dets)} 框")

    payload = {"images": images, "annotations": anns,
               "categories": sorted({a["label"] for a in anns})}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n完成：{len(images)} 张图，{n_box} 个草稿框 -> {args.out}")
    print("下一步：在 makesense.ai 里导入图片，按草稿修正框和标签，再导出 COCO。")


if __name__ == "__main__":
    main()