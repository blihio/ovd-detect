# -*- coding: utf-8 -*-
"""把标注草稿整理成正式测试集

    # 1) 看预览图，把有问题的文件名记下来
    python tools/make_previews.py --data data/raw/labels_auto.json \
        --images data/raw/downloads --out data/raw/preview

    # 2) 剔除 + 标记稀有类 + 生成正式数据集
    python tools/finalize_dataset.py \
        --labels data/raw/labels_auto.json \
        --images data/raw/downloads \
        --out data/testset \
        --drop 0003_drone.jpg,0012_cup.jpg \
        --rare oscilloscope,"parcel locker",drone,"fire extinguisher"

产出 data/testset/annotations.json（images 里是相对路径 images/xxx.jpg）。

设计说明
--------
自动预标的框是**草稿**。剔除明显错误后仍建议抽检；
报告里要写明「GT 由模型预标 + 人工校正」，否则等于自证。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop", default="", help="逗号分隔的文件名")
    ap.add_argument("--keep", default="", help="只保留这些文件名（与 --drop 二选一）")
    ap.add_argument("--rare", default="", help="逗号分隔的稀有类别")
    ap.add_argument("--min-score", type=float, default=0.0,
                    help="草稿框最低分，低于此值丢弃")
    ap.add_argument("--max-per-image", type=int, default=0,
                    help="每张图最多保留几个框（0 表示不限，按分数取前 N）")
    ap.add_argument("--copy", action="store_true", default=True)
    ap.add_argument("--no-copy", dest="copy", action="store_false")
    args = ap.parse_args()

    drop = {x.strip() for x in args.drop.split(",") if x.strip()}
    keep = {x.strip() for x in args.keep.split(",") if x.strip()}
    rare = {x.strip().lower() for x in args.rare.split(",") if x.strip()}

    with open(args.labels, encoding="utf-8") as f:
        payload = json.load(f)

    img_dir = os.path.join(args.out, "images")
    if args.copy:
        os.makedirs(img_dir, exist_ok=True)

    images, anns = [], []
    dropped_files, dropped_empty = [], []
    for im in payload["images"]:
        iid = im["id"]
        if iid in drop or (keep and iid not in keep):
            dropped_files.append(iid)
            continue
        boxes = [a for a in payload["annotations"] if a["image_id"] == iid]
        if args.min_score > 0:
            boxes = [b for b in boxes if b.get("score", 1.0) >= args.min_score]
        if args.max_per_image:
            boxes = sorted(boxes, key=lambda b: -b.get("score", 1.0))[: args.max_per_image]
        if not boxes:
            dropped_empty.append(iid)
            continue
        src = os.path.join(args.images, iid)
        if not os.path.exists(src):
            dropped_files.append(iid)
            continue
        if args.copy:
            shutil.copy2(src, os.path.join(img_dir, iid))
        images.append({"id": iid, "file": f"images/{iid}",
                       "width": im.get("width"), "height": im.get("height")})
        for a in boxes:
            label = a["label"].lower().strip()
            anns.append({"image_id": iid, "label": label,
                         "box": [float(v) for v in a["box"]],
                         "rare": label in rare})

    payload_out = {
        "images": images,
        "annotations": anns,
        "categories": sorted({a["label"] for a in anns}),
    }
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "annotations.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload_out, f, ensure_ascii=False, indent=2)

    cats = payload_out["categories"]
    print(f"保留图片 {len(images)} 张，标注框 {len(anns)} 个，类别 {len(cats)} 个")
    if dropped_files:
        print(f"  手动剔除 {len(dropped_files)} 张")
    if dropped_empty:
        print(f"  无标注自动剔除 {len(dropped_empty)} 张")
    print(f"  稀有类：{sorted(rare) if rare else '未指定'}")

    from collections import Counter
    c = Counter(a["label"] for a in anns)
    print("\n类别分布：")
    for k, v in sorted(c.items(), key=lambda x: -x[1]):
        flag = "  ← 偏少" if v < 5 else ""
        print(f"  {k:<22} {v:>3}{flag}")

    print(f"\n-> {out_path}")
    if not args.copy:
        print("（未复制图片，需自行确保 images/ 下存在文件）")


if __name__ == "__main__":
    main()