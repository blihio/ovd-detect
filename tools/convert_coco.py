# -*- coding: utf-8 -*-
"""标准 COCO 标注 -> 本项目的字符串类别格式

用 makesense.ai / LabelImg / Label Studio 标注后，导出 COCO JSON，
再跑这个脚本转换即可：

    python tools/convert_coco.py \
        --coco data/raw/labels.json \
        --images data/raw/images \
        --out data/testset \
        --rare cup,oscilloscope

输出：
    data/testset/annotations.json
    data/testset/images/...（复制或软链）
"""
from __future__ import annotations

import argparse
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="COCO 格式标注 JSON")
    ap.add_argument("--images", required=True, help="图片目录")
    ap.add_argument("--out", required=True, help="输出数据集目录")
    ap.add_argument("--rare", default="", help="标记为稀有类别的名字，逗号分隔")
    ap.add_argument("--copy", action="store_true", help="复制图片（默认只写相对路径）")
    args = ap.parse_args()

    with open(args.coco, encoding="utf-8") as f:
        coco = json.load(f)

    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    rare = {r.strip().lower() for r in args.rare.split(",") if r.strip()}

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    images = {}
    for im in coco["images"]:
        fn = im["file_name"]
        src = os.path.join(args.images, fn)
        dst_name = os.path.basename(fn)
        dst = os.path.join(args.out, "images", dst_name)
        if args.copy and os.path.exists(src):
            shutil.copy2(src, dst)
        images[str(im["id"])] = {"id": dst_name, "file": f"images/{dst_name}",
                                 "width": im.get("width"), "height": im.get("height")}

    anns = []
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        label = cats[a["category_id"]].lower().strip()
        anns.append({
            "image_id": str(a["image_id"]),
            "label": label,
            "box": [x, y, x + w, y + h],       # 转成 xyxy
            "rare": label in rare,
        })

    payload = {
        "images": list(images.values()),
        "annotations": anns,
        "categories": sorted({a["label"] for a in anns}),
    }
    out_path = os.path.join(args.out, "annotations.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"图片 {len(images)} 张，标注 {len(anns)} 个，"
          f"类别 {len(payload['categories'])} 个 -> {out_path}")
    if rare:
        print(f"稀有类别标记：{sorted(rare)}")


if __name__ == "__main__":
    main()