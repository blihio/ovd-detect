# -*- coding: utf-8 -*-
"""生成标注预览图与拼版图，便于快速人工核对

    python tools/make_previews.py --data data/raw/labels_auto.json \
        --images data/raw/downloads --out data/raw/preview --grid 4

产出：
  preview/<文件名>.jpg   单张带框图（框上写着类别与置信度）
  preview/sheet_1.jpg    4xN 拼版，一张图能扫十几张，翻几页就看完了

核对方式：打开 sheet_*.jpg，把**框错位置 / 框错物体 / 该删的图**的文件名记下来，
然后用 tools/correct_labels.py 一次性处理。
"""
from __future__ import annotations

import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]
COLORS = [(230, 60, 50), (30, 120, 220), (40, 160, 90), (220, 140, 20)]


def get_font(size=16):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="data/raw/preview")
    ap.add_argument("--grid", type=int, default=4, help="拼版每行几张")
    ap.add_argument("--thumb", type=int, default=420)
    ap.add_argument("--max-sheets", type=int, default=0)
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as f:
        payload = json.load(f)
    by_img = {}
    for a in payload["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    image_ids = [im["id"] for im in payload["images"]]

    os.makedirs(args.out, exist_ok=True)
    font = get_font(15)
    thumbs = []

    for iid in image_ids:
        path = os.path.join(args.images, iid)
        if not os.path.exists(path):
            continue
        img = Image.open(path).convert("RGB")
        W, H = img.size
        d = ImageDraw.Draw(img)
        for k, a in enumerate(by_img.get(iid, [])):
            x1, y1, x2, y2 = a["box"]
            c = COLORS[k % len(COLORS)]
            d.rectangle([x1, y1, x2, y2], outline=c, width=max(2, W // 300))
            tag = f'{a["label"]} {a.get("score", 0):.2f}'
            tw = d.textlength(tag, font=font)
            d.rectangle([x1, max(0, y1 - 20), x1 + tw + 6, max(0, y1 - 20) + 20], fill=c)
            d.text((x1 + 3, max(0, y1 - 19)), tag, fill=(255, 255, 255), font=font)

        single = os.path.join(args.out, iid)
        img.save(single, quality=85)
        thumb = img.copy()
        thumb.thumbnail((args.thumb, args.thumb))
        thumbs.append((iid, thumb))

    # 拼版
    per_sheet = args.grid * args.grid
    n_sheet = 0
    for start in range(0, len(thumbs), per_sheet):
        if args.max_sheets and n_sheet >= args.max_sheets:
            break
        chunk = thumbs[start:start + per_sheet]
        cell = args.thumb
        cols = args.grid
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows * (cell + 22)), (250, 250, 250))
        d = ImageDraw.Draw(sheet)
        for idx, (iid, th) in enumerate(chunk):
            cx = (idx % cols) * cell
            cy = (idx // cols) * (cell + 22)
            sheet.paste(th, (cx, cy + 20))
            d.text((cx + 4, cy + 2), iid[:34], fill=(0, 0, 0), font=font)
        n_sheet += 1
        out = os.path.join(args.out, f"sheet_{n_sheet}.jpg")
        sheet.save(out, quality=88)
        print(f"  拼版 {n_sheet}: {len(chunk)} 张 -> {out}")

    print(f"\n单张预览 {len(thumbs)} 张，拼版 {n_sheet} 页 -> {args.out}")
    print("核对方法：打开 sheet_*.jpg，把有问题的文件名记下来，")
    print("然后运行：python tools/correct_labels.py --drop 0003_cup.jpg,0012_drone.jpg")


if __name__ == "__main__":
    main()