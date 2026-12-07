# -*- coding: utf-8 -*-
"""结果可视化：把检测框画到图上，供报告插图与现场 demo 使用。"""
from __future__ import annotations

import os
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont

# 颜色循环（按类别名哈希，保证同类同色）
PALETTE = [
    (255, 59, 48), (0, 122, 255), (52, 199, 89), (255, 149, 0),
    (175, 82, 222), (90, 200, 250), (255, 45, 85), (255, 204, 0),
    (162, 132, 94), (48, 209, 88),
]


def _font(size: int = 16) -> ImageFont.ImageFont:
    for p in (r"C:\Windows\Fonts\msyh.ttc",
              r"C:\Windows\Fonts\msyhbd.ttc",
              r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw(image: Image.Image, dets: List, out_path: str,
         title: Optional[str] = None,
         label_fn=None) -> str:
    """dets: List[fusion.Detection]；label_fn 可自定义显示文本。"""
    img = image.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    font = _font(18)
    for det in dets:
        x1, y1, x2, y2 = [int(v) for v in det.box]
        color = PALETTE[hash(det.label) % len(PALETTE)]
        d.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = label_fn(det) if label_fn else f"{det.label} {det.score:.2f}"
        tw = d.textlength(text, font=font)
        ty = max(0, y1 - 22)
        d.rectangle([x1, ty, x1 + tw + 8, ty + 22], fill=color)
        d.text((x1 + 4, ty + 2), text, fill=(255, 255, 255), font=font)
    if title:
        d.rectangle([0, 0, img.width, 34], fill=(0, 0, 0))
        d.text((8, 6), title, fill=(255, 255, 255), font=font)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path, quality=92)
    return out_path


def side_by_side(paths: List[str], labels: List[str], out_path: str,
                 columns: int = 0) -> str:
    """把多张结果图拼接，用于汇报里做方法对比。

    columns=0 时横向一排（适合 2~3 张）；4 张建议 columns=2 做 2×2 网格，
    否则单张会被压得太小、文字看不清。
    """
    imgs = [Image.open(p).convert("RGB") for p in paths]
    font = _font(18)
    if not columns or columns >= len(imgs):
        h = max(i.height for i in imgs)
        imgs2 = [i.resize((int(i.width * h / i.height), h)) for i in imgs]
        W = sum(i.width for i in imgs2) + 12 * (len(imgs2) - 1)
        canvas = Image.new("RGB", (W, h + 40), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        x = 0
        for im, lab in zip(imgs2, labels):
            canvas.paste(im, (x, 40))
            d.text((x + 6, 10), lab, fill=(0, 0, 0), font=font)
            x += im.width + 12
        canvas.save(out_path, quality=92)
        return out_path

    rows = (len(imgs) + columns - 1) // columns
    cell_w = max(i.width for i in imgs)
    cell_h = max(i.height for i in imgs)
    canvas = Image.new("RGB", (cell_w * columns + 12 * (columns - 1),
                               (cell_h + 40) * rows + 12 * (rows - 1)),
                       (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for k, (im, lab) in enumerate(zip(imgs, labels)):
        r, c = divmod(k, columns)
        x, y = c * (cell_w + 12), r * (cell_h + 40 + 12)
        d.text((x + 6, y + 8), lab, fill=(0, 0, 0), font=font)
        canvas.paste(im, (x, y + 40))
    canvas.save(out_path, quality=92)
    return out_path