# -*- coding: utf-8 -*-
"""网络图片批量整理：修正方向 / 转 RGB JPEG / 缩放 / 去重 / 重命名

从网上收集的图片格式杂乱（webp、png、带 EXIF 旋转、尺寸不一、重复下载），
在标注之前统一处理一遍，能省掉后面大量莫名其妙的报错。

    python tools/prepare_images.py --src data/raw/downloads --dst data/raw/images

    --max-side  长边上限，默认 1280（CPU 推理更快）
    --min-side  短边下限，太小直接丢弃，默认 200
    --dry-run   只统计不写文件
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

from PIL import Image, ImageOps

VALID_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def average_hash(img: Image.Image, size: int = 8) -> int:
    """均值哈希：把图缩到 8x8 灰度，与均值比较得到 64 位指纹。"""
    g = img.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    pixels = list(g.getdata())
    avg = sum(pixels) / len(pixels)
    bits = 0
    for i, p in enumerate(pixels):
        if p >= avg:
            bits |= 1 << i
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--min-side", type=int, default=200)
    ap.add_argument("--dup-threshold", type=int, default=5,
                    help="汉明距离小于该值视为重复图")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        sys.exit(f"源目录不存在: {args.src}")
    os.makedirs(args.dst, exist_ok=True)

    files = sorted(f for f in os.listdir(args.src)
                   if os.path.splitext(f)[1].lower() in VALID_EXT)
    stats = Counter()
    hashes: list[int] = []
    idx = 0

    for name in files:
        path = os.path.join(args.src, name)
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im)     # 修正手机照片方向
                im = im.convert("RGB")
        except Exception as e:
            stats["损坏/无法读取"] += 1
            print(f"  跳过 {name}: {e}")
            continue

        w, h = im.size
        if min(w, h) < args.min_side:
            stats["尺寸过小"] += 1
            continue

        # 去重
        hsh = average_hash(im)
        if any(hamming(hsh, prev) <= args.dup_threshold for prev in hashes):
            stats["重复"] += 1
            print(f"  去重 {name}")
            continue
        hashes.append(hsh)

        # 缩放
        scale = args.max_side / max(w, h)
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                           Image.Resampling.LANCZOS)
            stats["已缩放"] += 1

        idx += 1
        out = os.path.join(args.dst, f"{idx:04d}.jpg")
        if not args.dry_run:
            im.save(out, "JPEG", quality=92, optimize=True)
        stats["已保存"] += 1

    print("\n" + "=" * 40)
    for k, v in stats.items():
        print(f"{k:<12}: {v}")
    print(f"共扫描 {len(files)} 个文件，输出 {idx} 张 -> {args.dst}")
    if args.dry_run:
        print("（dry-run，未写入文件）")


if __name__ == "__main__":
    main()