# -*- coding: utf-8 -*-
"""图片素材校验与标注指引生成

    python tools/check_dataset.py --src data/raw/downloads

做三件事：
  1. 逐张 PIL 校验（能否打开、尺寸是否过小），列出损坏文件
  2. 按类别 / 许可统计，判断数据是否够用
  3. 生成 data/raw/annotation_guide.csv：文件名 -> 应标类别，标注时照着打
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict

from PIL import Image

EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def cat_from_name(fn: str) -> str:
    """文件名的约定：<序号>_<类别>.ext，类别内的空格用下划线。"""
    m = re.match(r"^\d+_(.+)\.\w+$", fn)
    return m.group(1).replace("_", " ") if m else "未登记"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/downloads")
    ap.add_argument("--min-side", type=int, default=300)
    ap.add_argument("--guide", default="data/raw/annotation_guide.csv")
    args = ap.parse_args()

    manifest_path = os.path.join(args.src, "_manifest.csv")
    rows = []
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    meta = {r["file"]: r for r in rows}

    files = sorted(f for f in os.listdir(args.src)
                   if os.path.splitext(f)[1].lower() in EXTS)
    ok, bad = [], []
    by_cat, by_lic = defaultdict(int), defaultdict(int)

    for fn in files:
        p = os.path.join(args.src, fn)
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im = im.convert("RGB")
                w, h = im.size
            if min(w, h) < args.min_side:
                bad.append((fn, f"尺寸过小 {w}x{h}"))
                continue
        except Exception as e:
            bad.append((fn, str(e)[:50]))
            continue
        ok.append(fn)
        m = meta.get(fn, {})
        by_cat[m.get("category") or cat_from_name(fn)] += 1
        by_lic[m.get("license", "未登记") or "未登记"] += 1

    print(f"有效图片 {len(ok)} 张，损坏/过小 {len(bad)} 张")
    for fn, why in bad[:10]:
        print(f"  丢弃 {fn}: {why}")

    print("\n类别分布：")
    for k, v in sorted(by_cat.items(), key=lambda x: -x[1]):
        flag = "" if v >= 5 else "  ← 偏少"
        print(f"  {k:<22} {v:>3}{flag}")

    print("\n许可分布：")
    for k, v in sorted(by_lic.items(), key=lambda x: -x[1]):
        print(f"  {k:<30} {v}")

    n_cat = len(by_cat)
    n_rare = sum(1 for v in by_cat.values() if v < 5)
    print(f"\n共 {n_cat} 个类别，其中 {n_rare} 个样本 < 5（会影响 mAP_rare 的可信度）")
    if n_rare:
        print("建议：对偏少类别补抓 ——")
        print("  python tools/fetch_images.py --per-cat 6 --delay 4 "
              f'--only "{",".join(k for k, v in by_cat.items() if v < 5)}"')

    os.makedirs(os.path.dirname(os.path.abspath(args.guide)) or ".", exist_ok=True)
    with open(args.guide, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "expected_label", "license", "source"])
        for fn in ok:
            m = meta.get(fn, {})
            w.writerow([fn, m.get("category") or cat_from_name(fn),
                        m.get("license", ""), m.get("source", "")])
    print(f"\n标注指引 -> {args.guide}")
    print("标注时照这一列打标签；图里没有该物体的，直接删掉这张图。")

    # 顺便补一份精简清单，供 auto_label / 复盘使用
    man_out = os.path.join(args.src, "_manifest_rebuilt.csv")
    with open(man_out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "category", "title", "license", "author", "source"])
        for fn in ok:
            m = meta.get(fn, {})
            w.writerow([fn, m.get("category") or cat_from_name(fn),
                        m.get("title", ""), m.get("license", ""),
                        m.get("author", ""), m.get("source", "")])
    print(f"清单重建 -> {man_out}")


if __name__ == "__main__":
    main()