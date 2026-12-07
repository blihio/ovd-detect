# -*- coding: utf-8 -*-
"""生成「同一张图 × 四种模式」的四联对比图（汇报里最有用的一页）

    python tools/make_compare.py --image demo.jpg --out results/vis/compare.jpg

    --image     输入图片
    --prompt    提示词，默认「检测图中的所有目标」
    --out       输出路径
    --two       只对比 closed 与 full（模型加载少一半，赶时间用）

输出图的四个面板依次为：
    闭集 YOLOv8 / G-DINO 基线 / 提议+词表命名 / 本方案（四源融合）
"""
from __future__ import annotations

import argparse
import os

from PIL import Image

from ovd import OVDPipeline
from ovd.visualize import draw, side_by_side

PANELS = {
    "closed": "闭集 YOLOv8",
    "baseline": "G-DINO 基线",
    "proposal": "提议 + 词表命名",
    "full": "本方案（四源融合）",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", default="检测图中的所有目标")
    ap.add_argument("--out", default="results/vis/compare.jpg")
    ap.add_argument("--two", action="store_true")
    ap.add_argument("--detector", default="gdino")
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    modes = ["closed", "full"] if args.two else list(PANELS.keys())

    tmp_dir = os.path.join(os.path.dirname(args.out) or ".", "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    paths, labels = [], []
    for mode in modes:
        print(f"[{mode}] 推理中 ...")
        pipe = OVDPipeline(mode=mode, detector=args.detector)
        dets, info = pipe.run(img, args.prompt)
        dets = [d for d in dets if d.score >= 0.15]
        tag = f"{PANELS[mode]}  ({len(dets)})"
        p = os.path.join(tmp_dir, f"{mode}.jpg")
        draw(img, dets, p, title=f"{tag}  {info.get('total', 0):.1f}s")
        paths.append(p)
        labels.append(tag)
        print(f"        检出 {len(dets)} 个目标，用时 {info.get('total', 0):.1f}s")

    out = side_by_side(paths, labels, args.out) if len(paths) > 1 else paths[0]
    print(f"\n已生成 {out}")
    print("把它插进 PPT 第 12 页的灰色区域，铺满即可。")


if __name__ == "__main__":
    main()