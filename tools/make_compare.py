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
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--data", default=None,
                    help="提供 annotations.json 时，用其类别列表拼提示词（与基线一致）")
    ap.add_argument("--out", default="results/vis/compare.jpg")
    ap.add_argument("--two", action="store_true")
    ap.add_argument("--detector", default="gdino")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--max-side", type=int, default=0,
                    help="图像长边上限（>0 时先缩放再推理）")
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    if args.max_side and max(img.size) > args.max_side:
        s = args.max_side / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)))

    prompt = args.prompt
    if prompt is None:
        if args.data:
            from ovd import dataset
            _, _, cats = dataset.load(args.data)
            prompt = "检测图中的 " + "、".join(cats)
        else:
            prompt = "检测图中的所有目标"
    print(f"提示词：{prompt[:80]}...")
    modes = ["closed", "full"] if args.two else list(PANELS.keys())

    tmp_dir = os.path.join(os.path.dirname(args.out) or ".", "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    paths, labels = [], []
    for mode in modes:
        print(f"[{mode}] 推理中 ...")
        pipe = OVDPipeline(mode=mode, detector=args.detector,
                           device=args.device, half=args.half,
                           use_caption=False)
        dets, info = pipe.run(img, prompt)
        dets = [d for d in dets if d.score >= 0.15]
        tag = f"{PANELS[mode]}  ({len(dets)})"
        p = os.path.join(tmp_dir, f"{mode}.jpg")
        draw(img, dets, p, title=f"{tag}  {info.get('total', 0):.1f}s")
        paths.append(p)
        labels.append(tag)
        print(f"        检出 {len(dets)} 个目标，用时 {info.get('total', 0):.1f}s")

    out = side_by_side(paths, labels, args.out, columns=2) if len(paths) > 1 else paths[0]
    print(f"\n已生成 {out}")
    print("把它插进 PPT 第 12 页的灰色区域，铺满即可。")


if __name__ == "__main__":
    main()