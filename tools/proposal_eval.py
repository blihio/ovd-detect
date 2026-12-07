# -*- coding: utf-8 -*-
"""提议召回率评测（issue #5）

回答两个问题：
  1. 提议阶段漏掉了多少目标？—— 用 IoU=0.5 下的「GT 被任意提议框覆盖的比例」
     衡量，这就是整套开放词表检测的**召回上限**。
  2. 瓶颈在哪？—— 对比经典提议（选择性搜索）、深度提议（SAM）、
     检测器框（类别提示词 / 通用提示词）以及三者的混合。

用法
----
    python tools/proposal_eval.py --data data/testset/annotations.json \
        --out results/proposal --limit 40 --methods detector_prompt,gdino,selective_search,sam,hybrid

输出
----
    results/proposal/proposal_metrics.json   逐图/逐类明细
    results/proposal/proposal_table.md       可直接贴进报告/issue 的表格

约定
----
* R@N 用的是「生成器原生顺序的前 N 个框」；SS/SAM 已经按面积从大到小做过
  类无关 NMS，因此 R@N 可以近似理解为「预算为 N 个框时的召回」。
* 混合（hybrid）不重新推理，直接把四个源的框求并集再做 NMS —— 这样各方法
  的耗时互不重叠，对比更公平。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ovd import dataset
from ovd.detectors import build_detector
from ovd.proposals import (CategoryPromptProposals, GdinoGenericProposals,
                           SamProposals, SelectiveSearchProposals, nms_boxes)

try:
    from tqdm import tqdm
except Exception:                                    # pragma: no cover
    tqdm = lambda x, **k: x                          # noqa: E731


def recall_of(boxes, gts, iou_thr=0.5, topn=None):
    """GT 被任意提议框覆盖（IoU>=thr）的比例。"""
    if not gts:
        return float("nan")
    b = boxes[:topn] if topn else boxes
    if not b:
        return 0.0
    hit = 0
    for g in gts:
        if any(_iou(bb, g) >= iou_thr for bb in b):
            hit += 1
    return hit / len(gts)


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) +
          max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter)
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/proposal")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--max-boxes", type=int, default=300,
                    help="每个提议源保留的最大框数（NMS 后）")
    ap.add_argument("--methods", default="detector_prompt,gdino,selective_search,sam,hybrid")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sam-ckpt", default="data/raw/weights/sam_vit_b_01ec64.pth")
    ap.add_argument("--points-per-side", default=16, type=int)
    ap.add_argument("--min-gt-area", type=float, default=0.0,
                    help="忽略小于该面积（像素²）的 GT，用于过滤标注噪声")
    args = ap.parse_args()

    images, anns, cats = dataset.load(args.data)
    root = os.path.dirname(os.path.abspath(args.data))
    gt_by_img = defaultdict(list)
    cls_of_gt = defaultdict(list)
    for a in anns:
        box = [float(v) for v in a["box"]]
        if (box[2] - box[0]) * (box[3] - box[1]) < args.min_gt_area:
            continue
        gt_by_img[a["image_id"]].append(box)
        cls_of_gt[a["image_id"]].append(a["label"].lower())

    img_ids = sorted(images)
    if args.limit:
        img_ids = img_ids[: args.limit]
    print(f"评测 {len(img_ids)} 张图 / {sum(len(gt_by_img[i]) for i in img_ids)} 个 GT")

    wanted = [m.strip() for m in args.methods.split(",") if m.strip()]
    # 两个检测器实例：类别提示词按基线阈值（0.30），通用提示词按更低的提议阈值（0.15）
    gdino_prompt = build_detector("gdino", device=args.device,
                                  box_threshold=0.30, text_threshold=0.25)
    gdino_generic = build_detector("gdino", device=args.device,
                                   box_threshold=0.15, text_threshold=0.15)
    gens = {}
    if "detector_prompt" in wanted:
        gens["detector_prompt"] = CategoryPromptProposals(
            cats, device=args.device, shared_detector=gdino_prompt)
    if "gdino" in wanted:
        gens["gdino"] = GdinoGenericProposals(device=args.device,
                                              shared_detector=gdino_generic,
                                              max_boxes=args.max_boxes)
    if "selective_search" in wanted:
        gens["selective_search"] = SelectiveSearchProposals(max_boxes=args.max_boxes)
    if "sam" in wanted or "hybrid" in wanted:
        gens["sam"] = SamProposals(checkpoint=args.sam_ckpt, device=args.device,
                                   points_per_side=args.points_per_side,
                                   max_boxes=args.max_boxes)

    # 预热：把模型加载时间与推理时间分开统计
    warm = Image.new("RGB", (640, 480), (128, 128, 128))
    for name, g in gens.items():
        t = time.time()
        g.generate(warm)
        print(f"  预热 {name}: {time.time() - t:.1f}s")

    rows = []
    for iid in tqdm(img_ids, desc="proposals"):
        img = Image.open(dataset.image_path(root, images[iid])).convert("RGB")
        gts = gt_by_img.get(iid, [])
        if not gts:
            continue
        per_method = {}
        for name, g in gens.items():
            t = time.time()
            boxes = g.generate(img)
            dt = time.time() - t
            per_method[name] = {"boxes": boxes, "time": dt}
        if "hybrid" in wanted:
            # 顺序即优先级：检测器框（有分数）→ 通用检测器 → SAM → 选择性搜索
            allb = []
            for name in ("detector_prompt", "gdino", "sam", "selective_search"):
                if name in per_method:
                    allb.extend(per_method[name]["boxes"])
            t = time.time()
            hb = nms_boxes(allb, iou_thr=0.7, max_boxes=args.max_boxes,
                           order="input")
            per_method["hybrid"] = {
                "boxes": hb,
                "time": sum(v["time"] for k, v in per_method.items() if k != "hybrid")
                        + (time.time() - t),
            }
        else:
            allb = [b for v in per_method.values() for b in v["boxes"]]
            per_method["union"] = {"boxes": nms_boxes(allb, 0.7, args.max_boxes),
                                   "time": sum(v["time"] for v in per_method.values())}

        for name, rec in per_method.items():
            boxes = rec["boxes"]
            row = {
                "image_id": iid, "method": name,
                "num_boxes": len(boxes),
                "time_s": rec["time"],
                "recall": recall_of(boxes, gts, args.iou),
                "recall50": recall_of(boxes, gts, args.iou, 50),
                "recall100": recall_of(boxes, gts, args.iou, 100),
                "recall300": recall_of(boxes, gts, args.iou, 300),
                "per_class": {},
            }
            # 逐类召回：同一张图里按类别分组
            by_cls = defaultdict(list)
            for box, lab in zip(gts, cls_of_gt[iid]):
                by_cls[lab].append(box)
            for lab, gb in by_cls.items():
                row["per_class"][lab] = recall_of(boxes, gb, args.iou)
            rows.append(row)

    methods = sorted({r["method"] for r in rows})
    summary = {}
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        summary[m] = {
            "avg_boxes": float(np.mean([r["num_boxes"] for r in rs])),
            "avg_time_s": float(np.mean([r["time_s"] for r in rs])),
            "recall": float(np.mean([r["recall"] for r in rs])),
            "recall50": float(np.mean([r["recall50"] for r in rs])),
            "recall100": float(np.mean([r["recall100"] for r in rs])),
            "recall300": float(np.mean([r["recall300"] for r in rs])),
            "miss_rate": 1.0 - float(np.mean([r["recall"] for r in rs])),
        }
        per_cls = defaultdict(list)
        for r in rs:
            for lab, v in r["per_class"].items():
                per_cls[lab].append(v)
        summary[m]["per_class_recall"] = {
            k: float(np.mean(v)) for k, v in sorted(per_cls.items())}

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "proposal_metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump({"config": vars(args), "summary": summary, "rows": rows},
                  f, ensure_ascii=False, indent=2)

    order = ["detector_prompt", "gdino", "selective_search", "sam", "hybrid", "union"]
    order = [m for m in order if m in summary] + \
            [m for m in methods if m not in order]
    lines = ["# 提议召回率对比（IoU=0.5）", "",
             f"数据集：`{args.data}`，图片 {len(img_ids)} 张，"
             f"GT 框 {sum(len(gt_by_img[i]) for i in img_ids)} 个，"
             f"每源上限 {args.max_boxes} 框。", "",
             "| 提议方法 | 召回率 | 漏检率 | R@50 | R@100 | R@300 | 平均框数 | 单图耗时(s) |",
             "|---|---|---|---|---|---|---|---|"]
    for m in order:
        s = summary[m]
        lines.append(
            f"| {m} | {s['recall']:.3f} | {s['miss_rate']:.3f} | "
            f"{s['recall50']:.3f} | {s['recall100']:.3f} | {s['recall300']:.3f} | "
            f"{s['avg_boxes']:.1f} | {s['avg_time_s']:.3f} |")

    rare = set(dataset.rare_labels(anns))
    if rare:
        lines += ["", "## 稀有类召回率", "",
                  "| 方法 | " + " | ".join(sorted(rare)) + " |",
                  "|---" * (len(rare) + 1) + "|"]
        for m in order:
            pc = summary[m]["per_class_recall"]
            vals = " | ".join(f"{pc.get(c, float('nan')):.2f}" for c in sorted(rare))
            lines.append(f"| {m} | {vals} |")

    with open(os.path.join(args.out, "proposal_table.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n结果已写入 {args.out}")


if __name__ == "__main__":
    main()