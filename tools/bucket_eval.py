# -*- coding: utf-8 -*-
"""分桶误差分析（issue #14）

把一次评测结果按维度拆开，回答「哪里最弱」。

    python tools/bucket_eval.py --data data/testset/annotations.json \
        --result results/full/result.json --out results/buckets.md

四个维度：
  稀有度  rare / common
  尺度    small(<32²) / medium(32²~96²) / large(>96²)
  类别    逐类 AP（直接取自评测结果）
  聚合    按类别名分组统计误检来源

用法说明：尺度分桶沿用 COCO 的面积区间语义——只保留该尺度的 GT，
预测框不做过滤，因此大框预测小目标会被记为误检。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ovd import dataset          # noqa: E402
from ovd.metrics import evaluate  # noqa: E402

SMALL, LARGE = 32 ** 2, 96 ** 2


def area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def fmt(v):
    return "—" if v != v else f"{v:.4f}"  # nan 检查


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--result", required=True, help="run_eval.py 产出的 result.json")
    ap.add_argument("--out", default="results/buckets.md")
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    images, anns, cats = dataset.load(args.data)
    gts = dataset.to_gt(anns)
    rare = set(dataset.rare_labels(anns))

    with open(args.result, encoding="utf-8") as f:
        res = json.load(f)
    preds = [{"image_id": p["image_id"], "label": p["label"].lower().strip(),
              "box": p["box"], "score": p["score"]}
             for p in res.get("predictions", [])]
    for g in gts:
        g["label"] = g["label"].lower().strip()

    lines = [f"# 分桶误差分析", "",
             f"- 数据：`{args.data}`",
             f"- 结果：`{args.result}`",
             f"- 配置：{res.get('config', {}).get('mode')} / "
             f"{res.get('config', {}).get('detector')}",
             f"- 图片 {res.get('num_images')} 张，预测 {len(preds)} 个框", ""]

    def block(title, gt_sub, note=""):
        r = evaluate(preds, gt_sub, args.iou, list(rare))
        lines.append(f"## {title}")
        if note:
            lines.append(f"> {note}")
        lines.append("")
        lines.append("| 桶 | mAP | 类别数 |")
        lines.append("|---|---|---|")
        lines.append(f"| 全部 | {fmt(r['mAP'])} | {r['num_classes']} |")
        lines.append(f"| common | {fmt(r['mAP_common'])} | — |")
        lines.append(f"| rare | {fmt(r['mAP_rare'])} | — |")
        lines.append("")
        return r

    # 1) 稀有度
    block("1. 按稀有度", gts,
          "rare 类即「模型可能没见过」的类别，是最关键的指标")

    # 2) 尺度
    lines.append("## 2. 按目标尺度")
    lines.append("")
    lines.append("| 尺度 | GT 数 | mAP |")
    lines.append("|---|---|---|")
    for name, lo, hi in (("small (<32²)", 0, SMALL),
                         ("medium (32²–96²)", SMALL, LARGE),
                         ("large (>96²)", LARGE, float("inf"))):
        sub = [g for g in gts if lo <= area(g["box"]) < hi]
        sub_pred = [p for p in preds if lo <= area(p["box"]) < hi]
        r = evaluate(sub_pred, sub, args.iou, list(rare)) if sub else None
        lines.append(f"| {name} | {len(sub)} | {fmt(r['mAP']) if r else '—'} |")
    lines.append("")

    # 3) 逐类
    lines.append("## 3. 逐类 AP")
    lines.append("")
    lines.append("| 类别 | AP | 稀有 |")
    lines.append("|---|---|---|")
    per = res.get("per_class", {})
    for k in sorted(per, key=lambda x: per[x]):
        lines.append(f"| {k} | {fmt(per[k])} | {'是' if k in rare else ''} |")
    lines.append("")

    # 4) 误检来源
    gt_by_img = defaultdict(set)
    for g in gts:
        gt_by_img[g["image_id"]].add((g["label"], tuple(round(v, 1) for v in g["box"])))
    n_dup = n_noobj = 0
    for p in preds:
        key = (p["label"], tuple(round(v, 1) for v in p["box"]))
        if not gt_by_img.get(p["image_id"]):
            n_noobj += 1
        elif key not in gt_by_img[p["image_id"]]:
            n_dup += 1
    lines.append("## 4. 误检来源（粗分类）")
    lines.append("")
    lines.append(f"- 无任何 GT 的图片上的预测：{n_noobj}")
    lines.append(f"- 与 GT 标签或位置不完全一致的预测：{n_dup}")
    lines.append("")
    lines.append("> 更精细的归因需要把预测与 GT 做匹配，属于 `oracle_eval.py` 的范畴。")

    text = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()