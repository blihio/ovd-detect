# -*- coding: utf-8 -*-
"""模块上限实验（Oracle 实验）：隔离「定位」与「命名」的误差来源

思路
----
把 **GT 真值框** 直接喂给命名模块，绕开候选生成阶段，得到命名模块的性能上限：

  - 上限高  → 瓶颈在定位（提议漏框/框不准），继续投入应放在提议模块
  - 上限低  → 瓶颈在命名（词表覆盖/校准），继续投入应放在命名模块

这是「定位-识别解耦」框架下最有说服力的归因实验，也是报告里能独立成节的内容。

    python tools/oracle_eval.py --data data/testset/annotations.json --out results/oracle

可加 `--no-prior` 观察场景先验对上限的影响。
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

from PIL import Image

from ovd import dataset, lexicon
from ovd.naming import CaptionNamer, ContextPrior, LexiconNamer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/oracle")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--no-caption", action="store_true",
                    help="不加载 BLIP（上下文先验会退化为原词表）")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(args.data))
    images, anns, cats = dataset.load(args.data)

    # 按图聚合 GT
    gt_by_img = defaultdict(list)
    for a in anns:
        gt_by_img[a["image_id"]].append(a)

    img_ids = sorted(gt_by_img.keys())
    if args.limit:
        img_ids = img_ids[: args.limit]

    base_names = lexicon.full_lexicon()
    name_set = {n.lower() for n in base_names}

    captioner = None if (args.no_caption or args.no_prior) else CaptionNamer(device=args.device)

    total = 0
    covered = 0
    top1 = 0
    top5 = 0
    oov_labels = set()
    per_label = defaultdict(lambda: {"n": 0, "top1": 0, "top5": 0})

    for i, iid in enumerate(img_ids, 1):
        path = dataset.image_path(root, images[iid])
        image = Image.open(path).convert("RGB")
        gts = gt_by_img[iid]
        boxes = [[*map(float, g["box"])] for g in gts]
        labels = [g["label"].lower().strip() for g in gts]

        # 可选：用场景先验缩小词表
        names = base_names
        if not args.no_prior and captioner is not None:
            prior = ContextPrior(base_names, captioner)
            names, reason = prior.narrow(image)
        elif args.no_prior:
            names = base_names

        namer = LexiconNamer(names, device=args.device)
        preds = namer.name_boxes(image, boxes, topk=args.topk)

        for lab, cands in zip(labels, preds):
            total += 1
            per_label[lab]["n"] += 1
            if lab not in name_set:
                oov_labels.add(lab)
                continue          # 词表里没有，命名不可能对，单独统计
            covered += 1
            names_top = [c[0].lower() for c in cands]
            if names_top and names_top[0] == lab:
                top1 += 1
                per_label[lab]["top1"] += 1
            if lab in names_top:
                top5 += 1
                per_label[lab]["top5"] += 1

        if i % 20 == 0:
            print(f"  [{i}/{len(img_ids)}] ...")

    coverage = covered / total if total else 0
    acc1 = top1 / covered if covered else 0
    acc5 = top5 / covered if covered else 0

    os.makedirs(args.out, exist_ok=True)
    lines = [
        "# 命名模块上限实验（Oracle 提议）",
        "",
        f"- 评测样本数：{total}（GT 框总数）",
        f"- 词表覆盖：{coverage:.1%}（{covered}/{total}）",
        f"- Top-1 准确率（覆盖内）：{acc1:.1%}",
        f"- Top-5 准确率（覆盖内）：{acc5:.1%}",
        f"- 词表外类别：{sorted(oov_labels) if oov_labels else '无'}",
        "",
        "## 各类别明细",
        "",
        "| 类别 | 样本数 | Top-1 | Top-5 |",
        "|---|---|---|---|",
    ]
    for lab in sorted(per_label):
        s = per_label[lab]
        if not s["n"]:
            continue
        lines.append(f"| {lab} | {s['n']} | "
                     f"{s['top1']/s['n']:.0%} | {s['top5']/s['n']:.0%} |")

    report = "\n".join(lines)
    with open(os.path.join(args.out, "oracle.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(os.path.join(args.out, "oracle.json"), "w", encoding="utf-8") as f:
        json.dump({"total": total, "coverage": coverage, "top1": acc1,
                   "top5": acc5, "oov": sorted(oov_labels),
                   "per_label": {k: dict(v) for k, v in per_label.items()}},
                  f, ensure_ascii=False, indent=2)

    print("\n" + report)
    print("\n结论怎么写：")
    if acc1 >= 0.6:
        print("  命名上限较高 → 瓶颈在【定位】：应把精力放在提议召回上，")
        print("  并在报告里用这个数字说明「不是名字认不出，是框没框到」。")
    else:
        print("  命名上限偏低 → 瓶颈在【命名】：词表覆盖或校准有问题，")
        print("  应扩充词表 / 改进校准，并在报告里量化词表外类别的比例。")


if __name__ == "__main__":
    main()