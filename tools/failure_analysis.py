# -*- coding: utf-8 -*-
"""失败案例分析（issue #11）

从一次评测的 result.json 出发，把错误分成五类，并给每类挑出最有代表性的
图片画成「GT（绿） vs 预测（红）」对比图，直接写进 docs/FAILURE_ANALYSIS.md。

    python tools/failure_analysis.py \
        --result results/full/result.json \
        --data data/testset/annotations.json \
        --out results/failure --top 10

错误分类
--------
小目标漏检   GT 面积 < 图像面积的 1%，且没有任何同类别预测框命中
漏检         其余没有预测命中的 GT
类别混淆     预测框和某个 GT 框 IoU>=0.5，但标签不同
重复框       同一 GT 被同类别预测多次命中
背景误检     预测框没有匹配任何 GT（且不属于上面的类别混淆）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ovd import dataset


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) +
          max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter)
    return inter / ua if ua > 0 else 0.0


def _font(size=16):
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def analyse_image(gts, preds, width, height, iou_thr=0.5):
    """返回 (错误列表, 命中数)。"""
    errors = []
    used_pred = set()
    matched_gt = set()
    # 先按分数从高到低做贪心匹配
    order = sorted(range(len(preds)), key=lambda i: -preds[i]["score"])
    for pi in order:
        p = preds[pi]
        best_j, best_iou = -1, 0.0
        for j, g in enumerate(gts):
            if g["label"] != p["label"]:
                continue
            v = iou(p["box"], g["box"])
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thr and best_j >= 0 and best_j not in matched_gt:
            matched_gt.add(best_j)
            used_pred.add(pi)
        else:
            # 判断是不是「框对了名字错了」或「重复框」
            hit_j, hit_iou = -1, 0.0
            for j, g in enumerate(gts):
                v = iou(p["box"], g["box"])
                if v > hit_iou:
                    hit_iou, hit_j = v, j
            if hit_iou >= iou_thr and hit_j >= 0:
                if gts[hit_j]["label"] == p["label"]:
                    kind = "重复框"
                else:
                    kind = "类别混淆"
            else:
                kind = "背景误检"
            errors.append({"type": kind, "pred": p,
                           "gt": gts[hit_j] if hit_j >= 0 else None,
                           "gt_index": hit_j, "iou": round(hit_iou, 3)})

    img_area = max(1, width * height)
    for j, g in enumerate(gts):
        if j in matched_gt:
            continue
        area = (g["box"][2] - g["box"][0]) * (g["box"][3] - g["box"][1])
        kind = "小目标漏检" if area / img_area < 0.01 else "漏检"
        errors.append({"type": kind, "gt": g, "gt_index": j, "pred": None,
                       "iou": 0.0})
    return errors, len(matched_gt)


def draw_case(image, gts, preds, errors, path, caption):
    """只画与错误相关的框，避免整图全是框、看不清重点。"""
    img = image.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    font = _font(18)
    small = _font(15)
    show_gt = sorted({e["gt_index"] for e in errors
                      if e.get("gt_index") is not None and e["gt_index"] >= 0})
    for j in show_gt:
        g = gts[j]
        x1, y1, x2, y2 = [int(v) for v in g["box"]]
        d.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=3)
        d.text((x1 + 3, max(0, y1 - 19)), f"GT:{g['label']}",
               fill=(0, 160, 0), font=small)
    for e in errors:
        if e["pred"] is None:
            continue
        p = e["pred"]
        x1, y1, x2, y2 = [int(v) for v in p["box"]]
        color = (220, 30, 30) if e["type"] != "重复框" else (255, 165, 0)
        d.rectangle([x1, y1, x2, y2], outline=color, width=3)
        d.text((x1 + 3, min(img.height - 20, y2 + 2)),
               f"{e['type']}:{p['label']} {p['score']:.2f}",
               fill=color, font=small)
    d.rectangle([0, 0, img.width, 30], fill=(0, 0, 0))
    d.text((8, 5), caption, fill=(255, 255, 255), font=font)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img.save(path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/failure")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    with open(args.result, encoding="utf-8") as f:
        run = json.load(f)
    images, anns, cats = dataset.load(args.data)
    root = os.path.dirname(os.path.abspath(args.data))

    gt_by_img = defaultdict(list)
    for a in anns:
        gt_by_img[a["image_id"]].append(
            {"label": a["label"].lower().strip(),
             "box": [float(v) for v in a["box"]]})
    pred_by_img = defaultdict(list)
    for p in run.get("predictions", []):
        p = dict(p)
        p["label"] = p["label"].lower().strip()
        pred_by_img[p["image_id"]].append(p)

    counts = Counter()
    errors_by_img = {}
    for iid, gts in gt_by_img.items():
        preds = pred_by_img.get(iid, [])
        w = images[iid].get("width") or 1
        h = images[iid].get("height") or 1
        errs, tp = analyse_image(gts, preds, w, h, args.iou)
        counts["TP"] += tp
        for e in errs:
            counts[e["type"]] += 1
        if errs:
            errors_by_img[iid] = errs

    total_gt = sum(len(v) for v in gt_by_img.values())
    total_pred = sum(len(v) for v in pred_by_img.values())
    os.makedirs(args.out, exist_ok=True)

    # 挑选错误最多的图做案例
    ranked = sorted(errors_by_img.items(),
                    key=lambda kv: -len(kv[1]))[: args.top]
    cases = []
    for n, (iid, errs) in enumerate(ranked, 1):
        img = Image.open(dataset.image_path(root, images[iid])).convert("RGB")
        main_kind = Counter(e["type"] for e in errs).most_common(1)[0][0]
        cap = f"#{n} {iid}  GT={len(gt_by_img[iid])} err={len(errs)} 主要问题：{main_kind}"
        stem = os.path.splitext(os.path.basename(iid))[0]
        path = os.path.join(args.out, f"case{n:02d}_{stem}.jpg")
        draw_case(img, gt_by_img[iid], pred_by_img.get(iid, []), errs, path, cap)
        cases.append({"rank": n, "image_id": iid, "file": path,
                      "errors": [{"type": e["type"], "iou": e["iou"],
                                  "gt": e.get("gt"), "pred": e.get("pred")}
                                 for e in errs]})

    summary = {
        "num_images": len(gt_by_img),
        "gt_total": total_gt,
        "pred_total": total_pred,
        "counts": dict(counts),
        "recall": counts["TP"] / max(1, total_gt),
        "precision_like": counts["TP"] / max(1, total_pred),
        "cases": cases,
    }
    with open(os.path.join(args.out, "failure_cases.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = ["## 失败案例统计", "",
             f"- 图片 {summary['num_images']} 张，GT {total_gt} 个，预测 {total_pred} 个",
             f"- 命中 {counts['TP']} 个（召回 {summary['recall']:.3f}）", "",
             "| 错误类型 | 数量 | 占错误比例 |",
             "|---|---|---|"]
    err_total = sum(v for k, v in counts.items() if k != "TP")
    for k, v in counts.most_common():
        if k == "TP":
            continue
        lines.append(f"| {k} | {v} | {v / max(1, err_total):.1%} |")
    lines += ["", "### 代表案例", ""]
    for c in cases:
        kinds = Counter(e["type"] for e in c["errors"])
        lines.append(f"- `{c['file']}` — {dict(kinds)}")
    with open(os.path.join(args.out, "failure_summary.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n案例图写入 {args.out}")


if __name__ == "__main__":
    main()