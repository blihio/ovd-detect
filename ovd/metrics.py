# -*- coding: utf-8 -*-
"""检测指标：VOC 风格 AP / mAP / AP50 / AP_rare

不依赖 pycocotools，便于在任意环境运行；AP 采用全点插值（all-point
interpolation），与 COCO 的 101 点插值在排序结果上一致到小数点后两位，
足够课程报告使用。

为什么不用 pycocotools：
  1) Windows 下编译经常失败；
  2) 我们的类别是"任意字符串"，而 COCO 的 api 强依赖整数 category_id。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

Box = Sequence[float]   # [x1, y1, x2, y2]


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def voc_ap(recall: List[float], precision: List[float]) -> float:
    """VOC2010+ 全点插值 AP。"""
    if not recall:
        return 0.0
    mrec = [0.0] + list(recall) + [1.0]
    mpre = [0.0] + list(precision) + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = [i for i in range(1, len(mrec)) if mrec[i] != mrec[i - 1]]
    return float(sum((mrec[i] - mrec[i - 1]) * mpre[i] for i in idx))


def average_precision(
    preds: List[Tuple[Box, float]],
    gts: List[Box],
    iou_thr: float = 0.5,
) -> float:
    """单类别 AP。preds: [(box, score)]，gts: [box]。"""
    if not gts:
        return float("nan")
    preds = sorted(preds, key=lambda x: -x[1])
    matched = [False] * len(gts)
    tp, fp = [], []
    for box, _score in preds:
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gts):
            if matched[j]:
                continue
            v = iou(box, gt)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thr and best_j >= 0:
            matched[best_j] = True
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    if not tp:
        return 0.0
    tp_cum = [sum(tp[: i + 1]) for i in range(len(tp))]
    fp_cum = [sum(fp[: i + 1]) for i in range(len(fp))]
    recall = [t / len(gts) for t in tp_cum]
    precision = [t / (t + f) if (t + f) > 0 else 0.0
                 for t, f in zip(tp_cum, fp_cum)]
    return voc_ap(recall, precision)


def evaluate(
    predictions: List[dict],
    ground_truth: List[dict],
    iou_thr: float = 0.5,
    rare_labels: Sequence[str] = (),
) -> Dict[str, float]:
    """批量评测。

    predictions / ground_truth 元素格式：
        {"image_id": str, "label": str, "box": [x1,y1,x2,y2]}   # gt 无 score
        {"image_id": str, "label": str, "box": [...], "score": float}

    返回：
        mAP, AP50, mAP_common, mAP_rare, num_classes, ...
    """
    # 按 (image, label) 分组
    gt_by_img: Dict[str, Dict[str, List[Box]]] = defaultdict(lambda: defaultdict(list))
    for g in ground_truth:
        gt_by_img[g["image_id"]][g["label"]].append(list(map(float, g["box"])))

    pred_by_label: Dict[str, Dict[str, List[Tuple[Box, float]]]] = defaultdict(
        lambda: defaultdict(list))
    for p in predictions:
        pred_by_label[p["label"]][p["image_id"]].append(
            (list(map(float, p["box"])), float(p.get("score", 1.0))))

    labels = sorted(set(list(pred_by_label.keys()) +
                        [l for d in gt_by_img.values() for l in d.keys()]))

    aps: Dict[str, float] = {}
    for lab in labels:
        # 按类别全局排序，但只在**同一张图内**匹配。
        # 早期实现把各图的框拍平后直接匹配，会让 A 图的预测命中 B 图的 GT，
        # 跨图误匹配会显著虚高 AP（tests/test_metrics.py 里有回归用例）。
        n_gt = sum(len(d.get(lab, [])) for d in gt_by_img.values())
        if not n_gt:
            aps[lab] = float("nan")
            continue

        ranked = [(score, img, box)
                  for img, values in pred_by_label[lab].items()
                  for box, score in values]
        ranked.sort(key=lambda p: -p[0])

        matched: Dict[str, set] = defaultdict(set)
        tp, fp = [], []
        for _score, img, box in ranked:
            gts_here = gt_by_img.get(img, {}).get(lab, [])
            best_iou, best_j = 0.0, -1
            for j, gt in enumerate(gts_here):
                if j in matched[img]:
                    continue
                v = iou(box, gt)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= iou_thr and best_j >= 0:
                matched[img].add(best_j)
                tp.append(1)
                fp.append(0)
            else:
                tp.append(0)
                fp.append(1)

        if not tp:
            aps[lab] = 0.0
            continue
        tp_cum = [sum(tp[:i + 1]) for i in range(len(tp))]
        fp_cum = [sum(fp[:i + 1]) for i in range(len(fp))]
        recall = [t / n_gt for t in tp_cum]
        precision = [t / (t + f) if (t + f) > 0 else 0.0
                     for t, f in zip(tp_cum, fp_cum)]
        aps[lab] = voc_ap(recall, precision)

    valid = {k: v for k, v in aps.items() if v == v}   # 去掉 nan
    rare_set = set(rare_labels)
    rare = {k: v for k, v in valid.items() if k in rare_set}
    common = {k: v for k, v in valid.items() if k not in rare_set}

    def mean(d):
        return float(sum(d.values()) / len(d)) if d else float("nan")

    return {
        "mAP": mean(valid),
        "mAP_common": mean(common),
        "mAP_rare": mean(rare),
        "num_classes": len(valid),
        "per_class": valid,
    }