# -*- coding: utf-8 -*-
"""多源结果融合与开放集拒识

本模块承载整个方案的核心创新点：**多源证据的噪声或（noisy-OR）融合**。

思想
----
不同证据源（基座检测器 / 词表检索 / 生成式命名 / 上下文先验）对同一个
候选框给出"它是 X"的判断，可以看作相互独立的弱证据。若把每个源的
置信度视为该判断成立的概率，则多源融合的自然形式是：

    P(成立) = 1 - Π_s (1 - p_s)

noisy-OR 能叠加多源弱证据，但单源高分仍可主导输出；各源相关、分数未经
校准时，融合结果只是分数，不能直接解释为正确率。工作点必须由验证集选择。

同时提供源一致性计数 source_votes，用于"证据充分性"判断。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


@dataclass
class Detection:
    box: Sequence[float]                 # [x1, y1, x2, y2]
    score: float
    label: str = ""
    source: str = ""
    meta: Dict = field(default_factory=dict)

    def xyxy(self) -> List[float]:
        return [float(v) for v in self.box]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) +
          max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter)
    return inter / ua if ua > 0 else 0.0


def nms(dets: List[Detection], iou_thr: float = 0.5) -> List[Detection]:
    """标准 NMS（同类内）。"""
    if not dets:
        return []
    out: List[Detection] = []
    for lab in {d.label for d in dets}:
        group = sorted([d for d in dets if d.label == lab],
                       key=lambda d: -d.score)
        keep: List[Detection] = []
        for d in group:
            if all(iou(d.box, k.box) < iou_thr for k in keep):
                keep.append(d)
        out.extend(keep)
    return sorted(out, key=lambda d: -d.score)


def class_agnostic_nms(dets: List[Detection], iou_thr: float = 0.6) -> List[Detection]:
    """跨类别去重：同一区域被赋予多个相近名字时，只保留最高分。

    开放词表下这是必要的一步——"cup" 和 "mug" 往往框住同一物体。
    """
    if not dets:
        return []
    keep: List[Detection] = []
    for d in sorted(dets, key=lambda x: -x.score):
        if all(iou(d.box, k.box) < iou_thr for k in keep):
            keep.append(d)
    return keep


def fuse_sources(
    per_source: Dict[str, List[Detection]],
    weights: Optional[Dict[str, float]] = None,
    iou_thr: float = 0.55,
    agreement_bonus: float = 0.0,
) -> List[Detection]:
    """把多个源对同一类别、同一区域的判断做 noisy-OR 融合。

    per_source: {"gdino": [...], "lexicon": [...], ...}
    weights:    每个源的权重（默认 1.0）
    """
    weights = weights or {}
    # 1) 按 label 聚合所有源的框
    by_label: Dict[str, List[Detection]] = {}
    for src, dets in per_source.items():
        for d in dets:
            d.source = src
            by_label.setdefault(d.label, []).append(d)

    fused_all: List[Detection] = []
    for lab, dets in by_label.items():
        dets = sorted(dets, key=lambda d: -d.score)
        clusters: List[List[Detection]] = []
        for d in dets:
            placed = False
            for cl in clusters:
                if iou(d.box, cl[0].box) >= iou_thr:
                    cl.append(d)
                    placed = True
                    break
            if not placed:
                clusters.append([d])

        for cl in clusters:
            # 同一源只保留最高分，避免源内重复放大
            best_per_src: Dict[str, Detection] = {}
            for d in cl:
                w = weights.get(d.source, 1.0)
                p = min(1.0, d.score * w)
                if d.source not in best_per_src or p > best_per_src[d.source].score:
                    first = best_per_src.get(d.source)
                    if first is None:
                        best_per_src[d.source] = Detection(d.box, p, lab, d.source)
                    else:
                        first.score = p
                        first.box = d.box

            probs = [min(1.0 - 1e-6, max(0.0, d.score)) for d in best_per_src.values()]
            noisy_or = 1.0 - float(np.prod([1.0 - p for p in probs]))
            votes = len(best_per_src)
            score = min(1.0, noisy_or + agreement_bonus * max(0, votes - 1))

            # 融合框：按分数加权平均
            ws = np.array([max(1e-6, d.score) for d in best_per_src.values()])
            boxes = np.array([d.xyxy() for d in best_per_src.values()])
            fused_box = (boxes * ws[:, None]).sum(0) / ws.sum()

            fused_all.append(Detection(
                box=fused_box.tolist(), score=score, label=lab, source="fused",
                meta={"votes": votes, "sources": list(best_per_src.keys()),
                      "raw": {s: float(d.score) for s, d in best_per_src.items()}},
            ))
    return sorted(fused_all, key=lambda d: -d.score)


def reject_unknown(
    dets: Iterable[Detection],
    threshold: float = 0.25,
    min_votes: int = 1,
) -> List[Detection]:
    """开放集拒识：证据不足的候选不作为正常检测输出。

    返回的 Detection.label 会被改写为 "unknown"，并保留原因，便于报告里
    展示"模型知道自己不知道"。
    """
    if not np.isfinite(threshold) or not 0 <= threshold <= 1 or min_votes < 1:
        raise ValueError("invalid rejection threshold or vote count")
    out = []
    for d in dets:
        d = Detection(d.xyxy(), float(d.score), d.label, d.source, deepcopy(d.meta))
        votes = d.meta.get("votes", 1)
        if d.score < threshold or votes < min_votes:
            d.meta["reason"] = (f"score={d.score:.3f}<{threshold}"
                                if d.score < threshold
                                else f"votes={votes}<{min_votes}")
            d.meta.setdefault("original_label", d.label)
            d.label = "unknown"
        out.append(d)
    return out


def fuse_regions(
    dets: List[Detection],
    iou_thr: float = 0.55,
    agreement_bonus: float = 0.15,
    min_votes_for_named: int = 1,
    source_weights: Optional[Dict[str, float]] = None,
    strategy: str = "noisy_or",
) -> List[Detection]:
    """区域优先融合（推荐用于开放词表）。

    与 fuse_sources 的区别：先按空间把各源的框聚类，再在簇内对**候选名字**
    投票。这样即使各源给出的名字写法不同（"cup" vs "mug"），只要框重叠，
    也能进入同一簇比较，避免"同一物体被拆成多条结果"。

    簇内融合规则：
      对每个候选名 L：p_L = noisy-OR(投票给 L 的各源分数 × 源权重)
      再乘一致性增益 (1 + agreement_bonus * (投票源数 - 1))
      选 p 最大的 L；若该 L 的支撑源数 >= min_votes_for_named 则接受，
      否则标记 unknown。

    为什么需要一致性增益和源权重
    ----------------------------
    不同源的分数尺度天然不可比：检测器的框置信度多在 0.3~0.5，而词表
    检索的 margin 置信度可以到 0.9。若直接比较，词表会压过一切。这在
    开放词表融合里是典型的"分数校准陷阱"。本实现用两个手段缓解：
      1) source_weights 显式声明每个源的可信度上限；
      2) 乘法一致性增益让"多源共同支撑"获得额外加分，符合"孤证不立"。
    更严谨的做法是各源分别做温度缩放/等渗回归校准，可作为报告的改进点。
    """
    if strategy not in ("noisy_or", "max", "weighted_mean"):
        raise ValueError("strategy must be noisy_or, max or weighted_mean")
    if not 0 <= agreement_bonus <= 1 or not 0 < iou_thr <= 1 or min_votes_for_named < 1:
        raise ValueError("invalid fusion threshold, bonus or vote count")
    source_weights = source_weights or {}
    if any(not np.isfinite(w) or not 0 <= w <= 1 for w in source_weights.values()):
        raise ValueError("source weights must be finite and in [0, 1]")
    if any(not np.isfinite(d.score) or not 0 <= d.score <= 1 for d in dets):
        raise ValueError("fusion inputs must have finite scores in [0, 1]")
    if not dets:
        return []

    # 1) 聚类
    ordered = sorted((d for d in dets if source_weights.get(d.source or "anon", 1.0) > 0),
                     key=lambda d: -d.score)
    clusters: List[List[Detection]] = []
    for d in ordered:
        placed = False
        for cl in clusters:
            if iou(d.box, cl[0].box) >= iou_thr:
                cl.append(d)
                placed = True
                break
        if not placed:
            clusters.append([d])

    out: List[Detection] = []
    for cl in clusters:
        # 2) 簇内按名字聚合证据（每源每名只取最高分，并乘源权重）
        per_label: Dict[str, Dict[str, float]] = {}
        for d in cl:
            s = d.source or "anon"
            w = source_weights.get(s, 1.0)
            if w == 0:
                continue
            per_label.setdefault(d.label, {})
            v = min(1.0, d.score * w)
            per_label[d.label][s] = max(per_label[d.label].get(s, 0.0), v)

        scored = []
        for lab, src_scores in per_label.items():
            probs = [min(1 - 1e-6, max(0.0, v)) for v in src_scores.values()]
            if strategy == "noisy_or":
                p = 1.0 - float(np.prod([1.0 - x for x in probs]))
            elif strategy == "max":
                p = max(src_scores.values())
            else:
                # src_scores stores w_s * p_s. Normalize once by sum(w_s).
                p = sum(src_scores.values()) / sum(source_weights.get(s, 1.0) for s in src_scores)
            p = min(1.0, p * (1.0 + agreement_bonus * max(0, len(src_scores) - 1)))
            scored.append((p, lab, src_scores))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            continue
        p, lab, src_scores = scored[0]

        # One box per supporting source. Duplicate or competing names must not
        # move the winning object's coordinates or inflate its vote count.
        supporters = {}
        for d in cl:
            s = d.source or "anon"
            if d.label == lab and s in src_scores:
                if s not in supporters or d.score > supporters[s].score:
                    supporters[s] = d
        ws = np.array([max(1e-6, src_scores[s]) for s in supporters])
        boxes = np.array([d.xyxy() for d in supporters.values()])
        fused_box = (boxes * ws[:, None]).sum(0) / ws.sum()

        votes = len(src_scores)
        det = Detection(box=fused_box.tolist(), score=p, label=lab, source="fused",
                        meta={"votes": votes, "sources": list(src_scores),
                              "raw": {k: float(v) for k, v in src_scores.items()},
                              "n_cluster": len(cl), "strategy": strategy})
        if votes < min_votes_for_named:
            det.meta["original_label"] = lab
            det.meta["reason"] = f"votes={votes}<{min_votes_for_named}"
            det.label = "unknown"
        out.append(det)
    return sorted(out, key=lambda d: -d.score)


def describe_unknown(box: Sequence[float], attrs: Optional[Dict] = None) -> str:
    """给真正叫不出名字的目标一个属性化描述，而不是硬编一个名字。"""
    parts = []
    if attrs:
        for k in ("color", "shape", "material", "size", "state"):
            if attrs.get(k):
                parts.append(str(attrs[k]))
    return ("、".join(parts) + "的未知物体") if parts else "未知物体"
