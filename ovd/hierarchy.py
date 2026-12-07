# -*- coding: utf-8 -*-
"""层级词表与同义词归并

解决开放词表检测里一个很实际的问题：**近义词互相压制**。

典型现象
--------
同一只杯子，词表里 `cup` / `mug` / `tumbler` 三个名字分数接近，模型在
不同图片间来回抖动。后果是：

  1. 评测时 AP 被拆到三个类上，每类预测数都很少 → 各类 AP 都偏低
  2. 同一张图里同一个物体可能被赋予不同名字 → 重复框
  3. 用户看到的名字不稳定

处理办法
--------
1. **同义词归并**：把近义词映射到一个规范名（canonical），预测时统一输出，
   评测时可选地对 GT 也做同样映射（必须在报告里写明口径）。
2. **上位词兜底**：细粒度类置信度低时，退到上位词（如 oscilloscope → instrument），
   宁可给一个"对但粗"的名字，也不给一个"错而精"的名字。

注意：归并 GT 会改变评测口径。正确做法是**两套口径都报**：
原始标签 mAP 与归并后 mAP，并在报告里说明差异来源。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

# 同义词组：组内第一个为规范名
SYNONYM_GROUPS: List[List[str]] = [
    ["cup", "mug", "tumbler", "teacup"],
    ["bottle", "flask", "water bottle"],
    ["laptop", "notebook computer"],
    ["cell phone", "mobile phone", "smartphone"],
    ["sofa", "couch"],
    ["backpack", "rucksack", "knapsack"],
    ["bicycle", "bike"],
    ["motorcycle", "motorbike"],
    ["television", "tv"],
    ["refrigerator", "fridge"],
    ["air conditioner", "ac unit"],
    ["fire hydrant", "hydrant"],
    ["trash can", "garbage can", "rubbish bin", "dustbin"],
    ["whiteboard", "white board"],
    ["projector", "beamer"],
    ["tripod", "camera tripod"],
    ["drone", "uav", "quadcopter"],
    ["oscilloscope", "scope"],
    ["fire extinguisher", "extinguisher"],
    ["soldering iron", "solder iron"],
    ["computer mouse", "mouse"],
    ["headphone", "headphones", "earphone", "earphones"],
    ["glasses", "eyeglasses", "spectacles"],
    ["parcel locker", "locker"],
]

# 上位词兜底：细粒度 -> 粗粒度
HYPERNYM: Dict[str, str] = {
    "mug": "container", "cup": "container", "bottle": "container",
    "tumbler": "container", "flask": "container",
    "oscilloscope": "instrument", "multimeter": "instrument",
    "soldering iron": "tool", "screwdriver": "tool", "wrench": "tool",
    "drill": "tool", "tripod": "support", "gimbal": "support",
    "drone": "aircraft", "airplane": "aircraft",
    "bicycle": "vehicle", "motorcycle": "vehicle", "car": "vehicle",
    "truck": "vehicle", "bus": "vehicle",
    "laptop": "computer", "monitor": "display", "keyboard": "input device",
    "cell phone": "phone", "tablet": "phone",
}

# 反向索引：任一写法 -> 规范名
_CANON: Dict[str, str] = {}
for _g in SYNONYM_GROUPS:
    canon = _g[0]
    for _w in _g:
        _CANON[_w.lower()] = canon


def canonical(label: str) -> str:
    """把近义词映射到规范名；未登录的原样返回（小写）。"""
    k = label.strip().lower()
    return _CANON.get(k, k)


def hypernym(label: str, levels: int = 1) -> str:
    """取上位词；没有定义则返回自身。"""
    cur = canonical(label)
    for _ in range(max(1, levels)):
        cur = HYPERNYM.get(cur, cur)
    return cur


def merge_synonyms(labels: Iterable[str]) -> List[str]:
    return [canonical(x) for x in labels]


def canonicalize_dets(dets: List, re_nms: bool = True, iou_thr: float = 0.5) -> List:
    """把预测标签归并到规范名，并在组内重新做 NMS。

    归并后原本属于同一物体的多个近义框会落在同一类里，需要重新去重，
    否则会同时保留 "cup 0.8" 与 "mug 0.75" 两个框。
    """
    from .fusion import nms

    for d in dets:
        d.meta["raw_label"] = d.label
        d.label = canonical(d.label)
    return nms(dets, iou_thr) if re_nms else dets


def canonicalize_annotations(anns: List[dict]) -> List[dict]:
    """评测口径的另一种选择：GT 也归并。

    这会改变评测结果，必须在报告里写明，并同时给出原始标签口径的数字。
    """
    out = []
    for a in anns:
        b = dict(a)
        b["label"] = canonical(a["label"])
        out.append(b)
    return out


def coverage(labels: Sequence[str], lexicon_names: Sequence[str]) -> float:
    """词表覆盖率：GT 类别中有多少能被词表表达。

    这个数字直接决定命名模块的上限——覆盖率之外的部分，命名无论多强都不对。
    """
    if not labels:
        return 0.0
    name_set = {canonical(n) for n in lexicon_names}
    hit = sum(1 for l in labels if canonical(l) in name_set)
    return hit / len(labels)


def suggest_missing(labels: Sequence[str], lexicon_names: Sequence[str]) -> List[str]:
    """列出词表里缺失、但 GT 中出现的类别——扩词表的直接依据。"""
    name_set = {canonical(n) for n in lexicon_names}
    miss = sorted({l.strip().lower() for l in labels if canonical(l) not in name_set})
    return miss