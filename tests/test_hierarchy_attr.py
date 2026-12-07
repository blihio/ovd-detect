# -*- coding: utf-8 -*-
"""层级词表与属性验证的单元测试（不需要任何模型权重）

    python tests/test_hierarchy_attr.py
"""

try:
    import sys as _sys
    _sys.stdout.reconfigure(errors='replace')
except Exception:
    pass

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ovd import hierarchy as H
from ovd.attributes import _values, apply_attribute_gate, decide, softmax
from ovd.fusion import Detection

ok = 0


def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1


# ---------------------------------------------------------------- 同义词
check(H.canonical("Mug") == "cup", "大写与同义词应归并到 cup")
check(H.canonical("tumbler") == "cup", "tumbler -> cup")
check(H.canonical("未知物体") == "未知物体", "未登录词原样返回")
check(H.merge_synonyms(["mug", "cup", "bottle"]) == ["cup", "cup", "bottle"],
      "批量归并")

# 归并后应重新 NMS：cup 与 mug 框重叠，只保留一个
dets = [
    Detection([0, 0, 10, 10], 0.9, "cup", "detector"),
    Detection([1, 1, 11, 11], 0.8, "mug", "lexicon"),
    Detection([50, 50, 60, 60], 0.7, "cup", "detector"),
]
merged = H.canonicalize_dets(dets, re_nms=True, iou_thr=0.5)
check(len(merged) == 2, f"归并后应剩 2 个框，实际 {len(merged)}")
check(all(d.label == "cup" for d in merged), "全部归并为 cup")
check(merged[0].meta["raw_label"] in ("cup", "mug"), "保留原始标签用于追溯")

# 上位词
check(H.hypernym("oscilloscope") == "instrument", "示波器上位词为 instrument")
check(H.hypernym("cup") == "container", "cup 上位词为 container")

# 词表覆盖
lex = ["cup", "book", "laptop"]
check(abs(H.coverage(["mug", "book", "oscilloscope"], lex) - 2 / 3) < 1e-6,
      "覆盖率：mug->cup 命中，book 命中，示波器不命中")
miss = H.suggest_missing(["mug", "book", "oscilloscope"], lex)
check(miss == ["oscilloscope"], f"缺失类别应为 oscilloscope，实际 {miss}")

# ---------------------------------------------------------------- 属性
vals = _values("color")
check("red" in vals and "blue" in vals, "颜色候选应包含 red/blue")
check(len(vals) == len(set(vals)), "候选值不应重复")

probs = np.array([0.72, 0.10, 0.08, 0.10])
names = ["red", "blue", "green", "black"]
check(decide(probs, names, "red", 0.5) is True, "红色概率 0.72 应通过")
check(decide(probs, names, "blue", 0.5) is False, "蓝色概率 0.10 应拒绝")
check(decide(probs, names, "purple", 0.5) is True, "未在候选集内的值保守放行")

# softmax 归一性
s = softmax(np.array([[1.0, 2.0, 3.0]]))
check(abs(s.sum() - 1.0) < 1e-6, "softmax 应归一")
check(np.all(s >= 0) and np.all(s <= 1), "softmax 值域")

# 网关过滤
dets2 = [Detection([0, 0, 10, 10], 0.9, "cup", "detector"),
         Detection([20, 20, 30, 30], 0.8, "cup", "detector"),
         Detection([40, 40, 50, 50], 0.7, "cup", "detector")]
pmat = np.array([[0.7, 0.2, 0.1],
                 [0.1, 0.8, 0.1],
                 [0.15, 0.15, 0.7]])
kept = apply_attribute_gate(dets2, pmat, ["red", "blue", "green"], "red", 0.5)
check(len(kept) == 1, f"只保留红色，实际 {len(kept)}")
check("attr_rejected" in dets2[1].meta, "被拒的应记录原因")

print(f"全部 {ok} 项断言通过 [OK]")