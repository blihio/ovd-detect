# -*- coding: utf-8 -*-
"""纯逻辑自测：不需要下载任何模型权重，可在 CPU 上秒级完成。

覆盖：提示词解析 / AP 计算 / 区域融合 / 词表与拒识
输出写入 tests/smoke_out.txt（UTF-8），便于在 Windows 控制台下查看。
"""

try:
    import sys as _sys
    _sys.stdout.reconfigure(errors='replace')
except Exception:
    pass

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ovd import lexicon
from ovd.fusion import Detection, fuse_regions, nms, reject_unknown
from ovd.metrics import average_precision, evaluate
from ovd.prompt_parser import parse

lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    lines.append(s)
    print(s.encode("utf-8", "replace").decode("ascii", "replace"))


# ---------------------------------------------------------------- 1 解析
log("=" * 60)
log("1) 提示词解析")
cases = [
    "检测图中的猫",
    "找出红色的杯子和蓝色的书",
    "数一数有几个杯子",
    "人手里的手机",
    "请标注出画面中正在跑的人和狗",
    "图中的所有目标",
]
for c in cases:
    q = parse(c)
    log(f"\n输入: {c}")
    for t in q.targets:
        log(f"   noun_zh={t.noun_zh!r} noun_en={t.noun_en!r} attrs={t.attrs} "
            f"rel={t.relation} anchor={t.anchor_zh!r} count={t.count} "
            f"generic={t.is_generic}")
    log(f"   grounding: {q.grounding_text()!r}")
    log(f"   display  : {[t.label_zh() for t in q.targets]}")

# ---------------------------------------------------------------- 2 AP
log("\n" + "=" * 60)
log("2) AP 计算")

# 完美预测
ap = average_precision([([0, 0, 10, 10], 0.9)], [[0, 0, 10, 10]])
assert abs(ap - 1.0) < 1e-6, ap
log(f"   完美预测 AP = {ap:.4f}  [期望 1.0]")

# 全错
ap0 = average_precision([([50, 50, 60, 60], 0.9)], [[0, 0, 10, 10]])
assert ap0 == 0.0
log(f"   全错预测 AP = {ap0:.4f}  [期望 0.0]")

# 一半召回：2 个 GT，1 个命中
ap05 = average_precision([([0, 0, 10, 10], 0.9)], [[0, 0, 10, 10], [20, 20, 30, 30]])
log(f"   半召回   AP = {ap05:.4f}  [VOC 全点插值，期望 0.5]")
assert abs(ap05 - 0.5) < 1e-6, ap05

# 完整评测
preds = [
    {"image_id": "a", "label": "cup", "box": [0, 0, 10, 10], "score": 0.9},
    {"image_id": "a", "label": "cup", "box": [50, 50, 60, 60], "score": 0.8},  # 误检
    {"image_id": "b", "label": "book", "box": [0, 0, 5, 5], "score": 0.7},
]
gts = [
    {"image_id": "a", "label": "cup", "box": [0, 0, 10, 10]},
    {"image_id": "b", "label": "book", "box": [0, 0, 5, 5]},
]
res = evaluate(preds, gts)
log(f"   mAP={res['mAP']:.4f} classes={res['num_classes']} "
    f"per_class={ {k: round(v,3) for k,v in res['per_class'].items()} }")

# ---------------------------------------------------------------- 3 融合
log("\n" + "=" * 60)
log("3) 多源区域融合（noisy-OR + 投票）")
d1 = Detection(box=[0, 0, 100, 100], score=0.6, label="cup", source="detector")
d2 = Detection(box=[2, 2, 98, 99], score=0.9, label="mug", source="lexicon")
d3 = Detection(box=[1, 1, 99, 99], score=0.5, label="cup", source="caption")
fused = fuse_regions([d1, d2, d3], iou_thr=0.55, agreement_bonus=0.15,
                     source_weights={"detector": 1.0, "lexicon": 0.9, "caption": 0.8})
for f in fused:
    log(f"   label={f.label!r} score={f.score:.3f} votes={f.meta['votes']} "
        f"sources={f.meta['sources']} box={[round(v,1) for v in f.box]}")
assert len(fused) == 1, "三个重叠框应融合成一个"
assert fused[0].label == "cup", fused[0].label
# 期望：cup = detector 0.6 与 caption 0.5*0.8=0.4
#       noisy-OR = 1-(0.4*0.6)=0.76，两源一致再乘 1.15 ≈ 0.874
assert 0.80 <= fused[0].score <= 0.95, fused[0].score
log("   [通过] 重叠框合并 / 同义名投票 / 一致性增益生效")

# 拒识
rej = reject_unknown([Detection([0, 0, 1, 1], 0.1, "cup", "x", {"votes": 1})], 0.5)
log(f"   低分拒识 -> label={rej[0].label!r} reason={rej[0].meta.get('reason')}")
assert rej[0].label == "unknown"

# NMS
dets = [Detection([0, 0, 10, 10], 0.9, "cat", "a"),
        Detection([1, 1, 11, 11], 0.8, "cat", "a"),
        Detection([50, 50, 60, 60], 0.7, "cat", "a")]
log(f"   NMS: 3 框 -> {len(nms(dets, 0.5))} 框")
assert len(nms(dets, 0.5)) == 2

# ---------------------------------------------------------------- 4 词表
log("\n" + "=" * 60)
log("4) 词表")
full = lexicon.full_lexicon()
log(f"   CORE={len(lexicon.CORE)} RARE={len(lexicon.RARE)} "
    f"DOMAIN={len(lexicon.DOMAIN)} 合并去重后={len(full)}")
assert len(full) == len(set(full)), "词表有重复"
log("   [通过] 无重复，合并正常")

log("\n" + "=" * 60)
log("全部纯逻辑自测通过 [OK]")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "smoke_out.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))