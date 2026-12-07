# -*- coding: utf-8 -*-
"""验证 metrics.evaluate 是否存在跨图误匹配"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

from ovd.metrics import evaluate

cases = [
    ("跨图错配", [{"image_id": "A", "label": "cup", "box": [0, 0, 10, 10], "score": 0.9}],
     [{"image_id": "B", "label": "cup", "box": [0, 0, 10, 10]}], 0.0),
    ("同图正确", [{"image_id": "A", "label": "cup", "box": [0, 0, 10, 10], "score": 0.9}],
     [{"image_id": "A", "label": "cup", "box": [0, 0, 10, 10]}], 1.0),
    ("同图位置错", [{"image_id": "A", "label": "cup", "box": [50, 50, 60, 60], "score": 0.9}],
     [{"image_id": "A", "label": "cup", "box": [0, 0, 10, 10]}], 0.0),
    ("两图各一对", [{"image_id": "A", "label": "cup", "box": [0, 0, 10, 10], "score": 0.9},
                    {"image_id": "B", "label": "cup", "box": [0, 0, 10, 10], "score": 0.9}],
     [{"image_id": "A", "label": "cup", "box": [0, 0, 10, 10]},
      {"image_id": "B", "label": "cup", "box": [0, 0, 10, 10]}], 1.0),
]

bad = 0
for name, preds, gts, expect in cases:
    r = evaluate(preds, gts, 0.5)
    got = r["mAP"]
    ok = abs(got - expect) < 1e-6
    if not ok:
        bad += 1
    print(f"{name:<10} 期望 {expect:.4f}  实际 {got:.4f}  {'OK' if ok else 'FAIL'}")

print()
if bad:
    print(f"发现 {bad} 项不符合预期 —— 评测逻辑需要修")
else:
    print("全部符合预期")