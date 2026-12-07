# -*- coding: utf-8 -*-
"""属性约束验证器（CLIP 零样本属性判别）

问题
----
提示词「找出红色的杯子」被解析成 {noun: cup, color: red} 之后，检测器只能
保证框里是"杯子"，不能保证是"红的"。属性约束必须单独验证，否则
「红色的杯子」和「杯子」没有区别。

做法
----
对每个候选框裁剪出的区域，构造一组互斥描述的文本：
    "a red cup" / "a blue cup" / "a green cup" / ...
计算图像—文本相似度后做 softmax，得到「这个区域是红色杯子的概率」，
再与阈值比较，决定保留还是丢弃。

为什么用「互斥候选集 + softmax」而不是「正例 vs 反例」二分类：
  二分类的负例难以定义（"不是红色的" encompasses 所有其他颜色和其他物体），
  而互斥候选集给出的是一个规整的概率分布，阈值有明确含义，也便于校准。

显存说明
--------
CLIP ViT-B/32 权重约 350MB，fp16 下 2GB 显存足够，batch 取 8 即可。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .fusion import Detection
from .prompt_parser import ATTR_DICT


def _values(kind: str) -> List[str]:
    """取某类属性在英文侧的候选值（去重、保持稳定顺序）。"""
    seen, out = set(), []
    for en in ATTR_DICT.get(kind, {}).values():
        if en not in seen:
            seen.add(en)
            out.append(en)
    return out


def decide(probs: Sequence[float], names: Sequence[str], value: str,
           threshold: float = 0.50) -> bool:
    """纯逻辑：给定一组候选概率，判断请求的属性是否成立。

    单独抽出来是为了能在没有模型的情况下做单元测试。
    """
    if value not in names:
        # 请求的属性值不在候选集内，无法验证，保守放行
        return True
    p = float(probs[names.index(value)])
    return p >= threshold


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-9)


class AttributeVerifier:
    """基于 CLIP 的属性判别器。"""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32",
                 device: str = "auto", half: bool = True,
                 threshold: float = 0.50):
        self.model_id = model_id
        self.device = device
        self.half = half
        self.threshold = threshold
        self._loaded = False

    def _pick_device(self):
        import torch
        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load(self):
        if self._loaded:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor
        dev = self._pick_device()
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.model = CLIPModel.from_pretrained(self.model_id).to(dev).eval()
        if self.half and dev == "cuda":
            self.model = self.model.half()
        self._dev = dev
        self._loaded = True

    # ------------------------------------------------------------ 核心
    def probabilities(self, image, boxes: Sequence[Sequence[float]],
                      noun: str, kind: str,
                      template: str = "a {} {}") -> np.ndarray:
        """返回 (N_boxes, N_values) 的属性概率矩阵。"""
        self._load()
        import torch

        values = _values(kind)
        if not values or len(boxes) == 0:
            return np.zeros((len(boxes), 0), dtype=np.float32)

        texts = [template.format(v, noun) for v in values]
        W, H = image.size
        crops = []
        for b in boxes:
            x1, y1, x2, y2 = [int(max(0, v)) for v in b]
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                crops.append(image.convert("RGB"))
            else:
                crops.append(image.crop((x1, y1, x2, y2)).convert("RGB"))

        with torch.no_grad():
            tinp = self.processor(text=texts, return_tensors="pt",
                                  padding=True, truncation=True)
            tinp = {k: v.to(self._dev) for k, v in tinp.items()}
            tf = self.model.get_text_features(**tinp)
            tf = tf / tf.norm(dim=-1, keepdim=True)

            feats = []
            batch = 8
            for i in range(0, len(crops), batch):
                iinp = self.processor(images=crops[i:i + batch], return_tensors="pt",
                                      padding=True)
                iinp = {k: v.to(self._dev) for k, v in iinp.items()}
                f = self.model.get_image_features(**iinp)
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.float().cpu().numpy())
        img = np.concatenate(feats, 0)
        txt = tf.float().cpu().numpy()
        logits = img @ txt.T * 100.0        # 温度系数，CLIP 常用量级
        return softmax(logits, axis=-1)

    def filter(self, image, dets: List[Detection], target,
               threshold: Optional[float] = None) -> List[Detection]:
        """按 target.attrs 过滤检测结果。"""
        if not dets or not getattr(target, "attrs", None):
            return dets
        thr = self.threshold if threshold is None else threshold
        noun = target.noun_en or target.noun_zh or "object"

        keep = [True] * len(dets)
        boxes = [d.box for d in dets]
        for kind, value in target.attrs.items():
            probs = self.probabilities(image, boxes, noun, kind)
            if probs.size == 0:
                continue
            values = _values(kind)
            for i in range(len(dets)):
                if not keep[i]:
                    continue
                if not decide(probs[i], values, value, thr):
                    dets[i].meta["attr_rejected"] = f"{kind}={value} p={probs[i].max():.3f}"
                    keep[i] = False

        return [d for d, k in zip(dets, keep) if k]


def apply_attribute_gate(dets: List[Detection], probs: np.ndarray,
                         names: Sequence[str], value: str,
                         threshold: float = 0.5) -> List[Detection]:
    """不依赖模型的纯逻辑版本，便于测试与消融。"""
    if probs.size == 0:
        return dets
    out = []
    for d, row in zip(dets, probs):
        if decide(row, names, value, threshold):
            out.append(d)
        else:
            d.meta["attr_rejected"] = value
    return out