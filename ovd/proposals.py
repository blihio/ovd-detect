# -*- coding: utf-8 -*-
"""类无关提议生成器（issue #5）

开放词表检测的第一阶段只回答「哪里像物体」，**不关心是什么**。这个阶段
的召回率就是整个系统的上限：提议没框住的目标，后面四源融合再怎么聪明也
救不回来。本模块把四种提议源统一成同一个接口，方便做「提议方法 × 召回率
× 平均框数 × 耗时」的对照实验。

    gen = build_proposals("sam")          # 或 selective_search / gdino / hybrid
    boxes = gen.generate(pil_image)       # -> List[[x1, y1, x2, y2]]

四种源
------
gdino            用 G-DINO + 「检测图中的所有目标」当类无关检测器（基线现状）
selective_search OpenCV 选择性搜索：经典、无训练、CPU 可跑
sam               SAM ViT-B 自动掩码：深度提议，掩码外接框即提议框
hybrid            三者并集 + 类无关 NMS（本组的混合提议策略）

为什么 hybrid 有意义
--------------------
经典提议对「纹理边界清楚」的物体（椅子、显示器）召回好，但对低对比度、
大面积物体容易碎；SAM 对物体边界敏感、几乎不漏「显著物体」，但会产生大量
嵌套掩码；G-DINO 的类无关框数量少、语义先验强但召回受限。三者互补。
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence

import numpy as np

Box = List[float]


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) +
          max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter)
    return inter / ua if ua > 0 else 0.0


def nms_boxes(boxes: Sequence[Sequence[float]], iou_thr: float = 0.7,
              max_boxes: int = 0, order: str = "area") -> List[Box]:
    """纯框 NMS。

    order="area"  按面积从大到小保留（无分数的提议源，默认）
    order="input" 保持输入顺序（混合提议用：检测器框优先、SAM 次之、SS 最后）
    """
    if order == "area":
        idx = sorted(range(len(boxes)),
                     key=lambda i: -((boxes[i][2] - boxes[i][0]) *
                                     (boxes[i][3] - boxes[i][1])))
    else:
        idx = range(len(boxes))
    keep: List[Box] = []
    for i in idx:
        b = [float(v) for v in boxes[i]]
        if all(_iou(b, k) < iou_thr for k in keep):
            keep.append(b)
        if max_boxes and len(keep) >= max_boxes:
            break
    return keep


class BaseProposals:
    name = "base"

    def generate(self, image) -> List[Box]:
        raise NotImplementedError

    def __repr__(self):
        return f"<{self.name}>"


class SelectiveSearchProposals(BaseProposals):
    """OpenCV 选择性搜索（经典提议）。

    cv2.ximgproc 属于 opencv-contrib，若没装会给出明确安装提示。
    """

    name = "selective_search"

    def __init__(self, max_boxes: int = 300, mode: str = "fast"):
        self.max_boxes = max_boxes
        self.mode = mode

    def generate(self, image) -> List[Box]:
        import cv2
        try:
            ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
        except AttributeError as e:
            raise ImportError(
                "选择性搜索需要 opencv-contrib-python："
                "pip install opencv-contrib-python") from e

        img = np.array(image.convert("RGB"))[:, :, ::-1].copy()   # RGB -> BGR
        ss.setBaseImage(img)
        if self.mode == "fast":
            ss.switchToSelectiveSearchFast()
        else:
            ss.switchToSelectiveSearchQuality()
        rects = ss.process()
        boxes = [[float(x), float(y), float(x + w), float(y + h)]
                 for x, y, w, h in rects]
        # 去掉极小框，再做 NMS 控数量
        W, H = image.size
        boxes = [b for b in boxes
                 if (b[2] - b[0]) * (b[3] - b[1]) >= 0.002 * W * H]
        return nms_boxes(boxes, iou_thr=0.8, max_boxes=self.max_boxes)


class SamProposals(BaseProposals):
    """SAM 自动掩码（深度提议）。

    两条后端，自动选择：
      1) 官方 segment_anything + .pth 权重（若 checkpoint 存在且装了包）
      2) transformers 的 mask-generation pipeline（走 HF 缓存，方便组内共享）

    6GB 显存下 ViT-B + points_per_side=16 约 0.4~0.8s/张。
    """

    name = "sam"

    def __init__(self, checkpoint: str = "data/raw/weights/sam_vit_b_01ec64.pth",
                 model_type: str = "vit_b", device: str = "auto",
                 points_per_side: int = 16, pred_iou_thresh: float = 0.88,
                 stability_score_thresh: float = 0.92,
                 min_area: float = 200.0, max_boxes: int = 300,
                 model_id: str = "facebook/sam-vit-base"):
        self.checkpoint = checkpoint
        self.model_type = model_type
        from .models import resolve
        self.model_id = resolve("sam", model_id)
        self.device = device
        self.points_per_side = points_per_side
        self.pred_iou_thresh = pred_iou_thresh
        self.stability_score_thresh = stability_score_thresh
        self.min_area = min_area
        self.max_boxes = max_boxes
        self._gen = None
        self._backend = None
        self.load_time = 0.0

    def _device_index(self):
        import torch
        if self.device != "auto":
            if self.device.startswith("cuda"):
                return int(self.device.split(":")[-1]) if ":" in self.device else 0
            return -1
        return 0 if torch.cuda.is_available() else -1

    def _load(self):
        if self._gen is not None:
            return
        t = time.time()
        use_official = False
        try:
            import os
            from segment_anything import (SamAutomaticMaskGenerator,
                                          sam_model_registry)  # noqa: F401
            use_official = os.path.exists(self.checkpoint) and \
                os.path.getsize(self.checkpoint) > 300 * 1024 * 1024
        except Exception:
            use_official = False

        if use_official:
            import torch
            from segment_anything import (SamAutomaticMaskGenerator,
                                          sam_model_registry)
            dev = "cuda" if self._device_index() >= 0 else "cpu"
            sam = sam_model_registry[self.model_type](checkpoint=self.checkpoint)
            sam.to(device=dev)
            self._gen = SamAutomaticMaskGenerator(
                sam,
                points_per_side=self.points_per_side,
                pred_iou_thresh=self.pred_iou_thresh,
                stability_score_thresh=self.stability_score_thresh,
                min_mask_region_area=int(self.min_area),
                output_mode="coco_rle" if _has_pycocotools() else "binary_mask",
            )
            self._backend = "segment_anything"
        else:
            from transformers import pipeline
            self._gen = pipeline(
                "mask-generation", model=self.model_id,
                device=self._device_index())
            self._backend = "transformers"
        self.load_time = time.time() - t

    def generate(self, image) -> List[Box]:
        self._load()
        image = image.convert("RGB")
        boxes: List[Box] = []
        if self._backend == "segment_anything":
            arr = np.array(image)[:, :, ::-1].copy()   # SAM 官方接口要 BGR
            masks = self._gen.generate(arr)
            for m in masks:
                if m.get("area", 0) < self.min_area:
                    continue
                x, y, w, h = m["bbox"]
                boxes.append([float(x), float(y), float(x + w), float(y + h)])
        else:
            out = self._gen(image, points_per_batch=64)
            masks = out.get("masks", [])
            for m in masks:
                if hasattr(m, "convert"):                 # PIL
                    arr = np.array(m)
                else:
                    arr = np.asarray(m)
                if arr.ndim == 3:
                    arr = arr[..., 0]
                ys, xs = np.where(arr > 0)
                if len(xs) < 10:
                    continue
                x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                if (x2 - x1) * (y2 - y1) < self.min_area:
                    continue
                boxes.append([float(x1), float(y1), float(x2), float(y2)])
        return nms_boxes(boxes, iou_thr=0.85, max_boxes=self.max_boxes)


class GdinoGenericProposals(BaseProposals):
    """G-DINO 用通用提示词当类无关检测器（当前 proposal 模式的默认做法）。"""

    name = "gdino"

    def __init__(self, device: str = "auto", box_threshold: float = 0.20,
                 text_threshold: float = 0.20, max_boxes: int = 100,
                 detector: str = "gdino", shared_detector=None):
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_boxes = max_boxes
        self.detector_name = detector
        self._det = shared_detector

    def _load(self):
        if self._det is not None:
            return
        from .detectors import build_detector
        self._det = build_detector(self.detector_name, device=self.device,
                                   box_threshold=self.box_threshold,
                                   text_threshold=self.text_threshold)

    def generate(self, image) -> List[Box]:
        self._load()
        from .prompt_parser import parse
        query = parse("检测图中的所有目标")
        dets = self._det.detect(image, query)
        dets = sorted(dets, key=lambda d: -d.score)[: self.max_boxes]
        return [d.xyxy() for d in dets]


class CategoryPromptProposals(BaseProposals):
    """只沿用基线检测器在「类别提示词」下的框（对照组）。

    这就是当前 proposal 模式里 sources['detector'] 的框来源，用它来说明
    「仅靠检测器框」的召回上限，从而回答「提议阶段是不是系统瓶颈」。
    """

    name = "detector_prompt"

    def __init__(self, classes: Sequence[str], device: str = "auto",
                 box_threshold: float = 0.30, text_threshold: float = 0.25,
                 max_boxes: int = 0, detector: str = "gdino",
                 shared_detector=None):
        self.classes = list(classes)
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_boxes = max_boxes
        self.detector_name = detector
        self._det = shared_detector

    def _load(self):
        if self._det is not None:
            return
        from .detectors import build_detector
        self._det = build_detector(self.detector_name, device=self.device,
                                   box_threshold=self.box_threshold,
                                   text_threshold=self.text_threshold)

    def generate(self, image) -> List[Box]:
        self._load()
        from .prompt_parser import parse
        prompt = "检测图中的 " + "、".join(self.classes)
        dets = self._det.detect(image, parse(prompt))
        dets = sorted(dets, key=lambda d: -d.score)
        if self.max_boxes:
            dets = dets[: self.max_boxes]
        return [d.xyxy() for d in dets]


class HybridProposals(BaseProposals):
    """经典 + 深度混合：各源并集后做严格的类无关 NMS。"""

    name = "hybrid"

    def __init__(self, sources: Sequence[BaseProposals], iou_thr: float = 0.7,
                 max_boxes: int = 300):
        self.sources = list(sources)
        self.iou_thr = iou_thr
        self.max_boxes = max_boxes
        self.last_source_counts = {}

    def generate(self, image) -> List[Box]:
        all_boxes: List[Box] = []
        counts = {}
        for s in self.sources:
            b = s.generate(image)
            counts[s.name] = len(b)
            all_boxes.extend(b)
        self.last_source_counts = counts
        # 输入顺序 = 检测器框 → SAM → 选择性搜索，等价于「有分数的源优先」，
        # 这样在 50/100 框的小预算下也能保住高置信提议。
        return nms_boxes(all_boxes, iou_thr=self.iou_thr,
                         max_boxes=self.max_boxes, order="input")


def _has_pycocotools() -> bool:
    try:
        import pycocotools  # noqa: F401
        return True
    except Exception:
        return False


def build_proposals(name: str, **kwargs) -> BaseProposals:
    name = name.lower()
    if name in ("ss", "selective_search", "selective-search"):
        return SelectiveSearchProposals(**kwargs)
    if name == "sam":
        return SamProposals(**kwargs)
    if name == "gdino":
        return GdinoGenericProposals(**kwargs)
    if name == "hybrid":
        parts = [GdinoGenericProposals(**kwargs),
                 SelectiveSearchProposals(
                     max_boxes=kwargs.get("max_boxes", 300)),
                 SamProposals(checkpoint=kwargs.get("sam_checkpoint",
                                                    "data/raw/weights/sam_vit_b_01ec64.pth"),
                              device=kwargs.get("device", "auto"),
                              points_per_side=kwargs.get("points_per_side", 16))]
        return HybridProposals(parts, max_boxes=kwargs.get("max_boxes", 300))
    raise ValueError(f"未知提议方法 {name}")


PROPOSAL_CHOICES = ("gdino", "selective_search", "sam", "hybrid")