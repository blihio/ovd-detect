# -*- coding: utf-8 -*-
"""检测器封装：统一接口，屏蔽各模型 API 差异

统一接口：
    det = build_detector("gdino")           # 按名字构建
    results = det.detect(pil_image, query)  # query: prompt_parser.Query
    # -> List[fusion.Detection]（box 为 xyxy 像素坐标）

支持的后端
----------
gdino       Grounding DINO（transformers）  —— 自由文本零样本检测，主力
owlv2       OWLv2（transformers）           —— 开放词表，对比基线
yoloe       YOLOE（ultralytics）            —— 实时，现场 demo
yolo_world  YOLO-World（ultralytics）       —— 实时，轻量对照
yolo        YOLOv8 闭集（ultralytics）      —— 反例：证明闭集模型会失败

所有重依赖都是惰性导入：没装 ultralytics 也能跑 gdino。
"""
from __future__ import annotations

import os
from typing import List, Optional

from .fusion import Detection
from .prompt_parser import Query

DEFAULT_MODELS = {
    "gdino": "IDEA-Research/grounding-dino-tiny",
    "owlv2": "google/owlv2-base-patch16-ensemble",
    "yoloe": "yoloe-11s.pt",
    "yolo_world": "yolov8s-worldv2.pt",
    "yolo": "yolov8s.pt",
}


class BaseDetector:
    name = "base"

    def __init__(self, model_id: Optional[str] = None, device: str = "auto",
                 box_threshold: float = 0.30, text_threshold: float = 0.25,
                 max_side: Optional[int] = None, precision: str = "fp32"):
        self.model_id = model_id or DEFAULT_MODELS[self.name]
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_side = max_side
        if precision not in ("fp16", "fp32"):
            raise ValueError("precision must be fp16 or fp32")
        self.precision = precision
        self._loaded = False

    def _pick_device(self):
        import torch
        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def detect(self, image, query: Query) -> List[Detection]:
        raise NotImplementedError


class GroundingDinoDetector(BaseDetector):
    """Grounding DINO：文本与图像在编码器内深度融合，零样本定位强。"""
    name = "gdino"

    def _load(self):
        if self._loaded:
            return
        from transformers import (AutoModelForZeroShotObjectDetection,
                                  AutoProcessor)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        # Grounding DINO 默认把短边放大到 800，CPU 上很慢；max_side 用来压低输入分辨率
        if self.max_side:
            ip = getattr(self.processor, "image_processor", None)
            if ip is not None and hasattr(ip, "size"):
                ip.size = {"shortest_edge": int(self.max_side),
                           "longest_edge": int(self.max_side * 1.6)}
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
        import torch
        dev = self._pick_device()
        dtype = torch.float16 if self.precision == "fp16" and str(dev).startswith("cuda") else torch.float32
        self.model.to(device=dev, dtype=dtype).eval()
        self._loaded = True

    def detect(self, image, query: Query) -> List[Detection]:
        self._load()
        import torch
        text = query.grounding_text()
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        dev = self._pick_device()
        inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        # Grounding DINO creates some positional/text tensors in fp32. Autocast
        # keeps linear/attention inputs compatible with fp16 model weights.
        with torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=torch.float16,
                enabled=self.precision == "fp16" and str(dev).startswith("cuda")):
            outputs = self.model(**inputs)

        kwargs = dict(target_sizes=[image.size[::-1]])
        # 兼容不同 transformers 版本的参数名
        try:
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs["input_ids"],
                threshold=self.box_threshold, text_threshold=self.text_threshold,
                **kwargs)
        except TypeError:
            res = self.processor.post_process_grounded_object_detection(
                outputs, box_threshold=self.box_threshold,
                text_threshold=self.text_threshold, **kwargs)

        dets: List[Detection] = []
        if not res:
            return dets
        r = res[0]
        labels = r.get("text_labels", r.get("labels", []))
        for box, score, label in zip(r["boxes"], r["scores"], labels):
            if isinstance(label, str) and label.strip():
                dets.append(Detection(box=box.tolist(), score=float(score),
                                      label=label.strip(), source=self.name))
        return dets


class OwlV2Detector(BaseDetector):
    """OWLv2：以 CLIP 文本嵌入做区域匹配，开放词表经典方法。"""
    name = "owlv2"

    def _load(self):
        if self._loaded:
            return
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.processor = Owlv2Processor.from_pretrained(self.model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(self.model_id)
        self.model.to(self._pick_device()).eval()
        self._loaded = True

    def detect(self, image, query: Query) -> List[Detection]:
        self._load()
        import torch
        texts = query.owl_texts()
        flat = texts[0]
        inputs = self.processor(text=[flat], images=image, return_tensors="pt")
        dev = self._pick_device()
        inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=dev)
        res = self.processor.post_process_object_detection(
            outputs=outputs, target_sizes=target_sizes,
            threshold=self.box_threshold)
        dets: List[Detection] = []
        if not res:
            return dets
        r = res[0]
        for box, score, label_idx in zip(r["boxes"], r["scores"], r["labels"]):
            dets.append(Detection(box=box.tolist(), score=float(score),
                                  label=flat[int(label_idx)], source=self.name))
        return dets


class _UltralyticsMixin:
    """YOLOE / YOLO-World 共用逻辑。"""
    _loader = None

    def _load(self):
        if self._loaded:
            return
        if self.name == "yoloe":
            from ultralytics import YOLOE as Loader
        elif self.name == "yolo_world":
            from ultralytics import YOLOWorld as Loader
        else:
            from ultralytics import YOLO as Loader
        self.model = Loader(self.model_id)
        self._loaded = True

    def _apply_classes(self, names: List[str]):
        if self.name == "yoloe":
            self.model.set_classes(names, self.model.get_text_pe(names))
        elif self.name == "yolo_world":
            self.model.set_classes(names)

    def detect(self, image, query: Query) -> List[Detection]:
        self._load()
        names = [t.text_query() for t in query.targets if t.text_query()]
        if not names:
            names = ["object"]
        self._apply_classes(names)
        import numpy as np
        res = self.model.predict(np.array(image), conf=self.box_threshold,
                                 verbose=False)
        dets: List[Detection] = []
        if not res:
            return dets
        r = res[0]
        if r.boxes is None:
            return dets
        model_names = r.names
        for b in r.boxes:
            xyxy = b.xyxy[0].tolist()
            score = float(b.conf[0])
            lab = model_names[int(b.cls[0])] if model_names else ""
            dets.append(Detection(box=xyxy, score=score, label=str(lab),
                                  source=self.name))
        return dets


class YoloEDetector(_UltralyticsMixin, BaseDetector):
    name = "yoloe"


class YoloWorldDetector(_UltralyticsMixin, BaseDetector):
    name = "yolo_world"


class YoloDetector(_UltralyticsMixin, BaseDetector):
    """闭集 YOLOv8：用于证明"固定类别表"在新类别上必然失效。"""
    name = "yolo"

    def _apply_classes(self, names: List[str]):
        pass   # 闭集模型无法改类别


_REGISTRY = {
    "gdino": GroundingDinoDetector,
    "owlv2": OwlV2Detector,
    "yoloe": YoloEDetector,
    "yolo_world": YoloWorldDetector,
    "yolo": YoloDetector,
}


def build_detector(name: str, **kwargs) -> BaseDetector:
    if name not in _REGISTRY:
        raise ValueError(f"未知检测器 {name}，可选：{list(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)
