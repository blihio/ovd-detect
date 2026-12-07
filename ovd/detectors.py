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
                 max_side: Optional[int] = None, half: bool = False):
        from .models import resolve
        # 优先用 data/raw/models 下的本地权重，其次才是 HF 仓库 id
        self.model_id = model_id or resolve(self.name, DEFAULT_MODELS[self.name])
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_side = max_side
        self.half = half
        self._loaded = False

    def _pick_device(self):
        import torch
        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _use_half(self) -> bool:
        return bool(self.half) and str(self._pick_device()).startswith("cuda")

    def _prep(self, inputs: dict) -> dict:
        """把 processor 输出搬到设备上。

        注意：不要在这里把张量转 half。G-DINO / OWLv2 的内部有少量 float32
        的位置编码 buffer，权重整体 half 后会在 decoder 里触发
        "mat1 and mat2 must have the same dtype"，正确做法是用 autocast。
        """
        dev = self._pick_device()
        return {k: (v.to(dev) if hasattr(v, "to") else v)
                for k, v in inputs.items()}

    def _forward(self, inputs: dict):
        """前向推理：half=True 时用 CUDA autocast 而不是 model.half()。"""
        import torch
        with torch.no_grad():
            if self._use_half():
                with torch.autocast("cuda", dtype=torch.float16):
                    return self.model(**inputs)
            return self.model(**inputs)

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
        self.model.to(self._pick_device()).eval()
        self._loaded = True

    def detect(self, image, query: Query) -> List[Detection]:
        self._load()
        import torch
        text = query.grounding_text()
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        inputs = self._prep(inputs)
        outputs = self._forward(inputs)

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
        inputs = self._prep(inputs)
        outputs = self._forward(inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=dev)
        res = self.processor.post_process_object_detection(
            outputs=outputs, target_sizes=target_sizes,
            threshold=self.box_threshold)
        dets: List[Detection] = []
        if not res:
            return dets
        # 标签要还原成类别名，而不是 "a photo of a xxx" 的模板串，
        # 否则和 GT 字符串对不上，mAP 会直接变成 0。
        names = [t.text_query() for t in query.targets if t.text_query()]
        r = res[0]
        for box, score, label_idx in zip(r["boxes"], r["scores"], r["labels"]):
            idx = int(label_idx)
            label = names[idx] if idx < len(names) else str(flat[idx])
            dets.append(Detection(box=box.tolist(), score=float(score),
                                  label=label, source=self.name))
        return dets


class _UltralyticsMixin:
    """YOLOE / YOLO-World 共用逻辑。"""
    _loader = None

    def _load(self):
        if self._loaded:
            return
        # ultralytics 默认把配置写到 %APPDATA%\Ultralytics，某些机器/沙箱下没有
        # 写权限会直接 PermissionError；统一指到项目内的 data/raw/ultralytics。
        from .models import REPO_ROOT
        cfg = os.path.join(REPO_ROOT, "data", "raw", "ultralytics")
        os.environ.setdefault("YOLO_CONFIG_DIR", cfg)
        os.makedirs(os.path.join(cfg, "Ultralytics"), exist_ok=True)
        if self.name == "yoloe":
            from ultralytics import YOLOE as Loader
        elif self.name == "yolo_world":
            from ultralytics import YOLOWorld as Loader
        else:
            from ultralytics import YOLO as Loader
        weights = self.model_id
        if not os.path.exists(weights):
            cand = os.path.join(REPO_ROOT, "data", "raw", "weights",
                                os.path.basename(weights))
            if os.path.exists(cand):
                weights = cand
        self.model = Loader(weights)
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