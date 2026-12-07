# -*- coding: utf-8 -*-
"""多源开放词表命名

回答课程任务里的关键一问：
    "图中出现了模型没学过的目标，如何识别未知目标，并获得其名称？"

这里实现四条证据源中的三条（第四条"检测器自身输出"在 detectors 里）：
    1) LexiconNamer   词表检索  —— CLIP 区域表征 vs. 大规模词表文本嵌入
    2) CaptionNamer   生成式命名 —— 区域裁剪 + 图像描述模型
    3) ContextPrior   上下文先验 —— 整图描述 -> 缩小候选词表

三者与检测器输出一起进入 fusion.fuse_sources 做 noisy-OR 融合。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import lexicon as lex


class LexiconNamer:
    """词表检索命名器。

    用 CLIP 把「区域裁剪」和「词表里每个名字」映射到同一空间，余弦相似度
    即"这个区域有多像 X"。无需任何训练，天生支持任意新增类别。
    """

    def __init__(self, names: Optional[Sequence[str]] = None,
                 model_id: str = "openai/clip-vit-base-patch32",
                 device: str = "auto", prompt_template: str = "a photo of a {}",
                 batch_size: int = 8, precision: str = "fp32"):
        self.names = list(names) if names else lex.full_lexicon()
        self.model_id = model_id
        self.device = device
        self.template = prompt_template
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        if precision not in ("fp16", "fp32"):
            raise ValueError("precision must be fp16 or fp32")
        self.precision = precision
        self._loaded = False
        self._text_emb: Optional[np.ndarray] = None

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
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        dev = self._pick_device()
        dtype = torch.float16 if self.precision == "fp16" and str(dev).startswith("cuda") else torch.float32
        self.model = CLIPModel.from_pretrained(self.model_id).to(device=dev, dtype=dtype).eval()
        self._loaded = True

    def _encode_text(self):
        if self._text_emb is not None:
            return self._text_emb
        self._load()
        import torch
        texts = [self.template.format(n) for n in self.names]
        embs = []
        with torch.no_grad():
            for i in range(0, len(texts), 128):
                batch = texts[i:i + 128]
                inp = self.processor(text=batch, return_tensors="pt",
                                     padding=True, truncation=True)
                dev = self._pick_device()
                inp = {k: v.to(dev) for k, v in inp.items()}
                e = self.model.get_text_features(**inp)
                embs.append(e.float().cpu().numpy())
        self._text_emb = np.concatenate(embs, 0)
        self._text_emb /= np.linalg.norm(self._text_emb, axis=1, keepdims=True) + 1e-8
        return self._text_emb

    def score_regions(self, image, boxes: Sequence[Sequence[float]],
                      pad: float = 0.05) -> np.ndarray:
        """返回 (N_regions, N_names) 的相似度矩阵。"""
        if len(boxes) == 0:
            return np.zeros((0, len(self.names)), dtype=np.float32)
        self._load()
        import torch
        crops = []
        W, H = image.size
        for b in boxes:
            x1, y1, x2, y2 = [float(v) for v in b]
            w, h = x2 - x1, y2 - y1
            x1 = max(0, int(x1 - pad * w)); y1 = max(0, int(y1 - pad * h))
            x2 = min(W, int(x2 + pad * w)); y2 = min(H, int(y2 + pad * h))
            if x2 - x1 < 2 or y2 - y1 < 2:
                x1, y1, x2, y2 = 0, 0, W, H
            crops.append(image.crop((x1, y1, x2, y2)).convert("RGB"))

        dev = self._pick_device()
        feats = []
        with torch.no_grad():
            for i in range(0, len(crops), self.batch_size):
                batch = crops[i:i + self.batch_size]
                inp = self.processor(images=batch, return_tensors="pt")
                inp = {k: v.to(dev) for k, v in inp.items()}
                inp["pixel_values"] = inp["pixel_values"].to(self.model.dtype)
                f = self.model.get_image_features(**inp)
                feats.append(f.float().cpu().numpy())
        img_emb = np.concatenate(feats, 0)
        img_emb /= np.linalg.norm(img_emb, axis=1, keepdims=True) + 1e-8

        txt_emb = self._encode_text()
        sim = img_emb @ txt_emb.T                      # 余弦相似度
        logit_scale = float(self.model.logit_scale.exp().cpu())
        return sim * logit_scale

    def topk(self, image, box: Sequence[float], k: int = 5) -> List[Tuple[str, float]]:
        s = self.score_regions(image, [box])[0]
        idx = np.argsort(-s)[:k]
        return [(self.names[i], float(s[i])) for i in idx]

    def name_boxes(self, image, boxes: Sequence[Sequence[float]],
                   topk: int = 5) -> List[List[Tuple[str, float]]]:
        mat = self.score_regions(image, boxes)
        out = []
        for row in mat:
            idx = np.argsort(-row)[:topk]
            out.append([(self.names[i], float(row[i])) for i in idx])
        return out


class CaptionNamer:
    """生成式命名器：对区域裁剪做图像描述，抽取名词短语。

    生成式方法能造出词表里没有的说法（"一个被雨淋湿的纸箱"），召回高但
    容易幻觉，因此只作为证据源之一，必须配合校验。
    """

    def __init__(self, model_id: str = "Salesforce/blip-image-captioning-base",
                 device: str = "auto", precision: str = "fp32"):
        self.model_id = model_id
        self.device = device
        self.precision = precision
        self._loaded = False

    def _pick_device(self):
        import torch
        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load(self):
        if self._loaded:
            return
        from transformers import BlipForConditionalGeneration, BlipProcessor
        import torch
        self.processor = BlipProcessor.from_pretrained(self.model_id)
        dev = self._pick_device()
        dtype = torch.float16 if self.precision == "fp16" and str(dev).startswith("cuda") else torch.float32
        self.model = BlipForConditionalGeneration.from_pretrained(
            self.model_id).to(device=dev, dtype=dtype).eval()
        self._loaded = True

    def caption(self, image) -> str:
        self._load()
        import torch
        inp = self.processor(images=image, return_tensors="pt").to(self._pick_device())
        inp["pixel_values"] = inp["pixel_values"].to(self.model.dtype)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=30)
        return self.processor.decode(out[0], skip_special_tokens=True)

    def caption_boxes(self, image, boxes: Sequence[Sequence[float]]) -> List[str]:
        W, H = image.size
        caps = []
        for b in boxes:
            x1, y1, x2, y2 = [max(0, int(v)) for v in b]
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                caps.append("")
                continue
            caps.append(self.caption(image.crop((x1, y1, x2, y2)).convert("RGB")))
        return caps


class ContextPrior:
    """上下文先验：先看懂整张图，再缩小候选词表。

    直觉：如果整图被描述为"办公室里的桌子"，那么词表里的"消防栓"就几乎
    不可能出现。用场景描述把词表从 200+ 压到 20 左右，既能提升稀有类召回
    （噪声变少），又能降低误检。这一步是方案里"像人一样先看全局"的体现。
    """

    # 场景 -> 典型物体 的粗粒度常识表（避免依赖外部 LLM，保证离线可跑）
    SCENE_HINTS: Dict[str, List[str]] = {
        "office": ["laptop", "monitor", "keyboard", "computer mouse", "chair",
                   "desk", "cup", "mug", "pen", "paper", "printer", "router",
                   "cell phone", "headphone", "notebook", "book"],
        "classroom": ["chair", "desk", "whiteboard", "projector", "lectern",
                      "book", "pen", "laptop", "backpack", "person"],
        "kitchen": ["cup", "mug", "plate", "bowl", "spoon", "fork", "knife",
                    "refrigerator", "microwave", "oven", "sink", "bottle",
                    "induction cooker", "rice cooker", "electric kettle"],
        "bedroom": ["bed", "pillow", "blanket", "wardrobe", "lamp", "curtain",
                    "mirror", "clothes", "shoe", "backpack"],
        "street": ["car", "truck", "bus", "bicycle", "motorcycle", "person",
                   "traffic light", "traffic sign", "bench", "tree", "road",
                   "street light", "building", "sidewalk", "pole"],
        "laboratory": ["oscilloscope", "multimeter", "circuit board",
                       "soldering iron", "breadboard", "power supply",
                       "lab coat", "goggles", "glove", "computer", "cable"],
        "outdoor": ["tree", "flower", "grass", "plant", "building", "fence",
                    "bench", "bicycle", "person", "road"],
        "dormitory": ["bed", "desk", "chair", "laptop", "cup", "backpack",
                      "clothes", "towel", "trash can", "air conditioner"],
    }

    def __init__(self, names: Sequence[str], captioner: Optional[CaptionNamer] = None):
        self.names = list(names)
        self.captioner = captioner

    def _match_scene(self, caption: str) -> Optional[str]:
        c = caption.lower()
        for scene, objs in self.SCENE_HINTS.items():
            if scene in c:
                return scene
        # 用物体词反推场景
        best, best_hits = None, 0
        for scene, objs in self.SCENE_HINTS.items():
            hits = sum(1 for o in objs if o in c)
            if hits > best_hits:
                best, best_hits = scene, hits
        return best if best_hits >= 1 else None

    def narrow(self, image, keep_ratio: float = 0.5) -> Tuple[List[str], str]:
        """返回 (缩小后的词表, 依据说明)。"""
        if self.captioner is None:
            self.captioner = CaptionNamer()
        cap = self.captioner.caption(image)
        scene = self._match_scene(cap)
        if scene is None:
            n = max(10, int(len(self.names) * keep_ratio))
            return self.names[:n], f"caption='{cap}' | 未识别场景，退化为原词表前缀"
        hints = set(self.SCENE_HINTS[scene])
        subset = [n for n in self.names if n in hints]
        # 保留高频核心词，避免过窄
        core_keep = [n for n in self.names if n in set(lex.CORE)][:30]
        merged = lex.merge(subset, core_keep)
        return merged, f"caption='{cap}' | scene={scene} | 词表 {len(self.names)}->{len(merged)}"
