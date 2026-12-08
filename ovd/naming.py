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

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import lexicon as lex


def match_phrases(text: str, candidates: Sequence[str]) -> List[str]:
    """按连续词元匹配类别，优先保留更具体的短语。"""
    tokens = re.findall(r"[^\W_]+", text.casefold())
    matches = []
    for candidate in candidates:
        phrase = re.findall(r"[^\W_]+", candidate.casefold())
        if not phrase:
            continue
        last = phrase[-1]
        endings = {last, last + "s", last + "es"}
        if len(last) > 1 and last.endswith("y") and last[-2] not in "aeiou":
            endings.add(last[:-1] + "ies")
        for start in range(len(tokens) - len(phrase) + 1):
            end = start + len(phrase) - 1
            if tokens[start:end] == phrase[:-1] and tokens[end] in endings:
                matches.append((-len(phrase), start, candidate))
                break
    return [name for _, _, name in sorted(matches)]


class LexiconNamer:
    """词表检索命名器。

    用 CLIP 把「区域裁剪」和「词表里每个名字」映射到同一空间，余弦相似度
    即"这个区域有多像 X"。无需任何训练，天生支持任意新增类别。
    """

    def __init__(self, names: Optional[Sequence[str]] = None,
                 model_id: str = "openai/clip-vit-base-patch32",
                 device: str = "auto", prompt_template: str = "a photo of a {}"):
        from .models import resolve
        self.names = list(names) if names else lex.full_lexicon()
        self.model_id = resolve("clip", model_id)
        self.device = device
        self.template = prompt_template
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
        device = self._pick_device()
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = CLIPModel.from_pretrained(self.model_id).to(device=device, dtype=dtype).eval()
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
                e = getattr(e, "pooler_output", e)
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
            for i in range(0, len(crops), 16):
                batch = crops[i:i + 16]
                inp = self.processor(images=batch, return_tensors="pt")
                inp = {k: v.to(dev) for k, v in inp.items()}
                inp["pixel_values"] = inp["pixel_values"].to(self.model.dtype)
                f = self.model.get_image_features(**inp)
                f = getattr(f, "pooler_output", f)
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
                   topk: int = 5, candidates: Optional[Sequence[str]] = None
                   ) -> List[List[Tuple[str, float]]]:
        mat = self.score_regions(image, boxes)
        names = self.names
        if candidates is not None:
            allowed = set(candidates)
            indices = [i for i, name in enumerate(names) if name in allowed]
            mat = mat[:, indices]
            names = [names[i] for i in indices]
        out = []
        for row in mat:
            idx = np.argsort(-row)[:topk]
            out.append([(names[i], float(row[i])) for i in idx])
        return out


class CaptionNamer:
    """生成式命名器：对区域裁剪做图像描述，抽取名词短语。

    生成式方法能造出词表里没有的说法（"一个被雨淋湿的纸箱"），召回高但
    容易幻觉，因此只作为证据源之一，必须配合校验。
    """

    def __init__(self, model_id: str = "Salesforce/blip-image-captioning-base",
                 device: str = "auto", batch_size: int = 4):
        if batch_size < 1:
            raise ValueError("batch_size 必须为正整数")
        from .models import resolve
        self.model_id = resolve("blip", model_id)
        self.device = device
        self.batch_size = batch_size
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
        from transformers import BlipForConditionalGeneration, BlipProcessor
        device = self._pick_device()
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.processor = BlipProcessor.from_pretrained(self.model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(self.model_id)
        self.model.to(device=device, dtype=dtype).eval()
        self._loaded = True

    def caption(self, image) -> str:
        return self._caption_images([image])[0]

    def _caption_images(self, images) -> List[str]:
        self._load()
        import torch
        captions = []
        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = images[start:start + self.batch_size]
                inp = self.processor(images=batch, return_tensors="pt")
                pixels = inp.pixel_values.to(device=self._pick_device(), dtype=self.model.dtype)
                out = self.model.generate(pixel_values=pixels, max_new_tokens=30)
                captions.extend(self.processor.batch_decode(out, skip_special_tokens=True))
        return captions

    def caption_boxes(self, image, boxes: Sequence[Sequence[float]]) -> List[str]:
        W, H = image.size
        caps = [""] * len(boxes)
        crops, indices = [], []
        for idx, b in enumerate(boxes):
            x1, y1, x2, y2 = [max(0, int(v)) for v in b]
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crops.append(image.crop((x1, y1, x2, y2)).convert("RGB"))
            indices.append(idx)
        if crops:
            for idx, caption in zip(indices, self._caption_images(crops)):
                caps[idx] = caption
        return caps


class ContextPrior:
    """上下文先验：先看懂整张图，再缩小候选词表。

    用整图描述缩小区域检索的候选范围。场景不明确时保留原词表，
    场景明确时保留通用类别与整图描述明确提及的类别。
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
        "library": ["book", "notebook", "shelf", "chair", "desk", "laptop"],
        "workshop": ["drill", "screwdriver", "wrench", "3d printer", "goggles",
                     "circuit board", "soldering iron", "fire extinguisher"],
        "corridor": ["door", "staircase", "bulletin board", "fire exit sign",
                     "fire extinguisher", "smoke detector", "vending machine"],
        "delivery area": ["parcel locker", "cabinet", "door", "pallet", "truck"],
        "playground": ["child", "bicycle", "fence", "grass", "bench", "backpack"],
        "park": ["tree", "flower", "bench", "bicycle", "bird", "dog", "drone"],
        "airport": ["airplane", "suitcase", "signboard", "gate", "conveyor belt"],
        "canteen": ["table", "cup", "plate", "bowl", "food", "drink", "trash can"],
        "photo studio": ["camera", "tripod", "gimbal", "lamp", "curtain", "projector"],
        "warehouse": ["forklift", "pallet", "shelf", "conveyor belt", "robot arm",
                      "fire extinguisher", "cabinet"],
    }

    def __init__(self, names: Sequence[str], captioner: Optional[CaptionNamer] = None):
        self.names = list(names)
        self.captioner = captioner

    def _match_scene(self, caption: str) -> Optional[str]:
        explicit = match_phrases(caption, list(self.SCENE_HINTS))
        if explicit:
            return explicit[0]
        object_names = lex.merge(*self.SCENE_HINTS.values())
        objects = set(match_phrases(caption, object_names))
        hits = {scene: len(objects.intersection(hints))
                for scene, hints in self.SCENE_HINTS.items()}
        highest = max(hits.values())
        leaders = [scene for scene, count in hits.items() if count == highest]
        return leaders[0] if highest and len(leaders) == 1 else None

    def narrow(self, image) -> Tuple[List[str], str]:
        """返回 (缩小后的词表, 依据说明)。"""
        if self.captioner is None:
            # 没有 caption 模型时不要偷偷去下载 BLIP：直接跳过先验，
            # 让 --no-caption 的消融实验真正只改变「是否有生成式证据」。
            return self.names, "无 caption 模型，跳过场景先验"
        cap = self.captioner.caption(image)
        scene = self._match_scene(cap)
        if scene is None:
            return self.names, f"caption='{cap}' | 场景不明确，保留原词表"
        keep = set(lex.CORE).union(self.SCENE_HINTS[scene], match_phrases(cap, self.names))
        subset = [name for name in self.names if name in keep] or self.names
        return subset, f"caption='{cap}' | scene={scene} | 词表 {len(self.names)}->{len(subset)}"
