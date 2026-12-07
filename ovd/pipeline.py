# -*- coding: utf-8 -*-
"""端到端流水线：提示词 -> 检测 -> 命名 -> 融合 -> 结构化输出

四种运行模式，正好构成汇报里的对比矩阵：

  closed    闭集 YOLOv8            —— 反例：换类别就失效
  baseline  开放词表检测器直接推理   —— 现有模型的零样本上限
  proposal  类无关提议 + 词表命名   —— 不依赖检测器词表
  full      四源融合 + 上下文先验 + 拒识  —— 本组方案

用法：
    from ovd import OVDPipeline
    pipe = OVDPipeline(mode="full")
    results, info = pipe.run(image, "找出红色的杯子和蓝色的书")
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .fusion import (Detection, class_agnostic_nms, fuse_regions, nms,
                     reject_unknown)
from .prompt_parser import Query, parse

MODES = ("closed", "baseline", "proposal", "full")


class OVDPipeline:
    """开放词表检测流水线。"""

    def __init__(
        self,
        mode: str = "full",
        detector: str = "gdino",
        device: str = "auto",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        lexicon_names: Optional[Sequence[str]] = None,
        use_prior: bool = True,
        use_caption: bool = True,
        reject_threshold: float = 0.85,
        min_votes: int = 1,
        use_canon: bool = False,
        use_attr_gate: bool = False,
        attr_threshold: float = 0.50,
        fusion_strategy: str = "noisy_or",
        agreement_bonus: float = 0.15,
        calibration_path: Optional[str] = None,
        naming_confidence: str = "margin",
        save_evidence: bool = False,
        disabled_sources: Sequence[str] = (),
        detector_model: Optional[str] = None,
        clip_model: str = "openai/clip-vit-base-patch32",
        caption_model: str = "Salesforce/blip-image-captioning-base",
        precision: str = "fp32",
        detector_max_side: Optional[int] = None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode 必须是 {MODES} 之一")
        self.mode = mode
        self.detector_name = "yolo" if mode == "closed" else detector
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.reject_threshold = reject_threshold
        self.min_votes = min_votes
        if fusion_strategy not in ("noisy_or", "max", "weighted_mean"):
            raise ValueError("invalid fusion strategy")
        if naming_confidence not in ("margin", "softmax"):
            raise ValueError("naming_confidence must be margin or softmax")
        if calibration_path and naming_confidence != "softmax":
            raise ValueError("temperature calibration requires softmax confidence")
        self.fusion_strategy = fusion_strategy
        self.agreement_bonus = agreement_bonus
        self.calibration_path = calibration_path
        self.naming_confidence = naming_confidence
        self.save_evidence = save_evidence
        self.disabled_sources = set(disabled_sources)
        self.detector_model = detector_model
        self.clip_model = clip_model
        self.caption_model = caption_model
        self.precision = precision
        self.detector_max_side = detector_max_side
        self.use_prior = use_prior
        self.use_caption = use_caption
        self.use_canon = use_canon
        self.use_attr_gate = use_attr_gate
        self.attr_threshold = attr_threshold
        self.lexicon_names = lexicon_names
        self._det = None
        self._generic = None
        self._namer = None
        self._namer_names = None
        self._captioner = None
        self._prior = None
        self._attr = None
        self.last_info: Dict = {}

    # ------------------------------------------------------------ 惰性加载
    def _detector(self):
        if self._det is None:
            from .detectors import build_detector
            self._det = build_detector(
                self.detector_name, device=self.device,
                model_id=self.detector_model, max_side=self.detector_max_side,
                precision=self.precision,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold)
        return self._det

    def _generic_detector(self):
        """类无关提议用的检测器实例。

        必须缓存：早期版本在这里每张图都 build 一次，导致权重被反复加载，
        120 张图会慢到无法接受。
        """
        if self._generic is None:
            self._generic = self._detector()
        return self._generic

    def _namer_obj(self, names: Sequence[str]):
        """命名器按词表缓存。

        上下文先验会按图缩小词表，因此这里必须检测词表是否变化；
        变化时更新 names 并让文本嵌入重新计算，否则会一直沿用第一张图的词表。
        """
        if self._namer is None:
            from .naming import LexiconNamer
            self._namer = LexiconNamer(names, device=self.device, model_id=self.clip_model,
                                       precision=self.precision)
            self._namer_names = list(names)
        elif list(names) != self._namer_names:
            self._namer.names = list(names)
            self._namer._text_emb = None
            self._namer_names = list(names)
        return self._namer

    def _captioner_obj(self):
        if self._captioner is None:
            from .naming import CaptionNamer
            self._captioner = CaptionNamer(device=self.device, model_id=self.caption_model,
                                           precision=self.precision)
        return self._captioner

    def _attr_obj(self):
        if self._attr is None:
            from .attributes import AttributeVerifier
            self._attr = AttributeVerifier(device=self.device,
                                           threshold=self.attr_threshold)
        return self._attr

    def _postprocess(self, dets, image=None, query=None):
        """统一后处理：同义词归并（#16）与属性门控（#15）。

        属性门控只在"单一目标且带属性"时启用——多目标时无法可靠地把
        每个候选框对应到具体目标，硬匹配反而会误杀。
        """
        if self.use_canon and dets:
            from .hierarchy import canonicalize_dets
            dets = canonicalize_dets(dets, re_nms=True)

        if (self.use_attr_gate and image is not None and query is not None
                and len(query.targets) == 1 and query.targets[0].attrs):
            dets = self._attr_obj().filter(image, dets, query.targets[0])

        return dets

    # ------------------------------------------------------------ 主流程
    def run(self, image, prompt: str) -> Tuple[List[Detection], Dict]:
        t0 = time.time()
        query = parse(prompt)
        info: Dict = {"prompt": prompt, "mode": self.mode,
                      "parsed": [t.__dict__ for t in query.targets]}
        timings: Dict[str, float] = {}

        # ---------- 模式 1：闭集（反例） ----------
        if self.mode == "closed":
            t = time.time()
            dets = self._detector().detect(image, query)
            timings["detect"] = time.time() - t
            dets = nms(dets, 0.5)
            dets = self._postprocess(dets, image, query)
            info["timings"] = timings
            info["total"] = time.time() - t0
            self.last_info = info
            return dets, info

        # ---------- 词表（可能被上下文先验缩小） ----------
        import os
        from . import lexicon as lex
        base_names = list(self.lexicon_names) if self.lexicon_names else lex.full_lexicon()
        names = base_names
        if self.mode == "full" and self.use_prior and self.use_caption:
            t = time.time()
            from .naming import ContextPrior
            if self._prior is None:
                self._prior = ContextPrior(base_names, self._captioner_obj()
                                           if self.use_caption else None)
            names, prior_reason = self._prior.narrow(image)
            timings["context_prior"] = time.time() - t
            info["context_prior"] = prior_reason
        elif self.mode == "full" and self.use_prior:
            info["context_prior"] = "disabled: caption model is disabled"

        sources: Dict[str, List[Detection]] = {}

        # ---------- 模式 2：检测器直接推理 ----------
        t = time.time()
        det_dets = self._detector().detect(image, query)
        timings["detect"] = time.time() - t
        if self.mode == "baseline":
            dets = nms(det_dets, 0.5)
            dets = self._postprocess(dets, image, query)
            info["timings"] = timings
            info["total"] = time.time() - t0
            self.last_info = info
            return dets, info
        # A generic proposal label supplies a location, not a category name.
        # Keep its box below, but do not let the word "object" win a naming vote.
        sources["detector"] = [d for d in det_dets
                               if d.label.strip().lower() not in {"object", "thing", "item"}]

        # ---------- 模式 3/4：类无关提议 ----------
        if self.mode in ("proposal", "full"):
            t = time.time()
            generic = self._generic_detector()
            generic_query = parse("检测图中的所有目标")
            proposals = generic.detect(image, generic_query)
            timings["proposal"] = time.time() - t
            info["num_proposals"] = len(proposals)

            # 提议框 = 检测器框 + 类无关框，统一去重
            all_boxes = [d.box for d in det_dets] + [p.box for p in proposals]
            all_boxes = self._dedup_boxes(all_boxes, 0.55)

            # 词表检索命名
            t = time.time()
            namer = self._namer_obj(names)
            logits = namer.score_regions(image, all_boxes)
            from .calibration import TemperatureScaler, margin_confidence
            scaler = (TemperatureScaler.load(
                self.calibration_path, names=names, model_id=namer.model_id,
                prompt_template=namer.template) if self.calibration_path else TemperatureScaler())
            confidences = (scaler.predict_proba(logits).max(axis=1)
                           if self.naming_confidence == "softmax" else margin_confidence(logits))
            named = [[(names[j], float(row[j])) for j in np.argsort(-row)[:5]]
                     for row in logits]
            timings["lexicon"] = time.time() - t

            lex_dets: List[Detection] = []
            for box, cands, p in zip(all_boxes, named, confidences):
                if not cands:
                    continue
                lex_dets.append(Detection(box=list(box), score=float(p),
                                          label=cands[0][0], source="lexicon",
                                          meta={"topk": cands}))
            sources["lexicon"] = lex_dets

            # 生成式命名（可选）
            if self.mode == "full" and self.use_caption:
                t = time.time()
                caps = self._captioner_obj().caption_boxes(image, all_boxes)
                cap_dets = self._captions_to_dets(all_boxes, caps, names)
                timings["caption"] = time.time() - t
                info["num_caption_hits"] = len(cap_dets)
                if cap_dets:
                    sources["caption"] = cap_dets

            t = time.time()
            if self.save_evidence:
                info["evidence"] = {
                    "sources": {s: [{"box": d.xyxy(), "score": float(d.score),
                                      "label": d.label, "source": s, "meta": d.meta}
                                     for d in values] for s, values in sources.items()},
                    "lexicon": {"names": names, "boxes": all_boxes,
                                "logits": logits.tolist(), "model_id": namer.model_id,
                                "prompt_template": namer.template}}
            fused = fuse_regions(
                [d for s, v in sources.items() if s not in self.disabled_sources for d in v],
                iou_thr=0.55, agreement_bonus=self.agreement_bonus,
                min_votes_for_named=self.min_votes,
                strategy=self.fusion_strategy,
                source_weights={"detector": 1.0, "lexicon": 0.9, "caption": 0.8})
            timings["fuse"] = time.time() - t

            fused = class_agnostic_nms(fused, 0.65)
            fused = reject_unknown(fused, self.reject_threshold, self.min_votes)
            fused = self._postprocess(fused, image, query)

            info["timings"] = timings
            info["total"] = time.time() - t0
            info["num_sources"] = {k: len(v) for k, v in sources.items()}
            self.last_info = info
            return fused, info

        # ---------- 模式 4 的退化分支 ----------
        info["timings"] = timings
        info["total"] = time.time() - t0
        self.last_info = info
        out = nms(sources.get("detector", []), 0.5)
        return self._postprocess(out, image, query), info

    # ------------------------------------------------------------ 辅助
    @staticmethod
    def _dedup_boxes(boxes: Sequence[Sequence[float]], thr: float = 0.55) -> List[List[float]]:
        from .fusion import iou
        keep: List[List[float]] = []
        for b in boxes:
            b = [float(v) for v in b]
            if all(iou(b, k) < thr for k in keep):
                keep.append(b)
        return keep

    @staticmethod
    def _captions_to_dets(boxes, caps, names, score: float = 0.62) -> List[Detection]:
        """把区域描述里的名词短语对齐到词表名字，生成 caption 证据源。"""
        name_set = {n.lower(): n for n in names}
        out: List[Detection] = []
        for box, cap in zip(boxes, caps):
            if not cap:
                continue
            c = cap.lower()
            hits = [orig for low, orig in name_set.items() if low in c]
            if not hits:
                continue
            # 取最长的命中词，避免 "cup" 命中 "cupboard"
            best = max(hits, key=len)
            out.append(Detection(box=list(box), score=score, label=best,
                                 source="caption", meta={"caption": cap}))
        return out


def run_once(image_path: str, prompt: str, mode: str = "full", **kwargs):
    """单图推理的便捷函数，供 demo / 调试使用。"""
    from PIL import Image
    pipe = OVDPipeline(mode=mode, **kwargs)
    image = Image.open(image_path).convert("RGB")
    return pipe.run(image, prompt)
