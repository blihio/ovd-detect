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
        half: bool = False,
        proposal_source: str = "gdino",
        caption_batch_size: int = 4,
        caption_limit: Optional[int] = None,
        detector_short_side: Optional[int] = None,
        preprocess: bool = False,
        fusion_strategy: str = "noisy_or",
        agreement_bonus: float = 0.15,
        calibration_path: Optional[str] = None,
        naming_confidence: str = "margin",
        save_evidence: bool = False,
        disabled_sources: Sequence[str] = (),
    ):
        if mode not in MODES:
            raise ValueError(f"mode 必须是 {MODES} 之一")
        if caption_limit is not None and caption_limit < 1:
            raise ValueError("caption_limit 必须为正整数")
        self.mode = mode
        self.detector_name = "yolo" if mode == "closed" else detector
        self.device = device
        self.half = half
        self.proposal_source = proposal_source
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
        self.use_prior = use_prior
        self.use_caption = use_caption
        self.use_canon = use_canon
        self.use_attr_gate = use_attr_gate
        self.attr_threshold = attr_threshold
        self.caption_batch_size = caption_batch_size
        self.caption_limit = caption_limit
        self.detector_short_side = detector_short_side
        self.preprocess = preprocess
        self.lexicon_names = lexicon_names
        self._det = None
        self._generic = None
        self._proposal_gen = None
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
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold, half=self.half,
                max_side=self.detector_short_side)
        return self._det

    def _generic_detector(self):
        """复用无状态后端，给会修改类别配置的 YOLO 后端保留独立实例。"""
        if self.detector_name in ("gdino", "owlv2"):
            return self._detector()
        if self._generic is None:
            from .detectors import build_detector
            self._generic = build_detector(
                self.detector_name, device=self.device,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold, half=self.half,
                max_side=self.detector_short_side)
        return self._generic

    def _proposals(self):
        """类无关提议源（issue #5 接入的可替换组件）。"""
        if self._proposal_gen is None:
            if self.proposal_source == "gdino":
                from .proposals import GdinoGenericProposals
                self._proposal_gen = GdinoGenericProposals(
                    device=self.device, shared_detector=self._generic_detector(),
                    box_threshold=min(0.25, self.box_threshold),
                    text_threshold=min(0.25, self.text_threshold))
            else:
                from .proposals import build_proposals
                self._proposal_gen = build_proposals(self.proposal_source,
                                                     device=self.device,
                                                     max_boxes=300)
        return self._proposal_gen

    def _namer_obj(self, names: Sequence[str]):
        """缓存基础词表嵌入，场景候选在检索排序前筛选。"""
        if self._namer is None:
            from .naming import LexiconNamer
            self._namer = LexiconNamer(names, device=self.device)
            self._namer_names = list(names)
        elif list(names) != self._namer_names:
            self._namer.names = list(names)
            self._namer._text_emb = None
            self._namer_names = list(names)
        return self._namer

    def _captioner_obj(self):
        if self._captioner is None:
            from .naming import CaptionNamer
            self._captioner = CaptionNamer(device=self.device, batch_size=self.caption_batch_size)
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
        if self.preprocess:
            from .preprocess import preprocess_image

            t = time.time()
            image, operations = preprocess_image(image)
            timings["preprocess"] = time.time() - t
            info["preprocess"] = operations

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
        from . import lexicon as lex
        base_names = list(self.lexicon_names) if self.lexicon_names else lex.full_lexicon()
        names = base_names
        if self.mode == "full" and self.use_prior:
            t = time.time()
            from .naming import ContextPrior
            if self._prior is None:
                self._prior = ContextPrior(base_names, self._captioner_obj())
            names, prior_reason = self._prior.narrow(image)
            timings["context_prior"] = time.time() - t
            info["context_prior"] = prior_reason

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
        # Generic proposal names describe a location, not a concrete category.
        sources["detector"] = [d for d in det_dets
                               if d.label.strip().lower() not in {"object", "thing", "item"}]

        # ---------- 模式 3/4：类无关提议 ----------
        if self.mode in ("proposal", "full"):
            t = time.time()
            proposal_boxes = self._proposals().generate(image)
            timings["proposal"] = time.time() - t
            info["num_proposals"] = len(proposal_boxes)
            info["proposal_source"] = self.proposal_source

            # 提议框 = 检测器框 + 类无关框，统一去重
            all_boxes = [d.box for d in det_dets] + list(proposal_boxes)
            all_boxes = self._dedup_boxes(all_boxes, 0.55)

            # 词表检索命名
            t = time.time()
            namer = self._namer_obj(base_names)
            logits = namer.score_regions(image, all_boxes)
            # Keep #20's cached full-vocabulary embeddings and candidate mask.
            allowed = set(names)
            indices = [i for i, name in enumerate(base_names) if name in allowed]
            active_names = [base_names[i] for i in indices]
            logits = logits[:, indices]
            from .calibration import TemperatureScaler, margin_confidence
            if self.calibration_path:
                scaler = TemperatureScaler.load(
                    self.calibration_path, names=active_names, model_id=namer.model_id,
                    prompt_template=namer.template)
            else:
                scaler = TemperatureScaler()
            if len(active_names) >= 2:
                confidences = (scaler.predict_proba(logits).max(axis=1)
                               if self.naming_confidence == "softmax" else margin_confidence(logits))
            elif len(active_names) == 1:
                # Preserve the original one-class margin fallback.
                confidences = np.full(len(logits), 1.0 if self.naming_confidence == "softmax"
                                      else 1.0 / (1.0 + np.exp(-1.0)))
            else:
                confidences = np.zeros(len(logits))
            named = [[(active_names[j], float(row[j])) for j in np.argsort(-row)[:5]]
                     for row in logits]
            timings["lexicon"] = time.time() - t

            lex_dets: List[Detection] = []
            for box, cands, confidence in zip(all_boxes, named, confidences):
                if not cands:
                    continue
                lex_dets.append(Detection(box=list(box), score=float(confidence),
                                          label=cands[0][0], source="lexicon",
                                          meta={"topk": cands}))
            sources["lexicon"] = lex_dets

            # 生成式命名（可选）
            if self.mode == "full" and self.use_caption:
                t = time.time()
                caption_boxes = all_boxes
                if self.caption_limit is not None:
                    box_scores = {}
                    for detection in det_dets:
                        box = tuple(detection.box)
                        box_scores[box] = max(detection.score, box_scores.get(box, 0.0))
                    caption_boxes = sorted(all_boxes, key=lambda box: box_scores.get(tuple(box), 0.0),
                                           reverse=True)[:self.caption_limit]
                caps = self._captioner_obj().caption_boxes(image, caption_boxes)
                cap_dets = self._captions_to_dets(caption_boxes, caps, base_names)
                timings["caption"] = time.time() - t
                info["num_caption_hits"] = len(cap_dets)
                info["region_captions"] = [{"box": box, "caption": cap}
                                           for box, cap in zip(caption_boxes, caps) if cap]
                if cap_dets:
                    sources["caption"] = cap_dets

            t = time.time()
            if self.save_evidence:
                info["evidence"] = {
                    "sources": {s: [{"box": d.xyxy(), "score": float(d.score),
                                      "label": d.label, "source": s, "meta": d.meta}
                                     for d in values] for s, values in sources.items()},
                    "lexicon": {"names": active_names, "boxes": all_boxes,
                                "logits": logits.tolist(), "model_id": namer.model_id,
                                "prompt_template": namer.template}}
            fused = fuse_regions(
                [d for source, values in sources.items() if source not in self.disabled_sources
                 for d in values],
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
        from .naming import match_phrases

        out: List[Detection] = []
        for box, cap in zip(boxes, caps):
            hits = match_phrases(cap, names)
            if hits:
                out.append(Detection(box=list(box), score=score, label=hits[0],
                                     source="caption", meta={"caption": cap}))
        return out


def run_once(image_path: str, prompt: str, mode: str = "full", **kwargs):
    """单图推理的便捷函数，供 demo / 调试使用。"""
    from PIL import Image
    pipe = OVDPipeline(mode=mode, **kwargs)
    image = Image.open(image_path).convert("RGB")
    return pipe.run(image, prompt)
