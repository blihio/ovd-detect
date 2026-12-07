# -*- coding: utf-8 -*-
"""开放词表目标检测（OVD）工具箱

模块划分对应汇报里的四段式架构：
    prompt_parser  提示词解析   —— 自由文本 -> 结构化查询
    detectors      类无关/词表检测 —— 定位
    naming         多源命名     —— 词表检索 / 生成式 / 上下文先验
    fusion         融合与拒识   —— noisy-OR + 一致性投票 + unknown
    metrics        评测         —— VOC-AP, mAP_rare
    pipeline       端到端编排
"""
from .fusion import Detection
from .pipeline import OVDPipeline, run_once
from .prompt_parser import parse

__all__ = ["Detection", "OVDPipeline", "run_once", "parse"]
__version__ = "0.1.0"