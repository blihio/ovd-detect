---
title: [P1][GPU] 词表检索命名与置信度校准
labels: ["P1", "module:C", "gpu"]
assignee: C
estimate: 4h
---

> **运行环境**：本任务需要 GPU。
> `device='cuda'`，建议开启 fp16，图像长边 1024。
> 若 `torch.cuda.is_available()` 为 False，先完成 issue #01 的 GPU 分支。

## 目标
让「用 CLIP 给任意区域查名字」可信、可校准。

## 现状
`LexiconNamer` 已实现区域裁剪 → CLIP 编码 → 与词表文本嵌入算相似度 → top-k。
置信度目前用 top1/top2 的 margin 过 sigmoid，属经验做法。

## 任务清单
- [ ] 实现更严谨的校准：温度缩放 / 分位数归一化 / 等渗回归（三选一）
- [ ] 对比校准前后的 mAP 与 unknown 判别质量，画 reliability diagram
- [ ] 词表规模实验：100 / 182 / 500 类，观察精度与噪声的权衡
- [ ] 同义词问题：cup / mug / tumbler 互相压制 → 同义词合并或层级约束

## 验收标准
- [ ] 校准前后对比数字
- [ ] 词表规模曲线或表格
- [ ] 同义词改进方案 + 效果

## 个人创新点（写进你的报告）
检索式命名的置信度校准，以及词表规模—精度权衡的量化分析。
