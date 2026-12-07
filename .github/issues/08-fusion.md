---
title: [P1][GPU] 证据融合与开放集拒识调参
labels: ["P1", "module:C", "gpu"]
assignee: C
estimate: 3h
---

> **运行环境**：本任务需要 GPU。
> `device='cuda'`，建议开启 fp16，图像长边 1024。
> 若 `torch.cuda.is_available()` 为 False，先完成 issue #01 的 GPU 分支。

## 目标
把四源融合调到最优，并给出可辩护的拒识阈值。

## 现状
`fuse_regions` 已实现：区域聚类 → 按名聚合 → noisy-OR → 一致性增益。
源权重为手工设定（detector 1.0 / lexicon 0.9 / caption 0.8）。

## 任务清单
- [ ] 网格搜索 `agreement_bonus`（0.05~0.30）与 `reject_threshold`（0.6~0.95）
- [ ] 画「阈值 — 召回/误检」曲线，选出工作点
- [ ] 融合策略三方对比：取最大 / 加权平均 / noisy-OR
- [ ] 统计 unknown 判定的正确率（该拒的拒了、不该拒的没误拒）

## 验收标准
- [ ] 融合策略对比表
- [ ] 阈值选择有曲线支撑
- [ ] unknown 判定各 3 个正确/错误案例

## 个人创新点（写进你的报告）
多源证据的噪声或融合 + 一致性增益，以及开放集拒识工作点的选择依据。
