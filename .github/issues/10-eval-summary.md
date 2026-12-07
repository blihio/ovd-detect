---
title: [P2][CPU] 批量评测编排与结果汇总
labels: ["P2", "experiment", "cpu"]
assignee: A
estimate: 2h
---

> **运行环境**：本任务**不需要 GPU**，普通笔记本即可完成。
> 不要在本机跑模型推理，交给 B/C/D。

## 目标
把所有实验串起来，产出可直接粘进 PPT 的表格。

## 任务清单
- [ ] 写 `tools/run_all.py`：一条命令按序跑全部配置
- [ ] 各配置独立目录，自动汇总到 `results_table.md`
- [ ] 加耗时统计与失败重试
- [ ] 收集 B/C/D 回传的 `result.json`，统一汇总

## 验收标准
- [ ] `python tools\run_all.py` 能无人值守跑完（在 GPU 机上执行）
- [ ] `results_table.md` 含全部方法 × 全部指标
- [ ] 与各人单独跑出的数字一致

## 说明
本任务本身不需要 GPU，但**实际执行要在 B/C/D 的机器上**。
你负责写脚本 + 收结果 + 核对数字。
