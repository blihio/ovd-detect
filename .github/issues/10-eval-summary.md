---
title: [P2][A] 批量评测、消融编排与结果汇总
labels: ["P2", "experiment"]
assignee: A
estimate: 2h
---

## 目标
把所有实验串起来，一次跑完并产出可直接粘进 PPT 的表格。

## 任务清单
- [ ] 写 `tools/run_all.py`：一条命令按顺序跑全部配置（closed / baseline ×2 / proposal / full / 消融 ×3）
- [ ] 每个配置输出独立目录，自动汇总到 `results_table.md`
- [ ] 加入耗时统计与失败重试
- [ ] 把结果表里的「待填」替换成真实数字

## 验收标准
- [ ] `python tools/run_all.py` 能无人值守跑完全部实验
- [ ] `results_table.md` 含全部方法 × 全部指标
- [ ] 与各人单独跑出的数字一致

## 参考命令
```powershell
python tools\make_table.py results\*
```
