---
title: [P2][D] 可视化与失败案例分析
labels: ["P2", "module:D"]
assignee: D
estimate: 2h
---

## 目标
产出汇报用的对比图和失败案例图。这一页往往比成功案例更加分。

## 任务清单
- [ ] 用 `ovd/visualize.py` 生成同一张图在 4 种模式下的并排对比
- [ ] 挑 10 张错得最离谱的图，按原因归类：类名歧义 / 小目标漏检 / 中文未登录词 / 重复框
- [ ] 每类选 1 张做放大标注图
- [ ] 写一段失败原因分析（放 `docs/FAILURE_ANALYSIS.md`）

## 验收标准
- [ ] `results/vis/` 有至少 6 张对比图
- [ ] 失败案例分 3 类以上，每类有图有解释
- [ ] 图里的中文标签正常显示（`visualize.py` 会找微软雅黑，找不到要手动指定）

## 参考命令
```powershell
python run_eval.py --data data\testset\annotations.json --mode full --limit 10 --out results\vis --save-vis
```
