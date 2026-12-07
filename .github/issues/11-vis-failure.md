---
title: [P2][GPU] 可视化与失败案例分析
labels: ["P2", "module:D", "gpu"]
assignee: D
estimate: 2h
---

> **运行环境**：本任务需要 GPU。
> `device='cuda'`，建议开启 fp16，图像长边 1024。
> 若 `torch.cuda.is_available()` 为 False，先完成 issue #01 的 GPU 分支。

## 目标
产出汇报用的四联对比图和失败案例图。这一页往往比成功案例更服人。

## 任务清单
- [ ] 用 `tools/make_compare.py` 生成「同一张图 × 四种模式」四联图
- [ ] 挑 10 张错得最离谱的图，按原因归类：类名歧义 / 小目标漏检 / 中文未登录 / 重复框
- [ ] 每类选 1 张做放大标注图
- [ ] 写分析到 `docs/FAILURE_ANALYSIS.md`

## 验收标准
- [ ] `results/vis/compare.jpg` 存在，能直接插进 PPT 第 12 页
- [ ] 失败案例 ≥ 3 类，每类有图有解释
- [ ] 中文标签正常显示

## 参考命令
```powershell
python tools\make_compare.py --image data\testset\images\0001.jpg --out results\vis\compare.jpg
python run_eval.py --data data\testset\annotations.json --mode full --limit 10 --out results\vis --save-vis
```
