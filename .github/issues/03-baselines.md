---
title: [P0][实验] 基线复现与单图耗时标定
labels: ["P0", "experiment"]
assignee: A
estimate: 1.5h
---

## 目标
在正式跑本组方案之前，先把三类基线跑出来，既提供对比数字，也用来标定耗时、决定评测规模。

## 任务清单
- [ ] 先跑 3 张测时（`--limit 3`），记录单图耗时
- [ ] 若单图 > 5s，把评测集砍到 60 张，**所有方法统一用同一子集**
- [ ] 跑闭集反例 `--mode closed --detector yolo`
- [ ] 跑 `--mode baseline --detector gdino`
- [ ] 跑 `--mode baseline --detector owlv2`（跑不动可砍，有 gdino 一个基线也能讲）
- [ ] 汇总成表 `python tools/make_table.py results\*`

## 验收标准
- [ ] `results/closed`、`results/baseline_gdino` 各有 `result.json`
- [ ] 闭集基线在自建类别上分数接近 0（这是汇报里最有力的一页）
- [ ] 有明确的「单图耗时」数字，供后面所有实验估时

## 参考命令
```powershell
python run_eval.py --data data\testset\annotations.json --mode baseline --limit 3 --out results\_timeit
python run_eval.py --data data\testset\annotations.json --mode closed --detector yolo --out results\closed
python run_eval.py --data data\testset\annotations.json --mode baseline --detector gdino --out results\baseline_gdino
```

## 备注
`--mode closed` 依赖 ultralytics，装不上就跳过，用 baseline 也能说明闭集问题。
