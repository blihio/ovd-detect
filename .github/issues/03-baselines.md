---
title: [P0][GPU] 基线复现与耗时标定
labels: ["P0", "experiment", "gpu"]
assignee: B
estimate: 1h
---

> **运行环境**：本任务需要 GPU。
> `device='cuda'`，建议开启 fp16，图像长边 1024。
> 若 `torch.cuda.is_available()` 为 False，先完成 issue #01 的 GPU 分支。

## 目标
跑出三组基线数字，并标定 GPU 上的单图耗时，决定后续实验规模。

## 任务清单
- [ ] 先跑 3 张测时：`--limit 3`
- [ ] 记录单图耗时；**GPU 上应在 0.3s 以内**，若 > 1s 说明没走 CUDA
- [ ] 闭集反例：`--mode closed --detector yolo`
- [ ] `--mode baseline --detector gdino`
- [ ] `--mode baseline --detector owlv2`
- [ ] 汇总：`python tools\make_table.py results\*`

## 验收标准
- [ ] `results/closed`、`baseline_gdino`、`baseline_owlv2` 各有 `result.json`
- [ ] 闭集在自建类别上接近 0（汇报最有力的一页）
- [ ] 有 GPU 单图耗时数字，回帖告知全员

## 参考命令
```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
python run_eval.py --data data\testset\annotations.json --mode closed --detector yolo --out results\closed
python run_eval.py --data data\testset\annotations.json --mode baseline --detector gdino --out results\baseline_gdino
python run_eval.py --data data\testset\annotations.json --mode baseline --detector owlv2 --out results\baseline_owlv2
```

## 回帖要求
把 `results_table.md` 贴在 issue 里，A 负责汇总进 PPT。
