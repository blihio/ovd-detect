---
title: [P0][基建] 环境搭建：CPU 与 GPU 两条线
labels: ["P0", "infra"]
assignee: all
estimate: 0.5h
---

## 目标
四人都能跑通自己那部分，且**权重只下载一次、组内共享**。

## A（你，无可用 GPU）
- [ ] `pip install -r requirements.txt`
- [ ] `pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`
- [ ] `python tests/smoke.py` → 看到「全部纯逻辑自测通过」
- [ ] **不要**在本机下载模型权重（2GB 显存放不下，也会拖慢你）

## B / C / D（有 GPU）
- [ ] 确认显卡：`nvidia-smi`
- [ ] 装 CUDA 版 torch：
      `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`
- [ ] 验证：`python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
      必须输出 `True` 和显卡型号
- [ ] `python tests/smoke.py` 通过
- [ ] 下载权重并验证单图推理（见 issue #02 之后的命令）

## 权重分发（重要）
三个人各下一遍 2.3GB 很浪费。约定：
- [ ] 由 **B** 先下齐，把 HuggingFace 缓存目录打包
      （默认 `C:\Users\<用户>\.cache\huggingface`）
- [ ] 传到群文件，其他人解压到同路径
- [ ] 或统一设 `$env:HF_ENDPOINT="https://hf-mirror.com"` 各自下载

## 验收标准
- [ ] A 能跑 `tests/smoke.py`，不需要模型
- [ ] B/C/D 各自 `torch.cuda.is_available()` 为 True
- [ ] 至少一台机器成功跑出单图推理结果
