---
title: [P0][基建] 环境搭建、权重下载与仓库初始化
labels: ["P0", "infra"]
assignee: A
estimate: 0.5h
---

## 目标
让每个人在自己的电脑上能跑通单图推理，确认整条链路可用。

## 任务清单
- [ ] 克隆仓库并安装依赖 `pip install -r requirements.txt`
- [ ] 配置镜像：`pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`
- [ ] 配置 HuggingFace 镜像：`$env:HF_ENDPOINT="https://hf-mirror.com"`（每个新窗口都要设）
- [ ] 跑通逻辑自检 `python tests/smoke.py`，看到「全部纯逻辑自测通过」
- [ ] 下载并跑通 Grounding DINO tiny（约 700MB）
- [ ] 把耗时填到下方「实测记录」

## 验收标准
- [ ] 四人各自的环境都能跑出 `OK`
- [ ] 已知本机 GPU 为 MX450 / 2GB、torch 为 CPU 版，确认走 CPU 小模型路线

## 参考命令
```powershell
cd ovd-detect
python tests\smoke.py
$env:HF_ENDPOINT="https://hf-mirror.com"
python -c "from PIL import Image; from ovd import OVDPipeline; import numpy as np; img=Image.fromarray((np.random.rand(480,640,3)*255).astype('uint8')); p=OVDPipeline(mode='baseline'); r,i=p.run(img,'检测图中的猫'); print('OK', len(r), i['timings'])"
```

## 实测记录
| 机器 | torch | 单图耗时 | 备注 |
|---|---|---|---|
| A |  |  |  |
| B |  |  |  |
| C |  |  |  |
| D |  |  |  |
