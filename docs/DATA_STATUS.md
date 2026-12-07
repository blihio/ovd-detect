# 数据与权重状态（12/07 22:20 更新）

> **数据集已就绪，可以直接跑实验。**

---

## 一、数据集（已入库，`git pull` 即可）

```
data/testset/
├── annotations.json      # 100 张 / 15 类 / 136 框
├── images/               # 100 张图（31 MB）
└── preview/              # 带框预览 + 7 页拼版（不入库，可重新生成）
```

| 项 | 值 |
|---|---|
| 图片 | 100 张 |
| 类别 | 15 |
| 标注框 | 136 |
| 图片尺寸 | 长边 1024px |
| 许可 | Wikimedia Commons，自由许可（CC / PD） |
| 自洽校验 | GT 当预测喂回去，mAP = 1.0000 ✅ |

类别分布：

| 类别 | 框数 | 类别 | 框数 |
|---|---|---|---|
| cup | 14 | whiteboard | 9 |
| traffic light | 14 | parcel locker | 7 |
| bicycle | 12 | oscilloscope | 6 |
| chair | 11 | tripod | 6 |
| laptop | 10 | projector | 5 |
| headphone | 10 | fire extinguisher | 5 |
| drone | 9 | | |
| backpack | 9 | | |
| book | 9 | | |

稀有类（进 `mAP_rare`）：`oscilloscope`、`parcel locker`、`drone`、`fire extinguisher`

---

## 二、⚠️ 标注方式必须披露

**GT 由 Grounding DINO 预标 + 阈值过滤生成，属于半自动标注。**

具体流程：

1. 用文件名里的类别名驱动 Grounding DINO（512px 输入）预标
2. 置信度 ≥ 0.30 才保留
3. 每张图最多保留 2 个框（按分数取前 2）
4. 无框的图直接剔除（109 张里剔了 9 张）

**报告里必须写清楚这一点**，例如：

> 测试集标注采用半自动方式：先用 Grounding DINO 以类别名驱动生成候选框，
> 再经置信度阈值过滤与人工抽检修正。该方式降低了标注成本，
> 但预标模型与评测模型同源，可能带来偏乐观的估计。

抽检入口：`data/testset/preview/sheet_*.jpg`（7 张拼版，一页 16 张）。
发现错框就把文件名发出来，用下面命令剔除重建：

```powershell
python tools\finalize_dataset.py --labels data\raw\labels_auto.json `
    --images data\raw\downloads --out data\testset `
    --min-score 0.30 --max-per-image 2 `
    --drop 0003_cup.jpg,0012_drone.jpg `
    --rare oscilloscope,"parcel locker",drone,"fire extinguisher"
```

---

## 三、模型权重

- **本机已有**：`models/grounding-dino-tiny/`（689 MB，8 个文件，未入库）
- **其他机器**：各自下载

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
python -c "from PIL import Image; from ovd import OVDPipeline; import numpy as np; img=Image.fromarray((np.random.rand(480,640,3)*255).astype('uint8')); p=OVDPipeline(mode='baseline'); r,i=p.run(img,'检测图中的猫'); print('OK')"
```

如果 HuggingFace 下不动，用直连脚本（支持断点续传 + 多线程）：

```powershell
python tools\download_model.py --repo IDEA-Research/grounding-dino-tiny --dest models\grounding-dino-tiny
python tools\fetch_weights.py --url "https://hf-mirror.com/IDEA-Research/grounding-dino-tiny/resolve/main/model.safetensors" --dest "models\grounding-dino-tiny\model.safetensors" -n 8
```

> 单线程约 40 分钟，8 线程分块约 8 分钟。

---

## 四、现在各自能跑什么

```powershell
git pull

# 基线（superikun）
python run_eval.py --data data\testset\annotations.json --mode baseline --detector gdino --out results\baseline_gdino

# 本方案（Alex / XXX-W-X）
python run_eval.py --data data\testset\annotations.json --mode full --out results\full

# 全部配置一把跑完
python tools\run_all.py --data data\testset\annotations.json
```

口径以 `docs/EVAL_PROTOCOL.md` 为准：阈值 0.30、IoU 0.5、同一份标注。

---

## 五、原图与重现

原始抓取目录 `data/raw/downloads/`（109 张，文件名即类别），
以及 `data/raw/labels_auto.json`（未过滤的预标结果，203 框）都保留着，
方便调整过滤参数后重建数据集。

重新抓图：

```powershell
python tools\fetch_images.py --per-cat 8 --delay 4
```

> Wikimedia 有速率限制，抓多了会被 429，脚本已内置退避重试。