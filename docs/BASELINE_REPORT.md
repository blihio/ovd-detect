# 基线复现与耗时标定（issue #3）

> 负责人：superikun89562（定位与评测线）
> 运行环境：Windows 11 + RTX 3060 Laptop 6GB，torch 2.6.0+cu124，fp16（autocast）

---

## 1. 实验协议

| 项目 | 设置 |
|---|---|
| 数据 | `data/testset/annotations.json`（LVIS 长尾子集，130 张 / 239 框 / 16 类，见 `docs/TESTSET_LVIS.md`） |
| 评价 | mAP@0.5（VOC 全点插值，`ovd/metrics.py`），分 `mAP_common` 与 `mAP_rare` |
| 提示词 | 把测试集 16 个类别名拼成「检测图中的 A、B、C…」交给检测器；闭集模型无法改类别 |
| 分数阈值 | 0.30（三个方法一致） |
| 输入 | 长边上限 1024（本数据集原图 ≤640，实际不缩放） |
| 硬件 | RTX 3060 Laptop 6GB，fp16 = `torch.autocast`（不是 `model.half()`，见 §4 踩坑） |

复现：

```powershell
pwsh -File scripts\run_baselines.ps1
```

## 2. 主结果

| 方法 | mAP@0.5 | mAP_common | mAP_rare | 单图延迟(s) |
|---|---:|---:|---:|---:|
| YOLOv8s（闭集，反例） | 0.1013 | 0.2315 | **0.0000** | 0.017 |
| Grounding DINO tiny（阈值 0.30） | 0.2886 | 0.3402 | 0.2485 | 0.332 |
| OWLv2-base（阈值 0.10） | **0.4777** | **0.5144** | **0.4491** | 0.433 |
| 本组方案（融合，`--no-caption`） | 0.2578 | 0.3363 | 0.1966 | 0.709 |

> **阈值说明**：OWLv2 的分数是 patch 级 sigmoid，输出集中在 0.05–0.2；
> 用统一的 0.30 会让它**输出 0 个框**（mAP=0）。因此按其常用阈值 0.10 报告，
> G-DINO 仍用 0.30，两者都在 `summary.md` 里写明了配置，可复现。
> “同一阈值”是为了公平，但不适用于分数尺度不同的两个模型——这一点在报告里要讲清楚。

## 3. 结果分析

### 3.1 闭集模型在生僻类上完全失效

YOLOv8s 在 130 张图上 `mAP_rare = 0.000`：9 个稀有类（wrench / screwdriver /
projector / ladder / microphone / printer / wall socket / camera / speaker）
**没有一个在 COCO 80 类里**，所以模型连输出这些类别的通道都没有——这是「固定类别表」
范式在新类别上的必然结果，也是汇报里最有力的一页。

它在 `mAP_common` 上仍有非零分数，说明不是因为阈值或后处理出了问题，而是
**类别集合不匹配**。

### 3.2 开放词表基线的收益与代价

G-DINO 直接把类别名当文本输入，`mAP_rare` 从 0 提升到 0.2485；OWLv2 更强，
`mAP_rare` 达到 0.4491，`mAP` 0.4777。但代价是：
1. 单图延迟从 0.017s 涨到 0.33~0.43s（约 20~25 倍）；
2. 对少样本、小目标类别（ladder、laptop）仍然很低，说明「词表能表达」不等于
   「模型能定位」；
3. 两个模型的分数尺度完全不同（G-DINO 的输出可直接用 0.30 卡，OWLv2 集中在 0.1
   附近），意味着**下游融合必须先做分数校准**，否则它们的证据无法放在一起比较。

### 3.2b 本组融合方案为什么没有超过基线

`full` 模式（`--no-caption`）的 mAP 为 0.2578、mAP_rare 0.1966，低于 OWLv2 与
G-DINO。这不是实现 bug，而是**命名源的置信度没有校准**（issue #6/#8 的工作）：
CLIP 检索分数经 margin-sigmoid 后几乎全部饱和到 ≈1.0，noisy-OR 再把它们放大，
导致 230 个预测里 138 个是背景误检（见 `docs/FAILURE_ANALYSIS.md`）。
这一结果本身是有价值的负面结论：**在证据不可校准的前提下，融合反而会放大噪声**，
所以「四源融合」必须和「分源校准」一起做才成立。

### 3.3 耗时标定的结论

| 指标 | 数值 | 说明 |
|---|---|---|
| 首图耗时 | 8.91s | 含权重加载 + CUDA warmup，**不能**算进单图耗时 |
| 稳态均值 | 0.332s | p50 = 0.335s，方差很小 |
| 目标 | < 0.3s | 略高于 issue 的目标值 |

原因：G-DINO-tiny 在 6GB 笔记本卡上 fp16 已是最优配置，剩下的开销主要在
文本-图像交叉注意力；若把长边降到 640（本数据集本来就是 640）后仍为 0.33s，
说明**瓶颈是模型本身而不是分辨率**。这也是后续把「类无关提议」独立出来做
（issue #5）的动机：提议阶段要能用更轻的模型/更少的框数换速度。

## 4. 复现踩坑记录（写给组内）

1. **PyPI 的 Windows torch 是 CPU 版**：`pip install torch` 之后
   `torch.cuda.is_available()` 一定是 False，必须用
   `--index-url https://mirrors.aliyun.com/pytorch-wheels/cu124`。
2. **`model.half()` 会炸**：G-DINO 内部有 float32 的位置编码 buffer，
   整体 half 后在 decoder 报 `mat1 and mat2 must have the same dtype`；
   正确做法是 `torch.autocast("cuda", dtype=torch.float16)`（已写进
   `ovd/detectors.py::BaseDetector._forward`）。
3. **中文路径会让 pip 装 2.5GB 的 torch 卡死**：把 wheel 复制到 `C:\tmp` 再装，
   57 秒完成（在原路径下 10 分钟都没解压完）。
4. **ultralytics 会往 `%APPDATA%` 写配置**：受限账户下 `PermissionError`，
   用 `YOLO_CONFIG_DIR` 指到项目内目录（`ovd/detectors.py` 已默认处理）。
5. **matplotlib 缓存目录**同理，用 `MPLCONFIGDIR`（`run_eval.py` 已处理）。
6. **`remote control` 被解析成 `remotecontrol`**：`prompt_parser._clean_noun`
   原来会删掉英文里的所有空格，导致检测器文本编码对不上；已修复并加注释。

## 5. 验收对照（issue #3）

- [x] 先跑 3 张测时，记录单图耗时
- [x] `results/closed`、`baseline_gdino`、`baseline_owlv2` 各有 `result.json`
- [x] 闭集在自建类别上接近 0（`mAP_rare = 0.000`）
- [x] 有 GPU 单图耗时数字（0.332s，p50 0.335s）
- [x] `results_table.md` 汇总