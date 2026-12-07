# 基线复现与耗时标定（issue #3）

> 负责人：superikun89562（定位与评测线）
> 运行环境：Windows 11 + RTX 3060 Laptop 6GB，torch 2.6.0+cu124，fp16（autocast）
> 数据：**issue #2 正式测试集**（100 张 / 136 框 / 15 类，其中 4 类标记为 rare）

---

## 1. 实验协议

| 项目 | 设置 |
|---|---|
| 数据 | `data/testset/annotations.json`（组长交付的 v1 正式测试集） |
| 类别 | cup, bicycle, chair, laptop, headphone, backpack, book, traffic light, whiteboard, drone, tripod, projector, parcel locker, oscilloscope, fire extinguisher |
| rare 类 | drone / parcel locker / oscilloscope / fire extinguisher（由标注里的 `rare` 字段指定） |
| 评价 | mAP@0.5（VOC 全点插值，`ovd/metrics.py`），分 `mAP_common` 与 `mAP_rare` |
| 提示词 | 把 15 个类别名拼成「检测图中的 A、B、C…」；闭集模型无法改类别 |
| 输入 | 长边缩放到 1024，GT 框同步缩放 |
| 分数阈值 | G-DINO / YOLO 用 0.30；OWLv2 用 0.10（原因见 §2 注） |
| 硬件 | RTX 3060 Laptop 6GB，fp16 = `torch.autocast`（不是 `model.half()`，见 §4） |

复现：

```powershell
pwsh -File scripts\run_baselines.ps1
```

## 2. 主结果

| 方法 | mAP@0.5 | mAP_common | mAP_rare | 单图延迟(s) |
|---|---:|---:|---:|---:|
| YOLOv8s（闭集，反例） | 0.1857 | 0.2532 | **0.0000** | 0.021 |
| Grounding DINO tiny（阈值 0.30） | 0.4691 | 0.4762 | 0.4494 | 0.328 |
| OWLv2-base（阈值 0.10） | **0.5830** | **0.6435** | 0.4165 | 0.459 |
| 本组方案（融合，`--no-caption`） | 0.5744 | 0.5749 | **0.5733** | 0.683 |

> **阈值说明**：OWLv2 的分数是 patch 级 sigmoid，输出集中在 0.05–0.2；
> 统一用 0.30 会让它**输出 0 个框**（实测 mAP=0）。因此按其常用阈值 0.10 报告，
> G-DINO 仍用 0.30，两者配置都写进了各自的 `summary.md`，可复现。
> 「同一阈值」是为了公平，但不适用于分数尺度不同的两个模型——这一点在报告里要讲清楚。

## 3. 结果分析

### 3.1 闭集模型在生僻类上完全失效

YOLOv8s 的 `mAP_rare = 0.000`，而 `mAP_common` 仍有 0.253：drone、parcel locker、
oscilloscope、fire extinguisher 这 4 类**不在 COCO 80 类里**，模型连输出这些类别的
通道都没有——这是「固定类别表」范式在新类别上的必然结果，也是汇报里最有力的一页。

它在 common 类上的非零分数说明：不是阈值或后处理的问题，而是**类别集合不匹配**；
闭集模型还把部分长尾目标错认成了 COCO 里的近邻类（如 backpack / suit case），
这类「自信地认错」在失败分析里进一步讨论。

### 3.2 开放词表基线的收益与代价

G-DINO 直接把类别名当文本输入，`mAP_rare` 从 0 提升到 **0.4494**；OWLv2 更强，
`mAP` 达到 **0.5830**、`mAP_common` 0.6435。代价是：

1. 单图延迟从 0.021s 涨到 0.33~0.46s（约 15~22 倍）；
2. 两个模型的分数尺度完全不同（G-DINO 可用 0.30 卡，OWLv2 集中在 0.1 附近），
   意味着**下游融合必须先做分数校准**，否则两路证据无法放在一起比较。

### 3.3 本组融合方案的取舍

`full` 模式（`--no-caption`）的 mAP 为 0.5744，略低于 OWLv2 的 0.5830，
但 **mAP_rare 达到 0.5733，是三个方法里最高的**（比 G-DINO +0.124、比 OWLv2 +0.157）。
这正是方案设计的预期：四源融合的收益集中在「生僻类别」，代价是 common 类上
被词表检索引入了一些误检、延迟也更高（0.683s）。

> 若把 caption 源打开（需要 BLIP，约 1GB 权重，本次未下载），预期还能补一部分
> 低频类别；这部分留给负责命名与融合的 C（issue #7/#8）在后续版本验证。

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
7. **OWLv2 标签是 `a photo of a xxx` 模板串**：不还原成类别名就会和 GT 对不上，
   mAP 直接是 0；已修复（`OwlV2Detector.detect`）。

## 5. 与临时数据（LVIS 子集）的对照

在正式测试集交付前，本文用 LVIS 长尾子集（130 张 / 239 框 / 16 类）跑过一版，
结论方向一致（闭集 rare=0、OWLv2 > G-DINO、融合的 rare 提升），
数据与脚本见 `docs/TESTSET_LVIS.md`，旧结果保留在 `results/lvis_*`。

## 6. 验收对照（issue #3）

- [x] 先跑 3 张测时，记录单图耗时
- [x] `results/closed`、`baseline_gdino`、`baseline_owlv2` 各有 `result.json`
- [x] 闭集在自建类别上接近 0（`mAP_rare = 0.000`）
- [x] 有 GPU 单图耗时数字（0.328s / 0.459s，p50 与均值接近）
- [x] `results_table.md` 汇总