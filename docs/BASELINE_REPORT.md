# 基线复现与耗时标定（issue #3）

> 负责人：superikun89562（定位与评测线）
> 运行环境：Windows 11 + RTX 3060 Laptop 6GB，torch 2.6.0+cu124，fp16（autocast）
> 数据：**issue #2 正式测试集**（100 张 / 136 框 / 15 类，其中 4 类标记为 rare）
> 口径：`docs/EVAL_PROTOCOL.md`——**所有方法统一分数阈值 0.30**、IoU 0.5、同一份标注
> 指标版本：已按 #19（`d140a36`）修正为**图内匹配**后重跑

---

## 1. 实验协议

| 项目 | 设置 |
|---|---|
| 数据 | `data/testset/annotations.json`（组长交付的 v1 正式测试集） |
| 类别 | cup, bicycle, chair, laptop, headphone, backpack, book, traffic light, whiteboard, drone, tripod, projector, parcel locker, oscilloscope, fire extinguisher |
| rare 类 | drone / parcel locker / oscilloscope / fire extinguisher（由标注里的 `rare` 字段指定） |
| 评价 | mAP@0.5（VOC 全点插值，`ovd/metrics.py`，图内匹配版），分 `mAP_common` 与 `mAP_rare` |
| 提示词 | 把 15 个类别名拼成「检测图中的 A、B、C…」；闭集模型无法改类别 |
| **分数阈值** | **全部方法 0.30**（EVAL_PROTOCOL 第 1 节） |
| 输入 | 长边缩放到 1024，GT 框同步缩放 |
| 硬件 | RTX 3060 Laptop 6GB，fp16 = `torch.autocast`（不是 `model.half()`，见 §5） |

> **⚠️ 标注方式必须披露**：按 `docs/DATA_STATUS.md`，GT 由 Grounding DINO 预标 +
> 置信度过滤生成（半自动标注）。这意味着 **G-DINO 的分数会偏乐观**（预标模型与评测
> 模型同源），OWLv2 / 闭集 YOLO 不受同源影响。因此跨模型比较要看相对趋势，
> 不要把 G-DINO 的绝对值当作「开放词表方法的真实上限」。

复现：

```powershell
pwsh -File scripts\run_baselines.ps1
```

## 2. 主结果（统一阈值 0.30）

| 方法 | mAP@0.5 | mAP_common | mAP_rare | 单图延迟(s) |
|---|---:|---:|---:|---:|
| YOLOv8s（闭集，反例） | 0.1925 | 0.2625 | **0.0000** | 0.041 |
| Grounding DINO tiny | 0.4116 | 0.4708 | 0.2489 | 0.343 |
| OWLv2-base | 0.4743 | **0.5656** | 0.2233 | 0.483 |
| 本组方案（融合，`--no-caption`） | **0.5363** | 0.5678 | **0.4495** | 1.324 |

> 上一版表格里 OWLv2 用了 0.10、其他方法用 0.30，违反 EVAL_PROTOCOL 的「同一阈值」；
> 本版**全部统一到 0.30**。另外，上一版的 mAP 是旧指标（跨图误匹配）算出来的，
> 已按 #19 的修复重跑；两处修正后数字整体下降，这是预期内的。

## 3. 结果分析

### 3.1 闭集模型：不是「什么都看不见」，而是「类别表外的完全失效」

YOLOv8s 的 `mAP_rare = 0.000`，但 `mAP_common = 0.2625`——它在 COCO 见过的类别上
仍然能检出（cup / chair / laptop / bicycle 等），只是 drone、parcel locker、
oscilloscope、fire extinguisher 这 4 个稀有类**根本不在它的输出空间里**。

这个结论比「闭集全部归零」更扎实：
> 闭集模型在见过的类上仍有能力，但在稀有类上完全失效——这正好证明开放词表的必要性。

### 3.2 两个开放词表基线的差异

- G-DINO：`mAP_rare = 0.2489`，但注意它的 GT 来自 G-DINO 预标，分数偏乐观；
- OWLv2：`mAP = 0.4743`、`mAP_common = 0.5656` 均高于 G-DINO，但 `mAP_rare`
  只有 0.2233——它对 4 个稀有类的覆盖不如 G-DINO，说明「文本塔概念覆盖」与
  「区域-文本对齐质量」是两件事。

### 3.3 本组融合方案

`full`（`--no-caption`，0.30 阈值）取得 **mAP 0.5363、mAP_rare 0.4495**，两项都是
四个配置里最高；代价是延迟 1.32s（提议 + CLIP 命名，框越多越慢）。
这与设计预期一致：收益集中在稀有类，common 类与 OWLv2 基本持平。

> 若把 caption 源打开（需要 BLIP，约 1GB 权重，本次未下载），预期还能补一部分
> 低频类别；这部分留给负责命名与融合的 C（issue #7/#8）在后续版本验证。

## 4. 与上一版数字的差异说明（为什么重跑后全面下降）

| 方法 | 上一版 | 本版 | 差异来源 |
|---|---:|---:|---|
| G-DINO | 0.4691 | 0.4116 | 指标修复（跨图误匹配被消除） |
| OWLv2 | 0.5830（阈值 0.10） | 0.4743（阈值 0.30） | 指标修复 + 阈值统一 |
| 融合 | 0.5744 | 0.5363 | 指标修复 |

这是 #19 修复后应有的结果：旧实现把各图框拍平匹配，坐标空间重叠的不同图片会
互相命中，AP 虚高；修复只保留图内匹配。**报告与 PPT 里请使用本版数字。**

## 5. 复现踩坑记录（写给组内）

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
8. **首次 CUDA 推理有 10~40s 预热**（kernel JIT / 显存分配），
   算单图耗时时必须排除首图——`run_eval.py` 已单独报告 `first_image_s`。

## 6. 与临时数据（LVIS 子集）的对照

正式测试集交付前，用 LVIS 长尾子集（130 张 / 239 框 / 16 类）跑过一版，
结论方向一致（闭集 rare=0、开放词表能补稀有类）；旧结果保留在 `results/lvis_*`，
数据说明见 `docs/TESTSET_LVIS.md`。**注意那批数字同样是旧指标算的，只作方法学对照。**

## 7. 验收对照（issue #3）

- [x] 先跑 3 张测时，记录单图耗时
- [x] `results/closed`、`baseline_gdino`、`baseline_owlv2` 各有 `result.json`
- [x] 闭集在自建类别上接近 0（`mAP_rare = 0.000`）
- [x] 有 GPU 单图耗时数字（0.343s / 0.483s / 1.324s，均值与 p50 接近）
- [x] 阈值统一为 0.30（EVAL_PROTOCOL 合规）
- [x] 指标按 #19 修复后重跑
- [x] `results_table.md` 汇总