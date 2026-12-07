# 临时评测集：LVIS 长尾子集（130 张）

> **状态更新（2026-12-08）**：issue #2 的正式测试集已经交付
> （`data/testset/`，100 张 / 136 框 / 15 类，含 drone、parcel locker、
> oscilloscope、fire extinguisher 四个稀有类），**本文档与其中的数字仅作为
> 方法学备份与对照**；正文/报告中的正式数字全部来自正式测试集，
> 旧结果保留在 `results/lvis_*` 目录。

---

## 1. 为什么先自建一套

issue #3（基线）、#5（提议召回）、#11（失败分析）都依赖 `data/testset/annotations.json`，
而 #2 还没交付。为了不阻塞定位与评测线，同时保证**标注是真实人工标注**（而不是用
模型自己标了再自己评），这里从 LVIS v1 中选择长尾类别子集：

- 标注来自 LVIS 官方人工标注，不是模型输出，因此评测没有「自证」问题；
- LVIS 的类别天然是长尾分布，`wrench / screwdriver / projector / ladder / microphone …`
  **都不在 COCO 80 类里**，正好复现「闭集检测器换类别即失效」；
- 图像是 COCO val2017 原图，场景真实、有背景、有遮挡，符合 `docs/DATA_GUIDE.md`
  对「不要白底商品图」的要求。

## 2. 数据来源与许可

| 项目 | 说明 |
|---|---|
| 标注 | LVIS v1 `lvis_v1_val.json`（<https://www.lvisdataset.org/>），CC BY 4.0 |
| 图像 | COCO val2017（`http://images.cocodataset.org/val2017/`），逐图遵循 Flickr 原许可 |
| 用途 | 仅课程作业，不公开再分发；`data/` 已被 `.gitignore` 排除 |

## 3. 构建方式（可复现）

```powershell
# 1) 下载 LVIS 标注（64MB）
python tools\fetch_file.py --no-proxy `
    --url https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip `
    --out data\raw\lvis\lvis_v1_val.json.zip
Expand-Archive data\raw\lvis\lvis_v1_val.json.zip -DestinationPath data\raw\lvis

# 2) 按类别轮转挑图 + 下载 + 生成标注
python tools\build_lvis_testset.py `
    --lvis data\raw\lvis\lvis_v1_val.json `
    --out data\testset --max-images 130 --per-class 12 --max-cats-per-img 12
```

挑选规则（`tools/build_lvis_testset.py::select_images`）：

1. 每个类别按固定顺序轮转取图，保证**每个类都有配额**，不被高频类挤占；
2. 单图最多 12 个目标类别，避免场景过于杂乱导致「标注不全」的假漏检；
3. 图片长边缩放到 1024（COCO 原图多为 640，实际不缩放），标注框同步缩放；
4. 类别名统一映射到 `ovd/lexicon.py` 的写法（如 `laptop_computer → laptop`）。

## 4. 数据统计

- 图片：**130 张**；标注框：**239 个**；类别：**16 个**；其中稀有类 **9 个 / 157 框**
- 分辨率：299×640 ~ 640×640（COCO 原图，未放大）

| 类别 | 框数 | 是否计入 mAP_rare | 说明 |
|---|---:|---|---|
| wrench 扳手 | 60 | ✅ | 不在 COCO 80 类 |
| cup 杯子 | 26 | — | COCO 常见类，用于 mAP_common 对照 |
| speaker 音箱 | 24 | ✅ | 不在 COCO 80 类 |
| screwdriver 螺丝刀 | 20 | ✅ | 不在 COCO 80 类 |
| microwave 微波炉 | 15 | — | COCO 类 |
| toaster 烤面包机 | 15 | — | COCO 类 |
| chair 椅子 | 14 | — | COCO 类 |
| printer 打印机 | 12 | ✅ | COCO 只有「printer」以外的办公设备语义，实际不在 80 类 |
| projector 投影仪 | 12 | ✅ | 不在 COCO 80 类 |
| microphone 麦克风 | 10 | ✅ | 不在 COCO 80 类 |
| wall socket 墙壁插座 | 9 | ✅ | 不在 COCO 80 类 |
| camera 相机 | 9 | ✅ | 不在 COCO 80 类（COCO 无 camera 类） |
| remote control 遥控器 | 5 | — | COCO 类 |
| laptop 笔记本 | 5 | — | COCO 类 |
| book 书 | 2 | — | COCO 类 |
| ladder 梯子 | 1 | ✅ | 不在 COCO 80 类 |

> 稀有类共 9 个、157 个框，满足 issue #2 验收标准里「mAP_rare 覆盖类别 ≥ 5，
> 每类标注框 ≥ 5」中的类别数要求；`ladder` 只有 1 框，统计时会在报告里注明。

## 5. 已知局限（写报告时要讲）

1. **不是校园场景**：LVIS 图像来自 Flickr，以室内/街景为主，与课程要求的
   「教室/实验室/宿舍/食堂」不完全一致；
2. **类别覆盖不同**：正式测试集要求的 10 个生僻类中，本子集覆盖
   `screwdriver / printer / projector / microphone`（麦克风近似），
   不含 `示波器 / 快递柜 / 空调外机 / 灭火器 / 电烙铁`；
   其中 `drone`、`tripod`、`whiteboard` 在 LVIS val 中标注过少或为 0，未纳入；
3. **LVIS 标注非穷尽**：部分图像对某些类别标了 `not_exhaustive_category_ids`，
   可能存在漏标，导致「假漏检」，因此报告中的 mAP 只做**方法间横向比较**，
   不作为绝对性能结论；
4. 图像分辨率偏低（640），对小目标检测不公平，但这对所有方法一致。

## 6. 换成正式测试集

```powershell
python run_eval.py --data data\testset\annotations.json --mode baseline --detector gdino `
    --device cuda --half --max-side 1024 --out results\baseline_gdino
```

只要 `annotations.json` 保持 `ovd/dataset.py` 的格式（`images` / `annotations` /
`categories`，框为 xyxy），所有脚本无需改动。