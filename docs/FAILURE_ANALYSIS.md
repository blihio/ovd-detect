# 失败案例分析（issue #11）

> 负责人：superikun89562（定位与评测线）
> 分析对象：`results/full/result.json`（本组融合方案，`--no-caption`，正式测试集 100 张 / 136 GT）
> 工具：`tools/failure_analysis.py`（五类归因 + 自动出图）

---

## 1. 归因方法

对每张图先按分数从高到低把预测框与同类别 GT 做贪心匹配（IoU ≥ 0.5 记为命中），
再对剩余的预测框与 GT 分类：

| 类型 | 判定规则 | 反映的问题 |
|---|---|---|
| 小目标漏检 | GT 面积 < 图像面积 1%，且无同类别预测命中 | 提议/检测器在小目标上的分辨率不足 |
| 漏检 | 其余无预测命中的 GT | 召回不足 |
| 类别混淆 | 预测框与某 GT 的 IoU ≥ 0.5，但标签不同 | 命名源区分度不足 |
| 重复框 | 同一 GT 被同类别预测多次命中 | NMS/融合去重不彻底 |
| 背景误检 | 预测框没有匹配任何 GT | 误检/置信度未校准 |

> 这套归因比 mAP 更严格：mAP 允许「按分数排序后前几个命中就有高分」，
> 而归因要求每个 GT 都有一个**明确命中**的预测。因此下面的「召回 0.199」
> 低于 mAP 0.536 是正常的，两者口径不同，报告里分开讲。
>
> **⚠️ GT 来源**：正式测试集为 Grounding DINO 预标 + 阈值过滤的半自动标注
> （`docs/DATA_STATUS.md`），与融合方案里的检测器源同源，因此 G-DINO 系的
> 漏检会被低估；下列统计应理解为「在该 GT 口径下」，不代表真实场景的绝对水平。

## 2. 总体统计（正式测试集）

| 指标 | 数值 |
|---|---|
| 图片 | 100 张 |
| GT 框 | 136 |
| 预测框 | 196 |
| 命中（TP） | 27 |
| 归因口径召回 | 0.199 |
| 预测中命中比例 | 0.138 |

| 错误类型 | 数量 | 占错误比例 |
|---|---:|---:|
| 背景误检 | 167 | 60.1% |
| 漏检 | 101 | 36.3% |
| 小目标漏检 | 8 | 2.9% |
| 重复框 | 1 | 0.4% |
| 类别混淆 | 1 | 0.4% |

> 结论先行：**误检（60.1%）远多于漏检（39.2%）**。这和临时 LVIS 子集上的结论
> （误检 46.5% / 漏检 53.2%）正好相反——正式测试集的图片更大、目标更清晰，
> 定位不再是主要瓶颈，而**命名置信度未校准**成了第一问题，正好对应 issue #6/#8。

## 3. 典型失败一：背景误检——命名置信度饱和（占 60%）

![背景误检案例](../results/failure/case01_0002_cup.jpg)

- 现象：一张只有杯子的桌面图，模型输出 12 个框，11 个是背景误检，分数还都很高。
- 原因链：
  1. `LexiconNamer.score_regions()` 返回 `cosine × logit_scale`（数量级 10~100），
     不是概率；
  2. `pipeline` 用「第一名与第二名的差值」做 sigmoid，差值稍大就饱和到 ≈1.0；
  3. `fuse_regions` 的 noisy-OR 再加一致性增益，最终分数普遍 ≈1.0；
  4. `reject_unknown(threshold=0.85)` 因此完全失效，孤证也被当作正常输出。
- 改进方向（issue #6/#8）：分源温度缩放 / 等渗回归校准，或直接对 CLIP 相似度做
  类内 softmax，让「像不像」变成可比较的概率。

## 4. 典型失败二：漏检——小目标与遮挡（占 36.3%）

![漏检案例](../results/failure/case05_0087_tripod.jpg)

- 现象：三脚架、白板等细长/大件目标的 GT 存在，但融合结果只给出 0~1 个框。
- 数据侧：正式测试集目标普遍较大，**小目标只占 GT 的 6%**（8/136），
  所以这次漏检主要不是「小」，而是**遮挡、截断与极端长宽比**；
- 方法侧：三脚架这类细长物体，SAM 掩码的外接框与 GT 框 IoU 天然偏低；
  选择性搜索又偏向紧凑区域，两者都难覆盖。
- 改进方向：提高输入分辨率、SAM 点网格加密（16→32）、对细长目标做旋转框/膨胀框后处理。

## 5. 典型失败三：类别混淆——近邻类的语义重叠

![类别混淆案例](../results/failure/case03_0050_headphone.jpg)

- 现象：GT 是 headphone，模型给出 backpack / book 等相近大件类别。
- 原因：CLIP 的区域特征对「耳机线缆」这类细部不敏感；词表里 15 个类别的文本嵌入
  在 CLIP 空间中距离较近（headphone / book / backpack 都是「桌面上的小物件」），
  检索时容易被大面积的背景区域带偏。
- 改进方向：区域裁剪时保留少量上下文（`pad=0.05` 可调大）、多模板取最大
  （"a photo of a {}" / "a close-up photo of a {}"）、以及层级词表约束（issue #16）。

## 6. 失败案例清单（可直接进 PPT）

| # | 图片 | 主要问题 | 文件 |
|---|---|---|---|
| 1 | 0002_cup | 背景误检 12 | `results/failure/case01_0002_cup.jpg` |
| 2 | 0022_chair | 背景误检 9 | `results/failure/case02_0022_chair.jpg` |
| 3 | 0050_headphone | 背景误检 8 / 类别混淆 | `results/failure/case03_0050_headphone.jpg` |
| 4 | 0057_traffic_light | 背景误检 8 | `results/failure/case04_0057_traffic_light.jpg` |
| 5 | 0087_tripod | 背景误检 7 / 漏检 2 | `results/failure/case05_0087_tripod.jpg` |
| 6 | 0016_chair | 背景误检 6 | `results/failure/case06_0016_chair.jpg` |
| 7 | 0039_bicycle | 背景误检 7 | `results/failure/case07_0039_bicycle.jpg` |
| 8 | 0004_cup | 背景误检 5 | `results/failure/case08_0004_cup.jpg` |
| 9 | 0062_traffic_light | 背景误检 5 / 小目标漏检 | `results/failure/case09_0062_traffic_light.jpg` |
| 10 | 0006_cup | 背景误检 4 | `results/failure/case10_0006_cup.jpg` |

> 说明：案例图只用于课堂汇报，图片版权遵循原图（Flickr/网络）许可，不公开再分发。

## 7. 复现

```powershell
python run_eval.py --data data\testset\annotations.json --mode full --no-caption `
    --device cuda --half --max-side 1024 --out results\full
python tools\failure_analysis.py --result results\full\result.json `
    --data data\testset\annotations.json --out results\failure --top 10
```

## 8. 与验收标准对照（issue #11）

- [x] 失败案例 ≥ 3 类，每类有图有解释（背景误检 / 漏检 / 类别混淆）
- [x] 失败案例可复现（一条命令重新生成）
- [x] 中文标签正常显示（`ovd/visualize.py` 用微软雅黑；图中 GT/预测标签为英文类名）
- [x] 四联对比图见 `results/vis/compare.jpg`（`tools/make_compare.py` 生成）