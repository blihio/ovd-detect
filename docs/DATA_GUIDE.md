# 数据采集与标注指南

> 目标：两天内凑出 **100–120 张「任意场景 + 含生僻类别」** 的测试图，并完成标注。
> 不必现拍，从网上找图 + 裁剪完全可行，但要注意下面几条，否则数据会失真、结果不可信。

---

## 1. 先说合规（很重要，报告里要写一句）

- **仅用于课程作业**，不公开再分发、不商用。
- 优先用**免费许可**图源：Unsplash、Pexels、Pixabay（多为 CC0 类许可）、
  Wikimedia Commons（注意逐图确认许可）。
- 从搜索引擎抓的图，**记录来源链接**，在报告里注明「图片来源于公开网络，
  仅用于学术演示」。不要把它们打包上传到公开仓库（`.gitignore` 已排除 `data/`）。
- 涉及人脸的图片，避免特写，或做模糊处理。

---

## 2. 图源与检索词

| 用途 | 建议来源 | 检索方式 |
|---|---|---|
| 常见场景（教室/宿舍/街道） | Unsplash、Pexels、Pixabay | 搜 `classroom` `dormitory` `campus street` |
| 生僻物体（关键！） | Bing 图片、百度图片、Wikimedia | 搜 `示波器` `消防栓` `快递柜` `空调外机` |
| 退化场景（暗光/雨雾） | 上述来源 + `low light` `rainy street` `blurry photo` | 给 D 的鲁棒性消融用 |

**十个推荐生僻类别**（正是「模型可能没见过」的类别，也是分数差异的来源）：

```
oscilloscope        示波器
fire hydrant        消防栓
parcel locker       快递柜
air conditioner     空调外机
drone               无人机
projector           投影仪
whiteboard          白板
tripod              三脚架
fire extinguisher   灭火器
soldering iron      电烙铁
```

---

## 3. 采集原则（决定你们的分数是否可信）

**要做的：**

- ✅ **真实场景照**：物体处在杂乱环境里，有背景、有其他物体
- ✅ **多样**：不同光照（白天/夜晚/室内）、不同角度、不同尺度（远/近）、部分遮挡
- ✅ 每个类别 5–15 张，总量 100–120 张
- ✅ 同一张图里可以有多个类别（更真实，也更能考验检测器）

**不要做的：**

- ❌ **白底商品图**（电商图）。这类图背景干净、物体居中、无遮挡，
  会让所有方法的分数虚高，而且完全不体现「任意场景」。
  如果必须用，报告里要说明，并单独统计。
- ❌ 全部来自同一个网站/同一组相似图片（会造成数据泄漏式的高分）
- ❌ 把物体裁得只剩它自己、占满整个画面——那就测不出定位能力了

**裁剪的正确姿势**：从大图里裁出一块**仍有上下文**的区域（比如裁出书桌一角，
里面有杯子和书），而不是把杯子单独抠出来贴到白底上。

---

## 4. 处理流程

### 4.1 批量整理（统一尺寸 / 去重 / 转格式）

网上下的图格式杂（webp、png、带 EXIF 旋转、尺寸不一），先跑一遍：

```powershell
python tools\prepare_images.py --src data\raw\downloads --dst data\raw\images --max-side 1280
```

它会：
- 修正 EXIF 方向
- 转成 RGB JPEG
- 长边缩到 1280（CPU 跑模型更快）
- 按感知哈希去重（防止同一张图重复）
- 重命名为 `0001.jpg` 递增
- 打印统计：处理/跳过/去重各多少

### 4.2 标注

1. 打开 <https://www.makesense.ai>（免费、免登录、数据不上传）
2. 拖入 `data/raw/images` 全部图片
3. 建标签，**必须用英文**，且与 `ovd/lexicon.py` 里的名字一致
   （`cup` / `book` / `laptop` / `oscilloscope` …），否则评测时对不上
4. 画矩形框 → 选标签，一图约 15 秒
5. 导出 **COCO JSON** 到 `data/raw/labels.json`

### 4.3 转成本项目格式

```powershell
python tools\convert_coco.py --coco data\raw\labels.json `
    --images data\raw\images --out data\testset --copy `
    --rare oscilloscope,"fire hydrant","parcel locker",drone,projector
```

`--rare` 里的类别会进入 `mAP_rare` 统计——**这是汇报里最有说服力的指标**，
因为「模型没见过的类别」正是任务要解决的问题。

---

## 5. 数据自检清单

跑评测前逐条确认：

- [ ] `data/testset/annotations.json` 里 `categories` 数量 = 你们标注的类别数
- [ ] `mAP_rare` 相关类别至少 5 个，且每个有不少于 5 个标注框
- [ ] 没有白底商品图（或已单独标注说明）
- [ ] 图片总数 ≥ 100，类别数 ≥ 15
- [ ] 随机抽 5 张打开可视化，确认框和标签对得上：

```powershell
python run_eval.py --data data\testset\annotations.json --mode full --limit 5 --out results\_check --save-vis
```

打开 `results/_check/vis/` 看图。**框歪了先修标注，别急着跑实验。**

---

## 6. 时间预算（4 人）

| 环节 | 耗时 | 谁 |
|---|---|---|
| 找图 100–120 张 | 40 分钟 | 全员分摊，各 30 张 |
| 批量整理 | 2 分钟 | B |
| 标注 | 30 分钟 | 全员分摊 |
| 转换 + 自检 | 10 分钟 | B |

总计约 **1.5 小时**，比现拍快得多。