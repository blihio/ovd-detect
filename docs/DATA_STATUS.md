# 数据与权重状态（截至 12/07 21:40）

> 这份文件回答一个问题：**现在能跑什么、还缺什么、去哪拿。**

---

## 一、已经有的

### 图片（105 张，34.8 MB）

```
ovd-detect/data/raw/downloads/
```

- 来源：Wikimedia Commons，自由许可（CC / Public Domain）
- 尺寸：长边 1024px 缩略图
- **类别编码在文件名里**：`<序号>_<类别>.jpg`
  - 例：`0001_cup.jpg` → cup，`0003_oscilloscope.png` → oscilloscope
- 类别分布（15 类）：

| 类别 | 张数 | 类别 | 张数 |
|---|---|---|---|
| cup | 8 | projector | 8 |
| laptop | 8 | whiteboard | 8 |
| chair | 8 | tripod | 8 |
| backpack | 8 | fire extinguisher | 5 |
| bicycle | 8 | oscilloscope | 4 |
| headphone | 8 | parcel locker | 3 |
| traffic light | 8 | drone | 1 |
| book | 7 | | |

辅助文件：

```
data/raw/annotation_guide.csv      # 文件名 -> 应标类别，标注时照着打
data/raw/downloads/_manifest_rebuilt.csv
```

获取方式（二选一）：

1. 群里下载 `testset_images.zip`（组长发）
2. 自己跑：`python tools/fetch_images.py --per-cat 8 --delay 4`
   （Wikimedia 有限流，会比较慢）

---

## 二、还没有的

### 1. `annotations.json` —— **没有**

标注还没做。评测脚本没有它跑不起来。

需要人工在 <https://www.makesense.ai> 上画框（105 张，约 25 分钟），
或者用 `tools/auto_label.py` 预标后人工修正（更快，但必须核对）。

完成后：

```powershell
python tools\convert_coco.py --coco data\raw\labels.json `
    --images data\raw\downloads --out data\testset --copy `
    --rare oscilloscope,"parcel locker",drone,"fire extinguisher"
```

产出 `data/testset/annotations.json`。**这是全组的总闸门。**

### 2. 模型权重 —— **没有**

```
C:\Users\Lenovo\.cache\huggingface\
```

只有空的 `hub` 目录，没有任何模型。原因：本机网络访问 HuggingFace 需要走代理，
自动下载失败。

需要各自下载（约 2.3GB）：

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"

# 触发下载：跑一张图即可
python -c "from PIL import Image; from ovd import OVDPipeline; import numpy as np; img=Image.fromarray((np.random.rand(480,640,3)*255).astype('uint8')); p=OVDPipeline(mode='baseline'); r,i=p.run(img,'检测图中的猫'); print('OK')"
```

会依次下载：
- `IDEA-Research/grounding-dino-tiny`（约 700MB）
- `openai/clip-vit-base-patch32`（约 600MB，只在 full/proposal 模式需要）
- `Salesforce/blip-image-captioning-base`（约 1GB，只在 full 模式需要）

**建议由一人下齐后打包 `C:\Users\<你>\.cache\huggingface` 发群**，其他人解压到同路径，
省三份 2.3GB。

---

## 三、现在能做什么（不依赖数据和权重）

| 任务 | 命令 | 说明 |
|---|---|---|
| 代码自检 | `python tests\smoke.py` | 纯逻辑，5 秒 |
| 层级/属性单测 | `python tests\test_hierarchy_attr.py` | 20 项断言 |
| 读评测协议 | `docs\EVAL_PROTOCOL.md` | 统一口径，动手前必读 |
| 写各人模块代码 | 见对应 issue | 不依赖模型就能开发和单测 |
| 准备实验脚本 | `tools\run_all.py` | 数据一到就能一键跑 |

---

## 四、依赖关系

```
图片 ✅ ──→ 人工标注 ⏳ ──→ annotations.json ❌
                                    │
权重 ❌ ────────────────────────────┼──→ 所有实验数字
                                    │
                              #3 #5 #6 #7 #9 #11 #14 #15
```

**两条线都通之前，谁也拿不到真实数字。**
所以现在的优先级：① 标注（组长）② 权重（任一有 GPU 的人先下）。