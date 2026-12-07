# 48 小时执行计划（4 人 / 有 GPU / 要带实验结果）

> 目标：两天后能讲一场「有思路、有系统、有真实数字、有失败分析」的汇报。
> 原则：**先出数字，再补漂亮。** 宁可 100 张图的完整对比表，也不要 8 个跑了一半的实验。

---

## 0. 先说清楚这台机器的真实约束

实测结果：

| 项目 | 实际值 | 影响 |
|---|---|---|
| GPU | NVIDIA MX450，**2048 MiB（2GB）** | 大模型必 OOM，只能跑小模型 |
| torch | `2.15.0+cpu`，`cuda.is_available()=False` | **当前根本用不到 GPU** |
| Python | 3.12.3 | 兼容性良好 |
| 已装 | numpy / opencv / scipy / transformers 4.57.6 | 省一大步 |

**结论：不要花时间去装 CUDA 版 torch。** 2GB 显存跑 Grounding DINO 大图一样会爆，
装了也快不了多少，反而可能折腾掉半天。**直接用 CPU 跑小模型**，评测集只有 120 张，
完全够用。

如果你们其实能借到实验室的机器（≥8GB 显存），那当然更好，把 `--detector owlv2`
和更大的输入分辨率打开即可，代码不用改。

---

## 1. 时间轴总览

| 时段 | 主线 | 负责人 | 交付物 |
|---|---|---|---|
| D1 19:00–21:00 | 环境 + 自检 + 首次下载权重 | A | 能跑通单图推理 |
| D1 21:00–23:00 | 拍摄 + 标注 + 转格式 | B 主导，全员 | `data/testset/annotations.json` |
| D1 23:00–01:00 | 基线数字（closed / gdino / owlv2） | A + B | `results/*/result.json` |
| D2 09:00–12:00 | 融合方案跑通 + 首轮对比 | C + A | `results/full` |
| D2 12:00–14:00 | 消融 + 失败分析 + 可视化 | D + B | 消融表 + 失败案例图 |
| D2 14:00–16:30 | 填 PPT 数字 + 报告分工 | A | PPT 定稿 |
| D2 16:30–18:00 | 试讲 + 挑刺 + 补漏 | 全员 | 讲稿要点 |

**并行原则**：D1 晚上标注和跑基线必须同时进行——标注的人手在标注，另一个人在跑模型，
不要串行等。

---

## 2. 四人分工（按算力分，不按人头均分）

A 的机器 GPU 只有 MX450 / 2GB 且 torch 是 CPU 版，**不要让它跑模型**；
B/C/D 是游戏本，所有推理和调参都在他们那边。

| 成员 | 机器 | 模块 | 两天内具体任务 | 报告差异化章节 |
|---|---|---|---|---|
| **A（你，组长）** | CPU | 数据 / 解析 / 汇总 / 汇报 | 拍板数据规格、标注、提示词解析、收结果做表、PPT、报告整合 | 提示词解析设计与属性约束消融 |
| **B** | GPU | 基线 / 类无关提议 | 跑三组基线、提议召回实验、回传数字 | 经典提议 vs. 深度提议对比 |
| **C** | GPU | 命名与融合（核心） | 词表检索、生成式命名、融合调参、消融 | 四源融合与一致性增益 |
| **D** | GPU | 鲁棒性 / 可视化 | 预处理、四联对比图、失败案例 | 退化图像预处理与鲁棒性 |

**交接约定**（写进群公告，避免来回问）：

1. A 先把 `data/testset/` 打包发群，B/C/D 解压即用，**不要各自重新标注**
2. 每人跑完一个配置，把 `results/<配置名>/result.json` 回传，A 统一汇总
3. 权重由 B 先下齐，打包缓存目录发群，省三份 2.3GB
4. 所有数字用**同一份 `annotations.json`、同一阈值 0.30、同一 IoU 0.5**

> 四人报告必须有实质差异，否则按规则「平分」。差异点就是上面最后一列。

---

## 3. 逐时段操作手册

### 3.1 D1 19:00–21:00 环境（A 主导，30 分钟能完）

```powershell
cd C:\Users\Lenovo\Documents\deepseek-harness\default-workspace\ovd-detect

# 1) 先自检，确认代码逻辑没问题（不下载任何模型，秒级）
python tests\smoke.py
```

看到「全部纯逻辑自测通过 ✅」再往下。若报错，先解决 import 路径问题。

```powershell
# 2) 配镜像（国内必做，否则权重下不动）
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 3) 装缺的包（torch/transformers 已装，通常只差 ultralytics，可先跳过）
pip install -r requirements.txt

# 4) 设 HuggingFace 镜像（每个新开的 PowerShell 窗口都要设一次）
$env:HF_ENDPOINT="https://hf-mirror.com"
```

**首次跑单图，验证权重能下载**（会下 ~700MB，注意时间）：

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
python -c "from PIL import Image; from ovd import OVDPipeline; import numpy as np; img=Image.fromarray((np.random.rand(480,640,3)*255).astype('uint8')); p=OVDPipeline(mode='baseline'); r,i=p.run(img,'检测图中的猫'); print('OK', len(r), i['timings'])"
```

输出 `OK ...` 即成功。这一步成功，后面就都能跑。

> **失败预案**：若 `hf-mirror.com` 也不通，试试把 `HF_ENDPOINT` 换成
> `https://hf-mirror.com`（已是最常用）或用代理。实在不行，让 B 用手机热点试一次。
> 模型只要能下下来一次，之后都走本地缓存。

### 3.2 D1 21:00–23:00 测试集（B 主导，全员拍图）

**拍照要求**（每人 30 张，共 120 张）：

- 场景各不同：教室 2 人 / 实验室 1 人 / 宿舍 1 人，校园街道和食堂穿插
- **必须包含 10 类以上「生僻物体」**：示波器、电烙铁、消防栓、快递柜、空调外机、
  灭火器、投影仪、白板、三脚架、无人机……这些正是「模型没见过的类别」
- 各拍 5 张**退化图**：暗光、逆光、模糊、雨雾、遮挡——给 D 的鲁棒性消融用
- 手机原图即可，不用修图

**标注**（用 makesense.ai，免费、免登录、可离线导出）：

1. 打开 <https://www.makesense.ai>，拖入图片
2. 左侧建标签，**用英文**，且尽量与 `ovd/lexicon.py` 里的名字一致
   （`cup` / `book` / `laptop` / `oscilloscope` …），否则评测时对不上
3. 画框 → 选标签，一图约 15 秒，120 张 4 人分摊约 8 分钟/人
4. 导出 **COCO JSON**

**转格式**：

```powershell
python tools\convert_coco.py --coco data\raw\labels.json `
    --images data\raw\images --out data\testset --copy `
    --rare oscilloscope,fire hydrant,parcel locker,drone,projector
```

得到 `data/testset/annotations.json`。`--rare` 里列的类别会进 `mAP_rare`，
**这是汇报里最关键的一个指标**，务必标对。

### 3.3 D1 23:00–01:00 基线（A + B 并行）

先测时，再全量跑——**不要一上来就跑 120 张**：

```powershell
# 先跑 3 张，看单图耗时，再决定全量还是缩规模
python run_eval.py --data data\testset\annotations.json --mode baseline --limit 3 --out results\_timeit
```

看输出里的 `avg latency`。若单图 > 5 秒，把评测集砍到 60 张，或在 `run_eval.py`
里把图像长边限制到 800（`Image.open(...).convert("RGB")` 后加 resize）。

确认速度可接受后，依次跑：

```powershell
# 反例：闭集（这一条即使分数接近 0 也必须跑，它是全场最有力的一页）
python run_eval.py --data data\testset\annotations.json --mode closed --detector yolo --out results\closed

# 基线 1
python run_eval.py --data data\testset\annotations.json --mode baseline --detector gdino --out results\baseline_gdino

# 基线 2（能跑就跑，跑不动就砍，有 gdino 一个基线也能讲）
python run_eval.py --data data\testset\annotations.json --mode baseline --detector owlv2 --out results\baseline_owlv2
```

> `--mode closed` 需要 ultralytics。没装或装不上就跳过这一条，改用
> `--mode baseline --detector yolo` 也一样能说明闭集的问题。

### 3.4 D2 09:00–12:00 本组方案（C + A）

```powershell
# 先小样本打通，确认融合链路没有报错
python run_eval.py --data data\testset\annotations.json --mode full --limit 5 --out results\_smoke_full

# 全量：建议先关掉生成式命名（BLIP 在 CPU 上最慢），保证先出数
python run_eval.py --data data\testset\annotations.json --mode full --no-caption --out results\full_nocap --save-vis

# 生成式命名的完整版，跑 40 张足够说明问题
python run_eval.py --data data\testset\annotations.json --mode full --limit 40 --out results\full_caption
```

> **时间账**：CPU 上 CLIP 给每个候选框编码是最耗时的一步。若 120 张跑不完，
> 就砍到 60 张——**所有方法用同一个子集**，对比依然成立，报告里写清楚即可。

### 3.5 D2 12:00–14:00 消融（D + B）

```powershell
python run_eval.py --data data\testset\annotations.json --mode full --no-prior --out results\ablate_noprior
python run_eval.py --data data\testset\annotations.json --mode full --no-caption --out results\ablate_nocaption
python run_eval.py --data data\testset\annotations.json --mode proposal --out results\proposal
```

汇总成表，直接粘进 PPT：

```powershell
python tools\make_table.py results\*
```

同时让 D 挑 **10 张错得最离谱的图**，存成 `results\failure\`，
汇报时主动讲——这一页往往比成功案例更加分。

### 3.6 D2 14:00–16:30 填 PPT + 分报告

1. 打开 `开放词表检测_汇报.pptx`
2. 把所有「待填」替换成 `results_table.md` 里的真实数字
3. 第 11 页加一句趋势结论（比如「full 的增益集中在 mAP_rare」）
4. 第 13 页的失败案例换成你们自己的真实图片
5. 封面填组号与姓名

报告模板见 `课程报告模板.docx`，按模板里每人的差异化章节写。

### 3.7 D2 16:30–18:00 试讲

- 掐表走一遍，控制在 **15 分钟**，留 5 分钟提问
- 重点演练这三个必被问的问题：
  1. 「模型没见过的目标，你们怎么给出名字？」→ 讲四源融合 + 拒识
  2. 「没有标注数据，你们怎么训练？」→ 讲根本不需要训练，靠预训练表征 + 检索
  3. 「你们的结果比现成模型好多少？为什么？」→ 讲增益集中在稀有类
- 指定一人做「挑刺者」，专门提刁钻问题

---

## 4. 实验清单与预期耗时

**GPU（B/C/D 的游戏本，单图约 0.2–0.5s）**

| 实验 | 命令模式 | 预计耗时（120 张） | 优先级 |
|---|---|---|---|
| 闭集反例 | `closed` | 1–2 分钟 | ★★★ 必做 |
| G-DINO 基线 | `baseline` | 2–4 分钟 | ★★★ 必做 |
| OWLv2 基线 | `baseline` | 3–6 分钟 | ★★★ 必做 |
| 本方案（完整） | `full` | 5–10 分钟 | ★★★ 必做 |
| 消融 ×4 | `--no-prior` 等 | 各 5–10 分钟 | ★★★ 必做 |
| 四联对比图 | `make_compare.py` | 2 分钟 | ★★★ 必做 |

**CPU（A 的机器，仅用于自检，不跑正式实验）**

| 项目 | 预计 | 说明 |
|---|---|---|
| `tests/smoke.py` | < 5 秒 | 纯逻辑，必须通过 |
| 图片批量整理 | 1–2 分钟 | 120 张缩放/去重 |

---

## 5. 风险与预案

| 风险 | 概率 | 预案 |
|---|---|---|
| 权重下载失败 | 中 | 换 `HF_ENDPOINT=https://hf-mirror.com`；或手机热点；只下 gdino-tiny + CLIP 两个 |
| 内存/显存不足 | 中 | 图像长边限制到 800；`--limit` 减半；关掉 caption |
| 标注来不及 | 中 | 减到 60 张；或用模型预标后人工只改错框（半自动） |
| 四人报告雷同 | 高 | **现在就把消融归属钉死**（见第 2 节表格最后一列） |
| 现场网络不通 | 高 | 提前把 `results/vis` 的图截好放 PPT，不依赖现场跑 |
| 提问答不上来 | 中 | 提前准备「已知限制」三条，坦白讲局限反而得分 |

---

## 6. 汇报前 10 项检查

- [ ] 封面：组号、四人姓名、日期都对
- [ ] 所有「待填」已替换，没有残留占位符
- [ ] 数字与 `results_table.md` 一致
- [ ] 第 11 页有一句明确的趋势结论，不只是表格
- [ ] 第 13 页失败案例是你们自己的真实图片
- [ ] 每人能讲清楚自己负责的那一页
- [ ] 能当场解释 noisy-OR 公式的直觉（不要求推导）
- [ ] 准备好的三个必答题能 60 秒内答完
- [ ] 视频/图片素材已嵌入 PPT，不依赖现场网络
- [ ] 试讲一遍，时长 ≤ 15 分钟

---

## 7. 结果不理想怎么讲（重要）

开放词表 + 小模型 + 任意场景，**mAP 20%–35% 是正常水平**，不要因为数字不高就慌。
评分看的是「测试效果」这个维度，不是绝对分数。讲结果用三层结构：

**第一层：绝对数字（诚实报）**
> 「在自建 120 张、18 个类别的测试集上，本方案 mAP@0.5 为 0.xx。」

**第二层：相对比较（这才是重点）**
> 「闭集 YOLOv8 是 0.0x，G-DINO 基线 0.xx，我们 0.xx。提升主要来自 mAP_rare：
> 基线 0.xx，我们 0.xx。」

**第三层：失败归因（最能体现水平）**
> 「绝对数字不高，主要有三个原因：一是模型规模小、CPU 推理，没有微调；
> 二是提议阶段漏框率约 xx%，这是系统上限；三是词表内近义词互相压制。
> 消融实验里去掉上下文先验后 mAP_rare 掉得最多，说明场景先验是关键。」

### 三种尴尬情况及应对

| 情况 | 怎么讲 |
|---|---|
| 本方案没比基线高 | 别藏。说「融合权重未调优，消融显示是 caption 源引入了噪声」，并展示单源对比表 |
| 某组实验跑崩/没跑完 | 说「这组因时间限制只跑了 40 张子集，结论待补」，同时给已完成的完整组 |
| 数字低到不好意思 | 把重点从「精度」转到「可用性」：能检测任意类别、能现场演示、能说不知道 |

### 绝对不能做的

- ❌ 编数字。老师如果追问「这个数怎么来的」会当场穿帮
- ❌ 只报最好的一组，隐瞒失败的配置
- ❌ 把基线故意调低阈值来衬托自己（同一阈值是底线）
- ❌ 说「受限于时间所以没做」超过两次——听着像借口

---

## 附：一句话讲清本项目

> 我们把检测拆成「类无关定位」和「开放词表命名」两半：定位只回答「哪里像物体」，
> 所以换场景不掉；命名靠词表检索、生成式描述、上下文先验和检测器四路证据做噪声或融合，
> 所以任意类别都能查；叫不出名字时输出属性描述并标记 unknown，而不是硬认一个错类。