# 开放词表目标检测（Open-Vocabulary Detection）

> 课程项目：给定**任意图像**与**任意文本提示**，检测图中全部目标并给出名称。
> 核心是把检测拆成「类无关定位」+「开放词表命名」，从而同时应对
> 任意场景、任意类别、无标注数据三个难点。

---

## 项目简介

常规目标检测器在训练时固定类别集合，遇到新类别、新场景或没有标注数据时直接失效。
本项目提出一种开放词表检测方案，把「在哪里」与「是什么」解耦：

```
图像 + 提示词
   │
   ├─ ① 提示词解析      自由文本 → {目标, 属性, 关系, 计数}
   ├─ ② 类无关候选生成  只问「哪里像物体」，不问「是什么」
   ├─ ③ 多源开放词表命名 词表检索 + 生成式描述 + 上下文先验 + 检测器输出
   └─ ④ 融合与拒识      noisy-OR 证据融合 + 一致性增益 + unknown 判定
```

关键设计：

- **定位不依赖语义** → 换场景不掉点
- **类别是文本而非参数** → 任意类别零训练可用
- **四源证据融合** → 单一来源会漏会编，融合才稳
- **开放集拒识** → 叫不出名字时给属性描述并标 `unknown`，而不是硬认一个错类

---

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 国内镜像（下载 HuggingFace 权重必需）
#    Windows PowerShell:
$env:HF_ENDPOINT="https://hf-mirror.com"
#    Linux / macOS:
export HF_ENDPOINT=https://hf-mirror.com

# 3. 逻辑自检（不下载模型，秒级）
python tests/smoke.py

# 4. 单图推理
python -c "
from PIL import Image
from ovd import OVDPipeline
pipe = OVDPipeline(mode='full')
res, info = pipe.run(Image.open('demo.jpg'), '找出红色的杯子和蓝色的书')
for d in res: print(d.label, round(d.score, 3))
"

# 5. 批量评测
python run_eval.py --data data/testset/annotations.json --mode full --out results/full
```

首次运行会下载 `grounding-dino-tiny`（约 700MB）、`clip-vit-base-patch32`（约 600MB）、
`blip-image-captioning-base`（约 1GB）。想跳过 BLIP 用 `use_caption=False`。

---

## 本仓库实测部署流程（Windows + RTX 3060 6GB）

> 组内已经踩过的坑都写在这里：torch 装错版本、HF 连不上、代理把国内镜像也带慢。
> 完整命令见 `docs/DEPLOY.md`，一键脚本见 `scripts/`。

```powershell
# 1) 独立虚拟环境（不要污染系统 Python）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2) 装 CUDA 版 torch（PyPI 上 Windows 包是 CPU 版，必须走 pytorch 的源）
#    国内可用镜像：https://mirrors.aliyun.com/pytorch-wheels/cu124/
.\.venv\Scripts\python.exe -m pip install torch torchvision `
    --index-url https://mirrors.aliyun.com/pytorch-wheels/cu124

# 3) 其余依赖
.\.venv\Scripts\python.exe -m pip install -r requirements.txt `
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4) 权重统一放到项目内，方便打包给组员（data/ 不入库）
$env:HF_ENDPOINT="https://hf-mirror.com"
$env:HF_HOME="$PWD\data\hf-cache"
.\.venv\Scripts\python.exe tools\download_models.py --models gdino,owlv2,clip,blip,sam

# 5) 自检 + 单图推理
.\.venv\Scripts\python.exe tests\smoke.py
```

验证 GPU：

```powershell
.\.venv\Scripts\python.exe -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> 踩坑记录：
> 1. `pip install torch` 在 Windows 上默认装 **CPU 版**，`torch.cuda.is_available()`
>    一定是 False；必须用 `--index-url` 指向 cu124 的轮子源。
> 2. 系统代理（Clash 等）开着时，`pip`/`requests` 会把国内镜像也走代理，速度反而
>    从 2MB/s 掉到 200KB/s。给命令显式 `NO_PROXY=*`，或用 `tools/fetch_file.py --no-proxy`。
> 3. `huggingface_hub` 默认缓存在 `C:\Users\<用户>\.cache`，多用户/权限异常时会
>    `PermissionError`；统一用 `HF_HOME` 指到 `data/hf-cache`。
> 4. 单连接下载大文件容易中途卡死；`tools/fetch_parallel.py` 分段并发 + 断点续传。

---

## 目录结构

```
ovd/
  prompt_parser.py   提示词解析：自由文本 → 结构化查询（含中英映射）
  lexicon.py         开放词表：核心 / 生僻 / 领域三层词表
  detectors.py       检测器封装：gdino / owlv2 / yoloe / yolo_world / yolo
  naming.py          多源命名：词表检索 + 生成式描述 + 上下文先验
  fusion.py          融合与拒识：区域聚类 + noisy-OR + 一致性增益
  metrics.py         VOC-AP / mAP / mAP_rare（不依赖 pycocotools）
  pipeline.py        端到端编排，四种运行模式
  dataset.py         数据集读写
  visualize.py       结果可视化
  proposals.py       类无关提议（G-DINO 通用框 / 选择性搜索 / SAM / 混合）★issue #5
  models.py          本地模型目录解析（data/raw/models，离线可跑）

run_eval.py          批量评测入口（--device/--half/--max-side/--proposal-source）
tools/
  prepare_images.py  网络图片批量整理（缩放/转 JPG/去重/重命名）
  convert_coco.py    COCO 标注 → 本项目格式
  build_lvis_testset.py  从 LVIS 长尾子集构建临时评测集 ★issue #3/#5/#11
  proposal_eval.py   提议召回率对比实验（召回/框数/耗时）★issue #5
  failure_analysis.py 失败案例分类与可视化 ★issue #11
  make_table.py      实验结果汇总成 Markdown 表
  make_compare.py    同一张图 × 四种模式的四联对比图
  download_models.py 一键下载 HF 权重（含镜像与重试）
  fetch_file.py      单文件断点续传下载
  fetch_parallel.py  多连接分段下载（大文件提速 3~5 倍）
  fetch_hf_repo.py   整个模型仓库抓到本地目录（绕开 hf 缓存与限流）
  build_ppt.py       生成汇报 PPT
  build_report_template.py  生成课程报告模板
  gen_issues.py      生成 GitHub issue 文件
  create_issues.py   用 gh CLI 批量创建 issue
scripts/
  setup_env.ps1      一键环境搭建（venv + CUDA torch + 依赖 + 权重 + 自检）★issue #1
  run_baselines.ps1  基线复现与耗时标定 ★issue #3
  run_proposal_study.ps1  提议召回率实验 ★issue #5
tests/smoke.py       纯逻辑自测（无需模型）
docs/
  DATA_GUIDE.md      数据采集与标注指南
  PLAN_48H.md        48 小时执行计划
  TESTSET_LVIS.md    临时评测集（LVIS 长尾子集）说明
  BASELINE_REPORT.md 基线结果与耗时标定 ★issue #3
  PROPOSAL_STUDY.md  提议召回率分析与结论 ★issue #5
  FAILURE_ANALYSIS.md 失败案例分析 ★issue #11
```

---

## 四种运行模式

| mode | 含义 | 作用 |
|---|---|---|
| `closed` | 闭集 YOLOv8 | 反例：换类别即失效 |
| `baseline` | 开放词表检测器直接推理 | 现有方法上限 |
| `proposal` | 类无关提议 + 词表命名 | 去掉检测器词表依赖 |
| `full` | 四源融合 + 上下文先验 + 拒识 | 本方案 |

---

## 团队协作流程

1. 从 `main` 拉分支：`git checkout -b feat/<你的模块>`
2. 在 GitHub Issues 里认领一个任务（按 assignee 或评论「我来做」）
3. 本地开发，提交前跑 `python tests/smoke.py`
4. 提 PR，标题写 `[模块] 简述`，描述里关联 issue（`Closes #3`）
5. 至少一人 review 后合并

**数据与权重不入库**（见 `.gitignore`）。新同学第一次跑之前先看 `docs/DATA_GUIDE.md`。

---

## 四人分工

按**算力**分工：A 是 MX450 / 2GB，能跑 CLIP 级小模型（fp16 约 350MB），
负责数据、解析、属性验证、层级词表与评测归因；B/C/D 是游戏本，承担重模型推理。

| 成员 | 机器 | 负责 | 差异化创新点 | 专属消融 |
|---|---|---|---|---|
| A | 2GB GPU | 数据构建、提示词解析、**属性约束验证**、**层级词表归并**、评测协议与归因、PPT | 互斥候选集属性判别；同义词归并 + 上位词兜底；oracle 模块归因 | 属性门控、词表归并、分桶误差 |
| B | GPU | 基线复现、类无关候选生成 | 经典提议与深度提议的混合策略 | 提议召回率、经典 vs. SAM |
| C | GPU | 词表检索命名、生成式命名、融合拒识（核心） | 四源噪声或融合 + 一致性增益 | 逐源移除的 mAP_rare 变化 |
| D | GPU | 前端预处理、鲁棒性、可视化与失败分析 | 退化图像增强前端 | 预处理开关 |

> 课程要求四人报告有实质差异，差异点固定在「模块 + 创新点 + 消融」三个维度。

### 权重不要各下一遍

默认缓存目录 `C:\Users\<用户>\.cache\huggingface`。由 B 先下齐，打包发群，
其他人解压到同路径即可，省 2.3GB×3 的流量和时间。

---

## 已知限制

1. 中英映射靠内置词表（`ZH2EN` 约 100 词），生僻中文需翻译兜底
2. 各源分数未严格校准，当前用源权重 + 一致性增益近似
3. 上下文先验是手写场景常识表，覆盖有限
4. 词表 182 类时噪声可控，扩到 2 万类需要更强的负样本抑制

---

## 许可

仅供课程学习使用。第三方模型权重遵循其各自许可（Grounding DINO、OWLv2 等）。

## 成员 C：校准与融合实验

命名分数可选择原 margin 或完整词表 softmax；验证集拟合的温度文件绑定模型、
文本模板和有序词表。融合支持 `noisy_or` / `max` / `weighted_mean`。
原有 `--half`、`--lexicon data/full`、`--proposal-source`、`--preprocess` 和批量 caption 接口保留。
自定义词表使用单独的 `--lexicon-file`，完整证据缓存使用 `--save-evidence`。

实验方法与复现命令见 [MEMBER_C_EXPERIMENTS.md](docs/MEMBER_C_EXPERIMENTS.md)，
最新实测小表见 [closed_summary.md](docs/member_c_results/closed_summary.md)。
原始实验缓存保留在本机，仓库只存小型摘要和复现清单。
