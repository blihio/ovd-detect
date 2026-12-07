# -*- coding: utf-8 -*-
"""生成 GitHub issue 文件（.github/issues/*.md）与汇总版

分工原则（2026-12 更新）
------------------------
B / C / D 三人是游戏本，有可用 GPU → 承担全部模型推理与调参。
A（你）本机 GPU 仅 MX450/2GB 且 torch 为 CPU 版 → 承担数据、解析器、汇总、PPT、报告。

    python tools/gen_issues.py
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, ".github", "issues")
TPL_DIR = os.path.join(ROOT, ".github", "ISSUE_TEMPLATE")

GPU_NOTE = (
    "> **运行环境**：本任务需要 GPU。\n"
    "> `device='cuda'`，建议开启 fp16，图像长边 1024。\n"
    "> 若 `torch.cuda.is_available()` 为 False，先完成 issue #01 的 GPU 分支。\n"
)

CPU_NOTE = (
    "> **运行环境**：本任务**不需要 GPU**，普通笔记本即可完成。\n"
    "> 不要在本机跑模型推理，交给 B/C/D。\n"
)

ISSUES = [
    {
        "id": "01",
        "slug": "env-setup",
        "title": "[P0][基建] 环境搭建：CPU 与 GPU 两条线",
        "labels": ["P0", "infra"],
        "assignee": "all",
        "estimate": "0.5h",
        "body": """## 目标
四人都能跑通自己那部分，且**权重只下载一次、组内共享**。

## A（你，2GB 显存）
- [ ] `pip install -r requirements.txt`
- [ ] `pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`
- [ ] `python tests/smoke.py` → 看到「全部纯逻辑自测通过」
- [ ] **可以装 CUDA**（你想做属性验证就必须装）：
      `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`
- [ ] 验证：`python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
- [ ] 显存红线：只跑 **CLIP ViT-B/32** 这一级别（fp16 约 350MB）。
      **不要**在本机跑 OWLv2-base@960 / SAM / Grounding DINO 大图，必 OOM
- [ ] 跑 issue 15 之前先把 `batch` 设为 4~8，图像长边 640

## B / C / D（有 GPU）
- [ ] 确认显卡：`nvidia-smi`
- [ ] 装 CUDA 版 torch：
      `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`
- [ ] 验证：`python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
      必须输出 `True` 和显卡型号
- [ ] `python tests/smoke.py` 通过
- [ ] 下载权重并验证单图推理（见 issue #02 之后的命令）

## 权重分发（重要）
三个人各下一遍 2.3GB 很浪费。约定：
- [ ] 由 **B** 先下齐，把 HuggingFace 缓存目录打包
      （默认 `C:\\Users\\<用户>\\.cache\\huggingface`）
- [ ] 传到群文件，其他人解压到同路径
- [ ] 或统一设 `$env:HF_ENDPOINT="https://hf-mirror.com"` 各自下载

## 验收标准
- [ ] A 能跑 `tests/smoke.py`，不需要模型
- [ ] B/C/D 各自 `torch.cuda.is_available()` 为 True
- [ ] 至少一台机器成功跑出单图推理结果
""",
    },
    {
        "id": "02",
        "slug": "dataset",
        "title": "[P0][数据] 测试集构建：网络采集 + 批量整理 + 标注",
        "labels": ["P0", "data", "cpu"],
        "assignee": "A",
        "estimate": "1.5h",
        "body": CPU_NOTE + """
## 目标
凑齐 100–120 张「任意场景 + 含生僻类别」的测试图并完成标注。
**不必现拍**，网上找图 + 按需裁剪即可，但必须遵守 `docs/DATA_GUIDE.md`。

## 任务清单
- [ ] 四人各找 30 张，放 `data/raw/downloads/`（不入 git）
- [ ] 覆盖 10 个生僻类：示波器 / 消防栓 / 快递柜 / 空调外机 / 无人机 / 投影仪 / 白板 / 三脚架 / 灭火器 / 电烙铁
- [ ] 场景均衡：教室、实验室、宿舍、校园街道、食堂
- [ ] 另找 12 张退化图（暗光/逆光/模糊/雨雾）给 issue #09
- [ ] `python tools\\prepare_images.py --src data\\raw\\downloads --dst data\\raw\\images`
- [ ] makesense.ai 标注，标签英文且与 `ovd/lexicon.py` 对齐
- [ ] 导出 COCO JSON → `tools\\convert_coco.py` 转换，`--rare` 填生僻类
- [ ] 抽 5 张跑可视化自检

## 验收标准
- [ ] `data/testset/annotations.json` 存在，图片 ≥ 100，类别 ≥ 15
- [ ] `mAP_rare` 覆盖类别 ≥ 5，每类标注框 ≥ 5
- [ ] 无白底商品图（有则报告注明）
- [ ] **打包发给 B/C/D**（他们不参与标注，但要用来跑实验）
""",
    },
    {
        "id": "03",
        "slug": "baselines",
        "title": "[P0][GPU] 基线复现与耗时标定",
        "labels": ["P0", "experiment", "gpu"],
        "assignee": "B",
        "estimate": "1h",
        "body": GPU_NOTE + """
## 目标
跑出三组基线数字，并标定 GPU 上的单图耗时，决定后续实验规模。

## 任务清单
- [ ] 先跑 3 张测时：`--limit 3`
- [ ] 记录单图耗时；**GPU 上应在 0.3s 以内**，若 > 1s 说明没走 CUDA
- [ ] 闭集反例：`--mode closed --detector yolo`
- [ ] `--mode baseline --detector gdino`
- [ ] `--mode baseline --detector owlv2`
- [ ] 汇总：`python tools\\make_table.py results\\*`

## 验收标准
- [ ] `results/closed`、`baseline_gdino`、`baseline_owlv2` 各有 `result.json`
- [ ] 闭集在自建类别上接近 0（汇报最有力的一页）
- [ ] 有 GPU 单图耗时数字，回帖告知全员

## 参考命令
```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
python run_eval.py --data data\\testset\\annotations.json --mode closed --detector yolo --out results\\closed
python run_eval.py --data data\\testset\\annotations.json --mode baseline --detector gdino --out results\\baseline_gdino
python run_eval.py --data data\\testset\\annotations.json --mode baseline --detector owlv2 --out results\\baseline_owlv2
```

## 回帖要求
把 `results_table.md` 贴在 issue 里，A 负责汇总进 PPT。
""",
    },
    {
        "id": "04",
        "slug": "prompt-parser",
        "title": "[P1][CPU] 提示词解析器：补全词表与属性约束过滤",
        "labels": ["P1", "module:A", "cpu"],
        "assignee": "A",
        "estimate": "3h",
        "body": CPU_NOTE + """
## 目标
让「任意提示词」真正被解析成结构化查询，并在候选层面执行属性过滤。

## 现状
`ovd/prompt_parser.py` 已支持多目标/属性/计数/关系/类别无关提示。
**缺口**：属性只抽取、未过滤；`ZH2EN` 约 100 词，覆盖不足。

## 任务清单
- [ ] `ZH2EN` 扩到 ≥ 200 词
- [ ] 新增 `filter_by_attributes(dets, image, target)`（可用 CLIP，但**在 GPU 机上跑**）
- [ ] 补单元测试 `tests/test_parser.py`，覆盖 ≥ 10 条提示词
- [ ] 设计「属性约束开关」消融，交给 C 在 GPU 上跑

## 验收标准
- [ ] `python tests/smoke.py` 全部通过
- [ ] 新增测试通过
- [ ] 属性约束消融跑出数字

## 个人创新点（写进你的报告）
自由文本 → 结构化查询的解析，以及属性约束对开放词表误检的抑制作用。
""",
    },
    {
        "id": "05",
        "slug": "proposals",
        "title": "[P1][GPU] 类无关提议：深度提议增强与经典方法对照",
        "labels": ["P1", "module:B", "gpu"],
        "assignee": "B",
        "estimate": "3h",
        "body": GPU_NOTE + """
## 目标
提高候选框召回率，并用数字回答「提议阶段是不是系统瓶颈」。

## 任务清单
- [ ] 接入第二种提议源：SAM 自动掩码 或 DINOv2 物体性（GPU 上很快）
- [ ] 经典对照：OpenCV 选择性搜索 / SLIC + 区域合并（CPU 也行，但统一在 GPU 机跑）
- [ ] 写提议召回率评估：IoU=0.5 下 GT 被任意提议覆盖的比例
- [ ] 对比表：提议方法 × 召回率 × 平均框数 × 耗时

## 验收标准
- [ ] 召回率对比表填满
- [ ] 明确结论：漏框率多少、瓶颈在哪
- [ ] `--mode proposal` 优于仅用检测器框

## 个人创新点（写进你的报告）
经典与深度提议的混合策略，以及提议质量对下游命名的影响。
""",
    },
    {
        "id": "06",
        "slug": "lexicon-naming",
        "title": "[P1][GPU] 词表检索命名与置信度校准",
        "labels": ["P1", "module:C", "gpu"],
        "assignee": "C",
        "estimate": "4h",
        "body": GPU_NOTE + """
## 目标
让「用 CLIP 给任意区域查名字」可信、可校准。

## 现状
`LexiconNamer` 已实现区域裁剪 → CLIP 编码 → 与词表文本嵌入算相似度 → top-k。
置信度目前用 top1/top2 的 margin 过 sigmoid，属经验做法。

## 任务清单
- [ ] 实现更严谨的校准：温度缩放 / 分位数归一化 / 等渗回归（三选一）
- [ ] 对比校准前后的 mAP 与 unknown 判别质量，画 reliability diagram
- [ ] 词表规模实验：100 / 182 / 500 类，观察精度与噪声的权衡

> 同义词压制问题已移交 A（issue #16），你专注校准即可。

## 验收标准
- [ ] 校准前后对比数字
- [ ] 词表规模曲线或表格
- [ ] reliability diagram 一张

## 个人创新点（写进你的报告）
检索式命名的置信度校准，以及词表规模—精度权衡的量化分析。
""",
    },
    {
        "id": "07",
        "slug": "caption-prior",
        "title": "[P1][GPU] 生成式命名与场景上下文先验",
        "labels": ["P1", "module:C", "gpu"],
        "assignee": "C",
        "estimate": "3h",
        "body": GPU_NOTE + """
## 目标
把「叫不出名字也能给说法」和「先看懂场景再缩小词表」做实。

## 现状
`CaptionNamer`（BLIP）与 `ContextPrior`（手写场景表，8 个场景）均可用。
GPU 上 BLIP 很快，可以放开跑。

## 任务清单
- [ ] 生成式命名覆盖全部提议框（GPU 上不再是瓶颈）
- [ ] 改进名词抽取：从子串匹配升级为短语对齐
- [ ] `SCENE_HINTS` 扩到 15+ 场景，或改用 VLM 生成候选
- [ ] 消融：开/关上下文先验，看 mAP_rare 变化

## 验收标准
- [ ] 生成式命名的单独消融数字
- [ ] 上下文先验的单独消融数字，能解释「为什么稀有类受益更大」
- [ ] 全流程 120 张 ≤ 10 分钟（GPU）

## 个人创新点（写进你的报告）
「先生成、后验证」的命名策略，以及场景先验对稀有类的增益。
""",
    },
    {
        "id": "08",
        "slug": "fusion",
        "title": "[P1][GPU] 证据融合与开放集拒识调参",
        "labels": ["P1", "module:C", "gpu"],
        "assignee": "C",
        "estimate": "3h",
        "body": GPU_NOTE + """
## 目标
把四源融合调到最优，并给出可辩护的拒识阈值。

## 现状
`fuse_regions` 已实现：区域聚类 → 按名聚合 → noisy-OR → 一致性增益。
源权重为手工设定（detector 1.0 / lexicon 0.9 / caption 0.8）。

## 任务清单
- [ ] 网格搜索 `agreement_bonus`（0.05~0.30）与 `reject_threshold`（0.6~0.95）
- [ ] 画「阈值 — 召回/误检」曲线，选出工作点
- [ ] 融合策略三方对比：取最大 / 加权平均 / noisy-OR
- [ ] 统计 unknown 判定的正确率（该拒的拒了、不该拒的没误拒）

## 验收标准
- [ ] 融合策略对比表
- [ ] 阈值选择有曲线支撑
- [ ] unknown 判定各 3 个正确/错误案例

## 个人创新点（写进你的报告）
多源证据的噪声或融合 + 一致性增益，以及开放集拒识工作点的选择依据。
""",
    },
    {
        "id": "09",
        "slug": "robustness",
        "title": "[P2][GPU] 前端预处理与退化图像鲁棒性消融",
        "labels": ["P2", "module:D", "gpu"],
        "assignee": "D",
        "estimate": "3h",
        "body": GPU_NOTE + """
## 目标
把课程里的图像增强方法用上，证明「任意场景」也包括退化场景。

## 任务清单
- [ ] 实现 `ovd/preprocess.py`：去噪（中值/双边）、低照度增强（CLAHE/gamma）、去模糊
- [ ] `pipeline.py` 加开关 `--preprocess`
- [ ] 用 issue #02 的退化图子集单独评测
- [ ] 消融：无/有预处理，在退化图与非退化图上分别报数
- [ ] 频域对照（可选加分）：傅里叶低通/高通对检测的影响

## 验收标准
- [ ] 预处理前后对比数字
- [ ] 明确说明何时有帮助、何时反而有害
- [ ] 2–3 张退化图视觉对比

## 个人创新点（写进你的报告）
面向任意场景的图像增强前端，及其对开放词表检测的影响。
""",
    },
    {
        "id": "10",
        "slug": "eval-summary",
        "title": "[P2][CPU] 批量评测编排与结果汇总",
        "labels": ["P2", "experiment", "cpu"],
        "assignee": "A",
        "estimate": "2h",
        "body": CPU_NOTE + """
## 目标
把所有实验串起来，产出可直接粘进 PPT 的表格。

## 任务清单
- [ ] 写 `tools/run_all.py`：一条命令按序跑全部配置
- [ ] 各配置独立目录，自动汇总到 `results_table.md`
- [ ] 加耗时统计与失败重试
- [ ] 收集 B/C/D 回传的 `result.json`，统一汇总

## 验收标准
- [ ] `python tools\\run_all.py` 能无人值守跑完（在 GPU 机上执行）
- [ ] `results_table.md` 含全部方法 × 全部指标
- [ ] 与各人单独跑出的数字一致

## 说明
本任务本身不需要 GPU，但**实际执行要在 B/C/D 的机器上**。
你负责写脚本 + 收结果 + 核对数字。
""",
    },
    {
        "id": "11",
        "slug": "vis-failure",
        "title": "[P2][GPU] 可视化与失败案例分析",
        "labels": ["P2", "module:D", "gpu"],
        "assignee": "D",
        "estimate": "2h",
        "body": GPU_NOTE + """
## 目标
产出汇报用的四联对比图和失败案例图。这一页往往比成功案例更服人。

## 任务清单
- [ ] 用 `tools/make_compare.py` 生成「同一张图 × 四种模式」四联图
- [ ] 挑 10 张错得最离谱的图，按原因归类：类名歧义 / 小目标漏检 / 中文未登录 / 重复框
- [ ] 每类选 1 张做放大标注图
- [ ] 写分析到 `docs/FAILURE_ANALYSIS.md`

## 验收标准
- [ ] `results/vis/compare.jpg` 存在，能直接插进 PPT 第 12 页
- [ ] 失败案例 ≥ 3 类，每类有图有解释
- [ ] 中文标签正常显示

## 参考命令
```powershell
python tools\\make_compare.py --image data\\testset\\images\\0001.jpg --out results\\vis\\compare.jpg
python run_eval.py --data data\\testset\\annotations.json --mode full --limit 10 --out results\\vis --save-vis
```
""",
    },
    {
        "id": "12",
        "slug": "presentation",
        "title": "[P0][汇报] PPT 填充、四联图与试讲",
        "labels": ["P0", "deliverable", "cpu"],
        "assignee": "A",
        "estimate": "3h",
        "body": CPU_NOTE + """
## 目标
把 17 页 PPT 从模板状态变成可讲状态，并完成一次计时试讲。

> **注意：现在不是前两周，结果必须讲。** 「测试效果」是评分维度之一。

## 任务清单
- [ ] 封面填组号与四人姓名
- [ ] 第 11 页所有「待填」换成 `results_table.md` 的真实数字
- [ ] 第 12 页插入 D 做的四联对比图
- [ ] 第 13 页消融表填数，并写「解读」列
- [ ] 第 14 页失败案例换成自己的图
- [ ] 每人认领 2–3 页，写讲稿要点（备注栏里已有提示）
- [ ] 计时试讲，控制在 15 分钟内

## 验收标准
- [ ] 全文搜索「待填」结果为 0
- [ ] 数字与 `results_table.md` 完全一致
- [ ] 四联图已插入且清晰
- [ ] 试讲 ≤ 15 分钟
""",
    },
    {
        "id": "13",
        "slug": "reports",
        "title": "[P1][报告] 课程报告撰写（四人差异化）",
        "labels": ["P1", "deliverable"],
        "assignee": "all",
        "estimate": "每人 4h",
        "body": """## 目标
每人一份课程报告，内容必须有实质差异——规则写明「差距小则按平分处理」。

## 分工（差异点固定在这三个维度）
| 成员 | 重点模块 | 创新点 | 专属消融 | 是否需要 GPU |
|---|---|---|---|---|
| A | 提示词解析 / 数据 / 汇总 | 结构化查询解析 + 属性过滤 | 属性约束开关 | 否 |
| B | 类无关提议 / 基线 | 经典 + 深度混合提议 | 提议召回率对比 | 是 |
| C | 命名与融合 | noisy-OR 融合 + 一致性增益 | 逐源移除 | 是 |
| D | 预处理 / 可视化 | 退化图像增强前端 | 预处理开关 | 是 |

## 任务清单
- [ ] 用 `课程报告模板.docx` 起稿
- [ ] 摘要写清**个人工作量**，不能只写小组工作
- [ ] 第 3 节代码描述具体到函数名，标明「本人编写」
- [ ] 每人独立的一组实验数字，不共用同一张表
- [ ] 失败分析每人写不同案例
- [ ] 参考文献可重叠，综述文字不得整段相同
- [ ] 组内互查后再交

## 验收标准
- [ ] 四份结构完整（摘要/绪论/方法/代码/实验/总结）
- [ ] 任意两人实验表格不重复
- [ ] 每人都写清「本人编写」的代码
""",
    },
    {
        "id": "14",
        "slug": "eval-protocol",
        "title": "[P0][CPU] 评测协议、分桶误差分析与模块上限实验",
        "labels": ["P0", "experiment", "cpu", "module:A"],
        "assignee": "A",
        "estimate": "4h",
        "body": CPU_NOTE + """
## 目标
这是**组长独有**的一节，也是报告里最能体现方法论素养的部分：
把「我们 mAP 只有 0.xx」变成「我们已定位到瓶颈在提议阶段，覆盖率 xx%」。

## 一、固定评测协议
- [ ] 写 `docs/EVAL_PROTOCOL.md`：同一子集、同一提示词、阈值 0.30、IoU 0.5
- [ ] 明确写出「为什么必须统一」：否则四个人的数字不可比
- [ ] 记录每人的运行环境（GPU 型号、是否 fp16），避免「换机器就变好」

## 二、分桶误差分析（纯 CPU，读 result.json 即可）
把预测按四个维度拆开统计 AP / 召回：
- [ ] **类别频率**：common vs rare（对应 mAP_common / mAP_rare）
- [ ] **目标尺度**：小（<32²）/ 中 / 大
- [ ] **场景类型**：教室 / 实验室 / 宿舍 / 街道 / 食堂
- [ ] **退化程度**：清晰 vs 暗光/模糊/遮挡

输出四张表，回答：**哪个维度最弱？**

## 三、模块上限实验（核心亮点）
用 GT 真值框直接驱动命名模块，隔离定位误差：

```powershell
python tools\\oracle_eval.py --data data\\testset\\annotations.json --out results\\oracle
```

- [ ] 跑出命名模块的 Top-1 / Top-5 上限与词表覆盖率
- [ ] 对比 `--no-prior`，看场景先验对上限的影响
- [ ] 写结论：
      - 上限高 → 瓶颈在**定位**，精力放提议召回
      - 上限低 → 瓶颈在**命名**，精力放词表与校准

## 四、归因汇总
- [ ] 一句话结论：「本系统 mAP 为 A，其中定位贡献 B、命名贡献 C」
- [ ] 给出「若只改进 X，理论上限能到 Y」的估算

## 验收标准
- [ ] `docs/EVAL_PROTOCOL.md` 存在且被全组遵守
- [ ] 四张分桶表填满
- [ ] `results/oracle/oracle.md` 有覆盖率与 Top-1/5
- [ ] 能当着老师面回答「你们的瓶颈在哪，为什么」

## 个人创新点（写进你的报告）
基于 oracle 提议的模块归因方法，把端到端指标拆解为定位与命名两部分，
从而给出可执行的改进方向，而不是笼统地「效果不好」。
""",
    },
    {
        "id": "15",
        "slug": "attr-verifier",
        "title": "[P1][GPU] 属性约束验证器：CLIP 零样本属性判别",
        "labels": ["P1", "module:A", "gpu"],
        "assignee": "A",
        "estimate": "4h",
        "body": """> **运行环境**：2GB 显存够用。CLIP ViT-B/32 fp16 约 350MB，
> batch 设 4~8、图像长边 640 即可。**不要**在本机跑 OWLv2/SAM。
>
> 这是 A 从「打杂」转向技术模块的关键任务。

## 问题
提示词「找出红色的杯子」被解析成 `{noun: cup, color: red}` 之后，
检测器只能保证框里是杯子，**不能保证是红的**。
不做属性验证的话，「红色的杯子」和「杯子」在系统里没有区别。

## 已给的骨架
`ovd/attributes.py` 已实现：
- `AttributeVerifier.probabilities()`：对每个候选框，构造互斥描述
  `"a red cup" / "a blue cup" / ...`，算图像—文本相似度并 softmax
- `decide()` / `apply_attribute_gate()`：纯逻辑的判别与过滤（已有单测）
- `tests/test_hierarchy_attr.py` 中 20 条断言已通过

## 你要做的
- [ ] 把 `AttributeVerifier` 接入 `pipeline.py`，加开关 `--attr-gate`
- [ ] 构造属性测试子集：10–20 张有明确颜色/状态的图（红杯子、蓝书、黑键盘…）
- [ ] 评测属性过滤的 Precision / Recall（人工核对被拒框对错）
- [ ] 调阈值（0.3 / 0.5 / 0.7），画「阈值—保留率—正确率」曲线
- [ ] 端到端消融：开/关属性门控的 mAP 变化
- [ ] 记录显存占用，确认 2GB 能稳定跑

## 验收标准
- [ ] `--attr-gate` 开关可用
- [ ] 属性过滤 P/R 有数字
- [ ] 阈值曲线一张
- [ ] 端到端消融一行数字
- [ ] 显存占用 < 1.8GB

## 个人创新点（写进你的报告）
用互斥候选集 + softmax 做零样本属性判别（而非粗糙的正负例二分类），
并给出阈值选择依据；把「任意提示」从「只认类别」推进到「认属性」。
""",
    },
    {
        "id": "16",
        "slug": "hierarchy",
        "title": "[P1][CPU] 层级词表与同义词归并",
        "labels": ["P1", "module:A", "cpu"],
        "assignee": "A",
        "estimate": "3h",
        "body": CPU_NOTE + """
## 问题
一只杯子，词表里 `cup` / `mug` / `tumbler` 三个名字分数接近，模型在图片间抖动。
后果：AP 被拆到多个类、同一物体重复框、输出名字不稳定。

## 已给的骨架
`ovd/hierarchy.py` 已实现（20 条单测已通过）：
- `canonical()`：近义词 → 规范名
- `canonicalize_dets()`：归并 + 组内重新 NMS
- `hypernym()`：上位词兜底
- `coverage()` / `suggest_missing()`：词表覆盖率与缺失类别

## 你要做的
- [ ] 把 `canonicalize_dets` 接到 pipeline 后处理，加开关 `--canon`
- [ ] 统计词表覆盖率，输出**缺失类别清单**（扩词表的直接依据）
- [ ] 两套评测口径都跑：原始标签 vs 归并后标签
- [ ] 消融：归并前 / 归并后的 mAP 对比
- [ ] 补充同义词组（当前 24 组，按你们实际类别扩到 40+）

## 注意事项
归并 GT 会改变评测口径，**必须在报告里写明**，并同时给出原始口径的数字。
不能只报归并后更好看的那一组。

## 验收标准
- [ ] `--canon` 开关可用
- [ ] 两套口径的 mAP 都有
- [ ] 覆盖率与缺失类别清单
- [ ] 消融能解释「为什么归并后 mAP 上升」

## 个人创新点（写进你的报告）
开放词表下的层级词表约束：用同义词归并与上位词兜底抑制近义抖动，
并量化词表覆盖率对系统上限的影响。
""",
    },
]


def front_matter(it) -> str:
    labels = json.dumps(it["labels"], ensure_ascii=False)
    return (
        "---\n"
        f"title: {it['title']}\n"
        f"labels: {labels}\n"
        f"assignee: {it['assignee']}\n"
        f"estimate: {it['estimate']}\n"
        "---\n\n"
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TPL_DIR, exist_ok=True)

    # 清掉旧文件，避免改名后残留
    for f in os.listdir(OUT_DIR):
        if f.endswith(".md"):
            os.remove(os.path.join(OUT_DIR, f))

    paths = []
    for it in ISSUES:
        fn = f"{it['id']}-{it['slug']}.md"
        p = os.path.join(OUT_DIR, fn)
        with open(p, "w", encoding="utf-8") as f:
            f.write(front_matter(it))
            f.write(it["body"])
        paths.append(p)

    allp = os.path.join(ROOT, ".github", "ISSUES_ALL.md")
    with open(allp, "w", encoding="utf-8") as f:
        f.write("# 全部 Issue（手动创建用）\n\n")
        f.write("> 未安装 gh CLI 时，照此文件在 GitHub 网页逐个新建。\n\n")
        f.write("## 分工总览\n\n")
        f.write("| # | 任务 | 负责 | 需要 GPU |\n|---|---|---|---|\n")
        for it in ISSUES:
            gpu = "是" if "gpu" in it["labels"] else "否"
            f.write(f"| {it['id']} | {it['title']} | {it['assignee']} | {gpu} |\n")
        f.write("\n---\n\n")
        for it in ISSUES:
            f.write(f"## {it['id']}. {it['title']}\n\n")
            f.write(f"- 标签：`{'`, `'.join(it['labels'])}`\n")
            f.write(f"- 指派：{it['assignee']}\n")
            f.write(f"- 预计：{it['estimate']}\n\n")
            f.write(it["body"])
            f.write("\n---\n\n")

    with open(os.path.join(TPL_DIR, "task.md"), "w", encoding="utf-8") as f:
        f.write("""---
name: 任务
about: 一个可交付的开发/实验任务
title: "[P?][模块] "
labels: ["P1"]
assignees: ""
---

## 目标

## 现状

## 任务清单
- [ ] 

## 验收标准
- [ ] 

## 参考命令
```powershell

```
""")

    with open(os.path.join(TPL_DIR, "bug_report.md"), "w", encoding="utf-8") as f:
        f.write("""---
name: 问题反馈
about: 代码跑不通 / 结果异常
title: "[BUG] "
labels: ["bug"]
assignees: ""
---

## 现象

## 复现步骤
1. 

## 环境
- 系统：
- Python：
- torch：
- 是否 CUDA：

## 已尝试
""")

    print(f"已生成 {len(paths)} 个 issue -> {OUT_DIR}")
    print(f"汇总 -> {allp}")


if __name__ == "__main__":
    main()