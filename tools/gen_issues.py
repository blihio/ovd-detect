# -*- coding: utf-8 -*-
"""生成 GitHub issue 文件（.github/issues/*.md）与汇总版

    python tools/gen_issues.py

每个 issue 带 YAML front matter（title / labels / assignee / estimate），
之后用 tools/create_issues.py 调用 gh CLI 批量创建。
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, ".github", "issues")
TPL_DIR = os.path.join(ROOT, ".github", "ISSUE_TEMPLATE")

ISSUES = [
    {
        "id": "01",
        "slug": "env-setup",
        "title": "[P0][基建] 环境搭建、权重下载与仓库初始化",
        "labels": ["P0", "infra"],
        "assignee": "A",
        "estimate": "0.5h",
        "body": """## 目标
让每个人在自己的电脑上能跑通单图推理，确认整条链路可用。

## 任务清单
- [ ] 克隆仓库并安装依赖 `pip install -r requirements.txt`
- [ ] 配置镜像：`pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`
- [ ] 配置 HuggingFace 镜像：`$env:HF_ENDPOINT="https://hf-mirror.com"`（每个新窗口都要设）
- [ ] 跑通逻辑自检 `python tests/smoke.py`，看到「全部纯逻辑自测通过」
- [ ] 下载并跑通 Grounding DINO tiny（约 700MB）
- [ ] 把耗时填到下方「实测记录」

## 验收标准
- [ ] 四人各自的环境都能跑出 `OK`
- [ ] 已知本机 GPU 为 MX450 / 2GB、torch 为 CPU 版，确认走 CPU 小模型路线

## 参考命令
```powershell
cd ovd-detect
python tests\\smoke.py
$env:HF_ENDPOINT="https://hf-mirror.com"
python -c "from PIL import Image; from ovd import OVDPipeline; import numpy as np; img=Image.fromarray((np.random.rand(480,640,3)*255).astype('uint8')); p=OVDPipeline(mode='baseline'); r,i=p.run(img,'检测图中的猫'); print('OK', len(r), i['timings'])"
```

## 实测记录
| 机器 | torch | 单图耗时 | 备注 |
|---|---|---|---|
| A |  |  |  |
| B |  |  |  |
| C |  |  |  |
| D |  |  |  |
""",
    },
    {
        "id": "02",
        "slug": "dataset",
        "title": "[P0][数据] 数据集构建：网络采集 + 批量整理 + 标注",
        "labels": ["P0", "data"],
        "assignee": "B",
        "estimate": "1.5h",
        "body": """## 目标
凑齐 100–120 张「任意场景 + 含生僻类别」的测试图并完成标注。
**不必现拍**，从网上找图并按需裁剪即可，但必须遵守 `docs/DATA_GUIDE.md` 的采集原则。

## 任务清单
- [ ] 全员各找 30 张图，放到 `data/raw/downloads/`（不要提交到 git）
- [ ] 覆盖 10 个生僻类别：示波器 / 消防栓 / 快递柜 / 空调外机 / 无人机 / 投影仪 / 白板 / 三脚架 / 灭火器 / 电烙铁
- [ ] 各场景均衡：教室、实验室、宿舍、校园街道、食堂
- [ ] 每人另找 3 张退化图（暗光、逆光、模糊、雨雾）给 issue #09 用
- [ ] 跑 `tools/prepare_images.py` 统一尺寸、去重、重命名
- [ ] 用 makesense.ai 标注，标签**英文**且与 `ovd/lexicon.py` 对齐
- [ ] 导出 COCO JSON，用 `tools/convert_coco.py` 转成本项目格式，`--rare` 填生僻类
- [ ] 抽 5 张做可视化自检，确认框和标签对得上

## 验收标准
- [ ] `data/testset/annotations.json` 存在，类别数 ≥ 15，图片数 ≥ 100
- [ ] `mAP_rare` 覆盖的类别 ≥ 5 个，每类标注框 ≥ 5 个
- [ ] 没有白底商品图（若有，需在报告说明）
- [ ] 随机抽检 5 张可视化无误

## 参考命令
```powershell
python tools\\prepare_images.py --src data\\raw\\downloads --dst data\\raw\\images --max-side 1280
python tools\\convert_coco.py --coco data\\raw\\labels.json --images data\\raw\\images --out data\\testset --copy --rare oscilloscope,"fire hydrant","parcel locker",drone,projector
python run_eval.py --data data\\testset\\annotations.json --mode full --limit 5 --out results\\_check --save-vis
```

## 备注
素材仅用于课程作业，不公开再分发；报告里注明图片来源。
""",
    },
    {
        "id": "03",
        "slug": "baselines",
        "title": "[P0][实验] 基线复现与单图耗时标定",
        "labels": ["P0", "experiment"],
        "assignee": "A",
        "estimate": "1.5h",
        "body": """## 目标
在正式跑本组方案之前，先把三类基线跑出来，既提供对比数字，也用来标定耗时、决定评测规模。

## 任务清单
- [ ] 先跑 3 张测时（`--limit 3`），记录单图耗时
- [ ] 若单图 > 5s，把评测集砍到 60 张，**所有方法统一用同一子集**
- [ ] 跑闭集反例 `--mode closed --detector yolo`
- [ ] 跑 `--mode baseline --detector gdino`
- [ ] 跑 `--mode baseline --detector owlv2`（跑不动可砍，有 gdino 一个基线也能讲）
- [ ] 汇总成表 `python tools/make_table.py results\\*`

## 验收标准
- [ ] `results/closed`、`results/baseline_gdino` 各有 `result.json`
- [ ] 闭集基线在自建类别上分数接近 0（这是汇报里最有力的一页）
- [ ] 有明确的「单图耗时」数字，供后面所有实验估时

## 参考命令
```powershell
python run_eval.py --data data\\testset\\annotations.json --mode baseline --limit 3 --out results\\_timeit
python run_eval.py --data data\\testset\\annotations.json --mode closed --detector yolo --out results\\closed
python run_eval.py --data data\\testset\\annotations.json --mode baseline --detector gdino --out results\\baseline_gdino
```

## 备注
`--mode closed` 依赖 ultralytics，装不上就跳过，用 baseline 也能说明闭集问题。
""",
    },
    {
        "id": "04",
        "slug": "prompt-parser",
        "title": "[P1][A] 提示词解析器：补全中文词表与属性约束过滤",
        "labels": ["P1", "module:A"],
        "assignee": "A",
        "estimate": "3h",
        "body": """## 目标
让「任意提示词」真正被解析成结构化查询，并在候选层面执行属性约束过滤（当前只做了属性抽取，尚未过滤）。

## 现状
`ovd/prompt_parser.py` 已能处理：多目标、属性、计数、关系、类别无关提示。
**缺口**：属性只被抽取，没有在检测后用于过滤；`ZH2EN` 词表约 100 词，覆盖不足。

## 任务清单
- [ ] 扩充 `ZH2EN` 到至少 200 个常见名词
- [ ] 新增 `filter_by_attributes(dets, image, target)`：用 CLIP 比较「带属性描述」与「属性替换」的相似度，剔除不满足属性约束的框
- [ ] 为属性过滤写单元测试（放 `tests/test_parser.py`）
- [ ] 设计「属性约束开关」消融：开/关各跑一次，记录 mAP 变化

## 验收标准
- [ ] `python tests/smoke.py` 仍全部通过
- [ ] 新增测试覆盖 ≥ 10 条提示词
- [ ] 产出属性约束消融的一行数字，写进 `results_table.md`

## 个人创新点（写进你的报告）
自由文本到结构化查询的解析 + 属性约束过滤，以及它对开放词表误检的抑制作用。
""",
    },
    {
        "id": "05",
        "slug": "proposals",
        "title": "[P1][B] 类无关提议：深度提议增强与经典方法对照",
        "labels": ["P1", "module:B"],
        "assignee": "B",
        "estimate": "4h",
        "body": """## 目标
提高候选框召回率，并给出「经典提议 vs. 深度提议」的对比实验，证明提议阶段是系统上限。

## 现状
`ovd/pipeline.py` 用「泛化提示驱动 Grounding DINO」生成提议，与检测器框合并去重。

## 任务清单
- [ ] 接入第二种提议来源：SAM 自动掩码 或 DINOv2 物体性（二选一即可）
- [ ] 实现经典提议对照：OpenCV 的 selective search / SLIC 超像素 + 区域合并
- [ ] 写一个提议召回率评估脚本：固定 IoU=0.5，算「GT 被任意提议框覆盖」的比例
- [ ] 对比表：提议方法 × 召回率 × 平均框数 × 耗时

## 验收标准
- [ ] 提议召回率对比表填满
- [ ] 明确回答：提议阶段是不是瓶颈？（漏框多少）
- [ ] `--mode proposal` 能跑通并优于仅用检测器框

## 个人创新点（写进你的报告）
经典提议与深度提议的混合策略，以及提议质量对下游命名的影响分析。
""",
    },
    {
        "id": "06",
        "slug": "lexicon-naming",
        "title": "[P1][C] 词表检索命名与置信度校准",
        "labels": ["P1", "module:C"],
        "assignee": "C",
        "estimate": "4h",
        "body": """## 目标
让「用 CLIP 给任意区域查名字」这一步可信、可校准。

## 现状
`ovd/naming.py::LexiconNamer` 已实现区域裁剪 → CLIP 图像编码 → 与词表文本嵌入算余弦相似度 → 取 top-k。
当前置信度用「top1 与 top2 的 margin 过 sigmoid」，是一个经验做法。

## 任务清单
- [ ] 调研并实现至少一种更严谨的校准：温度缩放 / 分位数归一化 / 等渗回归
- [ ] 对比不同校准下 mAP 与 unknown 判别质量（可画 reliability diagram）
- [ ] 扩展词表（当前 182 类），观察词表规模对精度与噪声的影响
- [ ] 处理同义词问题：`cup` / `mug` / `tumbler` 互相压制，尝试同义词合并或层级约束

## 验收标准
- [ ] 有校准前后的对比数字
- [ ] 有词表规模（如 100 / 182 / 500 类）的实验曲线或表格
- [ ] 同义词问题的改进方案与效果

## 个人创新点（写进你的报告）
检索式命名的置信度校准方法，以及词表规模—精度权衡的量化分析。
""",
    },
    {
        "id": "07",
        "slug": "caption-prior",
        "title": "[P1][C] 生成式命名与场景上下文先验接入",
        "labels": ["P1", "module:C"],
        "assignee": "C",
        "estimate": "3h",
        "body": """## 目标
把「叫不出名字时也能给出说法」和「先看懂场景再缩小词表」两件事做实。

## 现状
`CaptionNamer` 用 BLIP 给区域出描述；`ContextPrior` 用手写场景常识表缩小词表。
两者都能跑，但：BLIP 在 CPU 上较慢；场景表只覆盖 8 个场景。

## 任务清单
- [ ] 优化生成式命名：限制只对 top-20 提议框跑 BLIP，控制耗时
- [ ] 从描述中抽取名词短语，与词表对齐（当前是子串匹配，比较粗糙）
- [ ] 扩展 `SCENE_HINTS` 到 15+ 场景，或改用 VLM/LLM 生成候选（可选）
- [ ] 消融：开/关上下文先验，记录 mAP_rare 变化

## 验收标准
- [ ] 生成式命名的单独消融数字
- [ ] 上下文先验的单独消融数字，且能解释「为什么稀有类受益更大」
- [ ] 120 张图的完整流程耗时 ≤ 30 分钟（CPU）

## 个人创新点（写进你的报告）
「先生成、后验证」的命名策略，以及场景先验缩小词表对稀有类的增益。
""",
    },
    {
        "id": "08",
        "slug": "fusion",
        "title": "[P1][C] 证据融合与开放集拒识调参",
        "labels": ["P1", "module:C"],
        "assignee": "C",
        "estimate": "3h",
        "body": """## 目标
把四源证据融合调到最优，并给出「拒识阈值」的合理选择依据。

## 现状
`ovd/fusion.py::fuse_regions` 已实现：区域聚类 → 簇内按名字聚合 → noisy-OR → 一致性增益。
源权重当前是手工设的（detector 1.0 / lexicon 0.9 / caption 0.8）。

## 任务清单
- [ ] 网格搜索 `agreement_bonus`（0.05~0.30）与 `reject_threshold`（0.6~0.95）
- [ ] 画「阈值 — 召回/误检」曲线，选一个可辩护的工作点
- [ ] 对比三种融合策略：取最大 / 加权平均 / noisy-OR，用数字说明为什么选 noisy-OR
- [ ] 统计 unknown 判定的正确率（该拒的拒了，不该拒的没误拒）

## 验收标准
- [ ] 融合策略三方对比表
- [ ] 阈值选择有曲线支撑，而不是拍脑袋
- [ ] unknown 判定的定性案例（至少 3 个正确、3 个错误）

## 个人创新点（写进你的报告）
多源证据的噪声或融合 + 一致性增益，以及开放集拒识的工作点选择。
""",
    },
    {
        "id": "09",
        "slug": "robustness",
        "title": "[P2][D] 前端预处理与退化图像鲁棒性消融",
        "labels": ["P2", "module:D"],
        "assignee": "D",
        "estimate": "4h",
        "body": """## 目标
把课程里的图像增强方法用上，证明「任意场景」也包括退化场景。

## 任务清单
- [ ] 实现预处理模块 `ovd/preprocess.py`：去噪（中值/双边）、低照度增强（CLAHE / gamma）、去模糊（锐化或 Wiener）
- [ ] 在 `pipeline.py` 加开关 `--preprocess`
- [ ] 用 issue #02 收集的退化图子集单独评测
- [ ] 消融：无预处理 vs. 有预处理，在有退化图和无退化图上分别报数
- [ ] 频域方法对照（可选加分）：傅里叶域低通/高通对检测的影响

## 验收标准
- [ ] 预处理开关的前后对比数字（至少 mAP 一组）
- [ ] 明确说明预处理在什么情况下有帮助、什么情况下反而有害
- [ ] 有 2–3 张退化图的视觉对比

## 个人创新点（写进你的报告）
面向任意场景的图像增强前端，以及它对开放词表检测的影响分析。
""",
    },
    {
        "id": "10",
        "slug": "eval-summary",
        "title": "[P2][A] 批量评测、消融编排与结果汇总",
        "labels": ["P2", "experiment"],
        "assignee": "A",
        "estimate": "2h",
        "body": """## 目标
把所有实验串起来，一次跑完并产出可直接粘进 PPT 的表格。

## 任务清单
- [ ] 写 `tools/run_all.py`：一条命令按顺序跑全部配置（closed / baseline ×2 / proposal / full / 消融 ×3）
- [ ] 每个配置输出独立目录，自动汇总到 `results_table.md`
- [ ] 加入耗时统计与失败重试
- [ ] 把结果表里的「待填」替换成真实数字

## 验收标准
- [ ] `python tools/run_all.py` 能无人值守跑完全部实验
- [ ] `results_table.md` 含全部方法 × 全部指标
- [ ] 与各人单独跑出的数字一致

## 参考命令
```powershell
python tools\\make_table.py results\\*
```
""",
    },
    {
        "id": "11",
        "slug": "vis-failure",
        "title": "[P2][D] 可视化与失败案例分析",
        "labels": ["P2", "module:D"],
        "assignee": "D",
        "estimate": "2h",
        "body": """## 目标
产出汇报用的对比图和失败案例图。这一页往往比成功案例更加分。

## 任务清单
- [ ] 用 `ovd/visualize.py` 生成同一张图在 4 种模式下的并排对比
- [ ] 挑 10 张错得最离谱的图，按原因归类：类名歧义 / 小目标漏检 / 中文未登录词 / 重复框
- [ ] 每类选 1 张做放大标注图
- [ ] 写一段失败原因分析（放 `docs/FAILURE_ANALYSIS.md`）

## 验收标准
- [ ] `results/vis/` 有至少 6 张对比图
- [ ] 失败案例分 3 类以上，每类有图有解释
- [ ] 图里的中文标签正常显示（`visualize.py` 会找微软雅黑，找不到要手动指定）

## 参考命令
```powershell
python run_eval.py --data data\\testset\\annotations.json --mode full --limit 10 --out results\\vis --save-vis
```
""",
    },
    {
        "id": "12",
        "slug": "presentation",
        "title": "[P0][汇报] PPT 填充与试讲",
        "labels": ["P0", "deliverable"],
        "assignee": "A",
        "estimate": "3h",
        "body": """## 目标
把 16 页 PPT 从模板状态变成可讲状态，并完成一次计时试讲。

## 任务清单
- [ ] 打开 `开放词表检测_汇报.pptx`，替换封面组号与四人姓名
- [ ] 第 11、12 页所有「待填」替换成 `results_table.md` 里的真实数字
- [ ] 第 11 页补一句趋势结论（不能只有表格）
- [ ] 第 13 页失败案例换成自己的真实图片
- [ ] 每人认领 2–3 页，写自己的讲稿要点
- [ ] 计时试讲一次，控制在 15 分钟内

## 验收标准
- [ ] 全文搜索「待填」结果为 0
- [ ] 数字与 `results_table.md` 完全一致
- [ ] 试讲时长 ≤ 15 分钟
- [ ] 三个必答题能在 60 秒内答完（见下）

## 三个必被问的问题
1. 模型没见过的目标，你们怎么给出名字？
2. 没有标注数据，你们怎么训练？
3. 你们比现成模型好多少？为什么？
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
| 成员 | 重点模块 | 创新点 | 专属消融 |
|---|---|---|---|
| A | 提示词解析 / 系统集成 | 结构化查询解析 + 属性过滤 | 属性约束开关 |
| B | 类无关提议 / 数据 | 经典 + 深度混合提议 | 提议召回率对比 |
| C | 命名与融合 | noisy-OR 融合 + 一致性增益 | 逐源移除 |
| D | 预处理 / 鲁棒性 | 退化图像增强前端 | 预处理开关 |

## 任务清单
- [ ] 用 `课程报告模板.docx` 起稿
- [ ] 摘要写清**个人工作量**，不能只写小组工作
- [ ] 第 3 节代码描述必须具体到函数名，标明「本人编写」
- [ ] 每人独立的一组实验数字或分析，不共用同一张表
- [ ] 失败分析每人写不同案例
- [ ] 参考文献可重叠，但综述文字不得整段相同
- [ ] 组内互查一遍再交

## 验收标准
- [ ] 四份报告结构完整（摘要/绪论/方法/代码/实验/总结）
- [ ] 任意两人的实验表格不重复
- [ ] 每人都有「本人编写」的代码说明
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

    paths = []
    for it in ISSUES:
        fn = f"{it['id']}-{it['slug']}.md"
        p = os.path.join(OUT_DIR, fn)
        with open(p, "w", encoding="utf-8") as f:
            f.write(front_matter(it))
            f.write(it["body"])
        paths.append(p)

    # 汇总版：便于不装 gh 时手动逐个创建
    allp = os.path.join(ROOT, ".github", "ISSUES_ALL.md")
    with open(allp, "w", encoding="utf-8") as f:
        f.write("# 全部 Issue（手动创建用）\n\n")
        f.write("> 若未安装 gh CLI，可照此文件在 GitHub 网页上逐个新建。\n")
        f.write("> 标题、标签、指派人都已给出。\n\n---\n\n")
        for it in ISSUES:
            f.write(f"## {it['id']}. {it['title']}\n\n")
            f.write(f"- 标签：`{'`, `'.join(it['labels'])}`\n")
            f.write(f"- 指派：{it['assignee']}\n")
            f.write(f"- 预计：{it['estimate']}\n\n")
            f.write(it["body"])
            f.write("\n---\n\n")

    # issue 模板
    with open(os.path.join(TPL_DIR, "task.md"), "w", encoding="utf-8") as f:
        f.write("""---
name: 任务
about: 一个可交付的开发/实验任务
title: "[P?][模块] "
labels: ["P1"]
assignees: ""
---

## 目标
<!-- 一句话说清要达成什么 -->

## 现状
<!-- 现在做到哪一步，缺什么 -->

## 任务清单
- [ ] 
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
<!-- 报错信息或异常结果，贴完整 traceback -->

## 复现步骤
1. 
2. 

## 环境
- 系统：
- Python：
- torch：
- 是否有 GPU：

## 已尝试
<!-- 试过哪些方法，结果如何 -->
""")

    print(f"已生成 {len(paths)} 个 issue 文件 -> {OUT_DIR}")
    print(f"汇总文件 -> {allp}")


if __name__ == "__main__":
    main()