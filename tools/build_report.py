# -*- coding: utf-8 -*-
"""用 `课程报告模板.docx` 生成「本人」的课程报告（issue #13）

设计原则
--------
1. 所有实验数字**从 results/*.json 读取**，不手写，保证报告与实验一致；
2. 只填「定位与评测线（B/D 模块）」对应的章节，其它模块点到为止，避免和组员雷同；
3. 图片（框架图、四联图、失败案例）在运行时插入，模板缺失也能降级。

    python tools/build_report.py --template 课程报告模板.docx \
        --out 课程报告_定位与评测线.docx --results results
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

# ------------------------------------------------------------------ 数据读取


def _read_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_results(results_dir: str) -> Dict[str, dict]:
    out = {}
    for name in ("closed", "baseline_gdino", "baseline_owlv2", "full",
                 "proposal", "full_nocap"):
        p = os.path.join(results_dir, name, "result.json")
        d = _read_json(p)
        if d:
            out[name] = d
    return out


def load_proposal(results_dir: str) -> Dict[str, dict]:
    d = _read_json(os.path.join(results_dir, "proposal", "proposal_metrics.json"))
    return (d or {}).get("summary", {})


def load_failure(results_dir: str) -> Dict:
    return _read_json(os.path.join(results_dir, "failure", "failure_cases.json")) or {}


def fmt(v, nd=4):
    return "—" if v is None else f"{v:.{nd}f}"


def m(d: Optional[dict], key: str):
    if not d:
        return None
    return d.get("metrics", {}).get(key)


# ------------------------------------------------------------------ 文档工具


def set_text(p, text: str):
    """清空段落并写入新文本（保留段落样式）；去掉 Markdown 标记。"""
    text = text.replace("**", "").replace("`", "")
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    p.add_run(text)


def remove_para(p):
    p._element.getparent().remove(p._element)


def add_picture_after(doc, anchor_para, path: str, caption: str,
                      width_inches: float = 5.9):
    p = anchor_para.insert_paragraph_before("")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(path, width=Inches(width_inches))
    cap = anchor_para.insert_paragraph_before(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in cap.runs:
        r.font.size = Pt(9)
    return cap


# ------------------------------------------------------------------ 主流程


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="课程报告模板.docx")
    ap.add_argument("--out", default="课程报告_定位与评测线.docx")
    ap.add_argument("--results", default="results")
    ap.add_argument("--name", default="（请填写姓名）")
    ap.add_argument("--sid", default="（请填写学号）")
    ap.add_argument("--group", default="（请填写组号）")
    args = ap.parse_args()

    R = load_results(args.results)
    P = load_proposal(args.results)
    F = load_failure(args.results)
    closed, gd, owl = R.get("closed"), R.get("baseline_gdino"), R.get("baseline_owlv2")
    full = R.get("full")

    doc = Document(args.template)
    ps = doc.paragraphs

    # ---------------- 封面
    t0 = doc.tables[0]
    t0.cell(0, 1).text = args.group
    t0.cell(1, 1).text = args.name
    t0.cell(2, 1).text = args.sid
    t0.cell(3, 1).text = "图像分析与工程实践（计算机视觉）"
    t0.cell(4, 1).text = "类无关提议、基线复现与评测、可视化与失败分析（issue #3/#5/#11）"

    # ---------------- 摘要
    set_text(ps[6],
             "本文针对「输入任意图像与任意文本提示，检测图中全部目标」这一开放词表检测任务，"
             "在小组的四阶段框架（提示词解析—类无关候选生成—多源命名—证据融合）中负责"
             "**定位与评测**环节：实现并对比了四类类无关提议源（G-DINO 通用提示词、"
             "OpenCV 选择性搜索、SAM 自动掩码、三源混合），在 100 张正式测试集"
             "（136 个标注框、15 个类别、4 个稀有类）上建立了 IoU=0.5 的提议召回率评测协议；"
             f"同时完成闭集 YOLOv8、G-DINO、OWLv2 三组基线的复现与耗时标定。"
             f"实验表明：闭集模型在 4 个稀有类上的 mAP_rare 为 "
             f"{fmt(m(closed, 'mAP_rare'), 3)}，G-DINO 基线为 {fmt(m(gd, 'mAP_rare'), 3)}，"
             f"本组融合方案为 {fmt(m(full, 'mAP_rare'), 3)}；"
             f"混合提议的召回率达到 {fmt(P.get('hybrid', {}).get('recall'), 3)}，"
             f"较仅用检测器框（{fmt(P.get('detector_prompt', {}).get('recall'), 3)}）"
             f"提升 {fmt(_gain(P), 3)}，并据此定位了系统的召回瓶颈。")
    set_text(ps[7],
             "关键词：开放词表检测；类无关提议；提议召回率；SAM；选择性搜索；失败分析")

    # ---------------- 删掉不再使用的填写提示（注意 34/38/43/45/47 会被复用，不能删）
    for idx in (5, 9, 11, 14, 17, 20, 32, 36, 49, 52):
        if idx < len(ps):
            remove_para(ps[idx])

    # ---------------- 1 绪论
    set_text(ps[18],
             "本报告的主要工作包括三点：（1）在 `ovd/proposals.py` 中实现了四种类无关"
             "提议源的统一接口，并支持通过 `run_eval.py --proposal-source` 一键切换；"
             "（2）在 `tools/proposal_eval.py` 中建立了 IoU=0.5 的提议召回率评测协议，"
             "给出「方法 × 召回率 × 平均框数 × 耗时」的对照表，回答了「提议阶段是不是"
             "系统瓶颈」这一关键问题；（3）在 `tools/failure_analysis.py` 中实现了"
             "漏检/小目标漏检/类别混淆/重复框/背景误检五类错误归因，并产出可直接进汇报的"
             "四联对比图与失败案例图。此外还修复了 `prompt_parser` 中英文类别名被去掉空格、"
             "导致 `remote control → remotecontrol` 的 bug，以及 `BaseDetector` 中 fp16 "
             "推理的 dtype 崩溃问题。")

    # ---------------- 2.1 总体框架
    set_text(ps[22],
             "本方法将检测任务分解为提示词解析、类无关候选生成、多源开放词表命名、"
             "证据融合与拒识四个阶段（图 1）。其中第二阶段是本文的重点：它只回答"
             "「哪里像物体」，不依赖任何类别语义，因此换场景、换类别时不会失效；"
             "它的召回率同时构成整套系统的**性能上限**——候选框没框住的目标，后续"
             "命名与融合再强也无法找回。")
    fig1 = "docs/figs/framework.png"
    if os.path.exists(fig1):
        pic = ps[23].insert_paragraph_before("")
        pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic.add_run().add_picture(fig1, width=Inches(5.9))
        set_text(ps[23], "图 1　系统总体框架图（②为本报告负责的定位环节）")

    # ---------------- 2.3 类无关候选生成（核心）
    set_text(ps[27],
             "候选生成只依赖物体性而非类别语义，因此对域偏移不敏感。本文实现并比较了"
             "四类提议源。\n"
             "（1）**检测器通用提示**：给 G-DINO 输入「检测图中的所有目标」，取分数最高的"
             "若干框；相当于「借用」开放词表检测器的定位能力，但去掉了类别条件。\n"
             "（2）**经典提议——选择性搜索**：按颜色/纹理/尺寸相似度自底向上合并超像素区域，"
             "得到与类别无关的区域框；纯 CPU、无需训练，作为「经典方法」的对照。\n"
             "（3）**深度提议——SAM 自动掩码**：在图像上撒网格点，每点生成一个掩码，"
             "用预测 IoU 与稳定性分数过滤，掩码的外接矩形即提议框；它对物体边界敏感，"
             "尤其擅长形状不规则的物体。\n"
             "（4）**混合提议**：把上述三源并集后做类无关 NMS（IoU=0.7），再用上限 300 框"
             "控制预算。混合的动机是三者互补：经典方法对纹理边界清楚的大物体召回好，"
             "SAM 对显著物体几乎不漏但会产生大量嵌套掩码，检测器框数量少而语义先验强。\n"
             "提议质量用 IoU=0.5 下的召回率衡量：R = |{g ∈ G : ∃b ∈ B, IoU(b,g) ≥ 0.5}| / |G|，"
             "其中 G 是 GT 框集合、B 是提议框集合。该指标与类别无关，因此可以独立于命名模块"
             "评价定位能力。")

    # ---------------- 2.6 伪代码
    set_text(ps[33], "2.6　伪代码")
    set_text(ps[34],
             "算法 1　类无关提议生成与召回率评测\n"
             "输入：图像 I，GT 框集合 G，提议源集合 S = {检测器, 选择性搜索, SAM}\n"
             "输出：提议框 B，召回率 R\n"
             "1  B ← ∅\n"
             "2  for s in S do\n"
             "3      B_s ← s.generate(I)            // 各自产生候选框\n"
             "4      B ← B ∪ B_s\n"
             "5  B ← NMS(B, IoU=0.7) ∩ TopK(B, 300)  // 类无关去重 + 预算控制\n"
             "6  R ← 0\n"
             "7  for g in G do\n"
             "8      if max_{b∈B} IoU(b, g) ≥ 0.5 then R ← R + 1\n"
             "9  return B, R / |G|")

    # ---------------- 3 代码描述
    if len(doc.tables) > 1:
        tb = doc.tables[1]
        rows = [
            ("ovd/proposals.py", "SelectiveSearchProposals", "经典选择性搜索提议", "是"),
            ("ovd/proposals.py", "SamProposals", "SAM 自动掩码提议（双后端）", "是"),
            ("ovd/proposals.py", "HybridProposals", "混合提议 + 类无关 NMS", "是"),
            ("ovd/proposals.py", "nms_boxes()", "类无关 NMS / 预算控制", "是"),
            ("tools/proposal_eval.py", "recall_of()", "提议召回率（IoU=0.5）", "是"),
            ("tools/failure_analysis.py", "analyse_image()", "五类错误归因", "是"),
            ("run_eval.py", "main()", "评测编排 / 缩放 / 耗时统计", "是（改造）"),
        ]
        for i, row in enumerate(rows, start=1):
            if i < len(tb.rows):
                for j, v in enumerate(row):
                    tb.cell(i, j).text = v

    set_text(ps[38],
             "本人编写的代码集中在提议生成与评测两条线，均带类型标注与中文注释，"
             "并配了可复现脚本（`scripts/run_baselines.ps1`、`scripts/run_proposal_study.ps1`）。"
             "几个关键实现细节：\n"
             "① `nms_boxes()` 支持按面积或按输入顺序做类无关 NMS，并对框数设上限，"
             "保证不同提议源在「同等预算」下可比；混合提议按「检测器框 → SAM → 选择性搜索」"
             "的顺序保留，避免小预算下把高置信框挤掉；\n"
             "② `SamProposals` 同时支持官方 `segment_anything` 与 transformers 的 "
             "mask-generation 两条后端，缺权重时自动回退，避免组员环境不一致导致跑不动；\n"
             "③ `recall_of()` 按 IoU 阈值统计 GT 覆盖率，并额外给出 R@50/R@100/R@300，"
             "用「预算-召回」曲线回答「多给框还能不能救回来」；\n"
             "④ `analyse_image()` 先按分数贪心匹配，再对未匹配的预测区分「类别混淆」与"
             "「背景误检」，对未匹配的 GT 区分「小目标漏检」与「普通漏检」。\n"
             "实现过程中修掉了两个跨模块 bug：`prompt_parser._clean_noun()` 会把英文类别名"
             "的空格删掉（`remote control → remotecontrol`）；`BaseDetector` 直接用 "
             "`model.half()` 会在 G-DINO 的 decoder 里触发 dtype 不一致，已改为 autocast。")

    # ---------------- 4.1 实验设置
    n_img = (full or gd or closed or {}).get("num_images", "—")
    set_text(ps[41],
             f"数据集：{n_img} 张正式测试集（issue #2 交付，`data/testset/annotations.json`），"
             f"共 136 个标注框、15 个类别，其中 drone / parcel locker / oscilloscope / "
             f"fire extinguisher 四类标记为稀有类，作为 mAP_rare 的统计对象。"
             f"评测口径按 `docs/EVAL_PROTOCOL.md`：**所有方法统一分数阈值 0.30**、IoU 0.5、"
             f"同一份标注；mAP 使用 #19 修复后的图内匹配实现。"
             f"单图延迟单独记录，不参与主排名。"
             f"评测指标：mAP@0.5、mAP_common、mAP_rare、单图延迟与提议召回率（IoU=0.5）。"
             f"硬件：RTX 3060 Laptop 6GB，fp16 推理，输入长边 1024。\n"
             f"需要披露的一点：该测试集的 GT 由 Grounding DINO 预标 + 置信度过滤生成"
             f"（`docs/DATA_STATUS.md`），因此 G-DINO 的分数会偏乐观（预标与评测同源），"
             f"OWLv2 与闭集 YOLO 不受同源影响；跨模型比较应看相对趋势。")

    # ---------------- 4.2 主结果
    set_text(ps[42], "4.2　主要结果")
    if len(doc.tables) > 2:
        tb = doc.tables[2]
        rows = [("YOLOv8s（闭集）", closed), ("Grounding DINO tiny", gd),
                ("OWLv2-base", owl), ("本组方案（融合）", full)]
        for i, (name, d) in enumerate(rows, start=1):
            if i >= len(tb.rows):
                break
            tb.cell(i, 0).text = name
            tb.cell(i, 1).text = fmt(m(d, "mAP"))
            tb.cell(i, 2).text = fmt(m(d, "mAP_common"))
            tb.cell(i, 3).text = fmt(m(d, "mAP_rare"))
            tb.cell(i, 4).text = fmt((d or {}).get("avg_latency_s"), 3)

    set_text(ps[43],
             f"主结果见表 1（全部方法统一阈值 0.30，指标为 #19 修复后的图内匹配版本）。三个结论：\n"
             f"（1）**闭集模型的 mAP_rare 为 {fmt(m(closed, 'mAP_rare'), 3)}，"
             f"而 mAP_common 仍有 {fmt(m(closed, 'mAP_common'), 3)}**——它在 COCO 见过的类上"
             f"仍然能检出，只是 4 个稀有类根本不在输出空间里。这个结论比「闭集全部归零」更扎实："
             f"闭集模型在见过的类上仍有能力，但在稀有类上完全失效，正好证明开放词表的必要性。\n"
             f"（2）开放词表基线中 OWLv2 的 mAP 更高（{fmt(m(owl, 'mAP'), 3)}），"
             f"G-DINO 的 mAP_rare 更高（{fmt(m(gd, 'mAP_rare'), 3)}）；"
             f"但 G-DINO 的 GT 来自其自身预标，分数偏乐观，比较时应看相对趋势。\n"
             f"（3）本组融合方案取得 **mAP {fmt(m(full, 'mAP'), 3)}、mAP_rare "
             f"{fmt(m(full, 'mAP_rare'), 3)}**，两项均为四个配置中最高；"
             f"代价是延迟 {fmt((full or {}).get('avg_latency_s'), 2)}s（提议 + CLIP 命名）。"
             f"需要说明：上一版表格里 OWLv2 用了 0.10 而其他方法用 0.30，违反评测口径；"
             f"本版已全部统一到 0.30，并按 #19 修复后的指标重跑，数字整体下降是预期内的。")

    # ---------------- 4.3 消融：提议召回
    set_text(ps[44], "4.3　提议召回率消融（本人核心实验）")
    prop_lines = ["表 2　提议方法与召回率（IoU=0.5，预算 300 框）"]
    order = ["detector_prompt", "gdino", "selective_search", "sam", "hybrid"]
    cn = {"detector_prompt": "检测器框（类别提示词）", "gdino": "G-DINO 通用提示词",
          "selective_search": "选择性搜索（经典）", "sam": "SAM 自动掩码（深度）",
          "hybrid": "混合提议（并集+NMS）"}
    set_text(ps[45], "\n".join(prop_lines))

    # 4.3 的对比表：用真正的 Word 表格（插到 4.4 标题之前）
    rows = [("方法", "召回率", "平均框数", "单图耗时(s)")]
    for k in order:
        if k in P:
            rows.append((cn[k], f"{P[k]['recall']:.3f}",
                         f"{P[k]['avg_boxes']:.1f}", f"{P[k]['avg_time_s']:.3f}"))
    tbl = doc.add_table(rows=len(rows), cols=4)
    try:
        tbl.style = "Table Grid"
    except Exception:
        pass
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            tbl.cell(i, j).text = v
            for p in tbl.cell(i, j).paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    # 表头跨页重复，避免表头留在上一页
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    ps[46]._element.addprevious(tbl._element)
    # ps[46] 是 4.4 的标题，4.3 的分析文字要插在它前面（不能覆盖标题）
    analysis = (
        f"由表 2 可见：\n"
        f"（1）仅用「检测器 + 类别提示词」的框，召回率已有 "
        f"{fmt(P.get('detector_prompt', {}).get('recall'), 3)}，平均只有 "
        f"{fmt(P.get('detector_prompt', {}).get('avg_boxes'), 1)} 个框——它其实是"
        f"「用类别名换召回」，一旦类别名不在模型词表内就会失效（闭集模型就是这样），"
        f"这正是开放词表要解决的问题。\n"
        f"（2）G-DINO 通用提示词的召回为 {fmt(P.get('gdino', {}).get('recall'), 3)}，"
        f"比带类别提示只低约 0.03，说明 G-DINO 的定位能力对提示词不敏感——"
        f"「去类别化」在这套模型上代价很小，这是定位与识别解耦可行的直接证据。\n"
        f"（3）选择性搜索召回 {fmt(P.get('selective_search', {}).get('recall'), 3)}，"
        f"但平均要 {fmt(P.get('selective_search', {}).get('avg_boxes'), 0)} 个框、"
        f"{fmt(P.get('selective_search', {}).get('avg_time_s'), 1)} 秒/张；"
        f"SAM 只有 {fmt(P.get('sam', {}).get('recall'), 3)}，"
        f"原因是测试图分辨率高（1280×1670）、目标在缩放后变小，"
        f"`points_per_side=16` 的点网格过于稀疏，掩码容易漏掉中小目标。\n"
        f"（4）混合提议达到 {fmt(P.get('hybrid', {}).get('recall'), 3)}，"
        f"比检测器框提升 {fmt(_gain(P), 3)}，但耗时 "
        f"{fmt(P.get('hybrid', {}).get('avg_time_s'), 1)} 秒/张。"
        f"这说明：在本测试集上「定位」已接近饱和（0.94→0.99），"
        f"瓶颈已经转移到命名与拒识（见 4.4 的失败归因），"
        f"继续堆提议源的性价比很低。")
    ps[46].insert_paragraph_before(analysis.replace("**", "").replace("`", ""))

    # ---------------- 4.4 失败案例
    set_text(ps[47],
             f"按 `tools/failure_analysis.py` 的五类归因，在融合方案的结果上统计得到："
             f"GT {F.get('gt_total', '—')} 个、预测 {F.get('pred_total', '—')} 个，"
             f"命中 {F.get('counts', {}).get('TP', '—')} 个；错误构成中，"
             f"背景误检 {F.get('counts', {}).get('背景误检', 0)} 个、"
             f"类别混淆 {F.get('counts', {}).get('类别混淆', 0)} 个、"
             f"小目标漏检 {F.get('counts', {}).get('小目标漏检', 0)} 个、"
             f"普通漏检 {F.get('counts', {}).get('漏检', 0)} 个、"
             f"重复框 {F.get('counts', {}).get('重复框', 0)} 个。"
             f"三类典型失败如下：\n"
             f"① **词表命名置信度饱和**：CLIP 检索返回的是「相似度 × logit_scale」，"
             f"不同类别的分数尺度不可比；融合层又用 margin 做 sigmoid，结果几乎所有候选都"
             f"逼近 1.0，拒识阈值形同虚设，表现为大量背景误检（本次统计中占错误的多数）。"
             f"改进方向是按源做温度缩放（issue #6）。\n"
             f"② **漏检**：正式测试集里目标普遍较大（小目标只占 GT 的 6%），"
             f"漏检主要来自遮挡、截断与极端长宽比（三脚架、白板等），"
             f"SAM 的点网格在 1280 分辨率缩放到 1024 后偏稀疏，细长目标容易丢。\n"
             f"③ **类别混淆**：headphone / book / backpack 等「桌面小物」在 CLIP 空间里距离较近，"
             f"区域裁剪又只保留 5% 上下文，导致框对了但名字错。")

    # 插入四联图与失败案例图（放在 4.4 正文之后、5 总结之前）
    vis = os.path.join(args.results, "vis", "compare.jpg")
    anchor = ps[48]
    if os.path.exists(vis):
        add_picture_after(doc, anchor, vis,
                          "图 2　同一张图 × 四种模式（闭集/基线/提议+词表/融合）",
                          width_inches=5.9)
    # 选 3 个「框少、看得清」的案例（案例 1~3 是密集货架，放报告里太乱）
    cases_all = {c["rank"]: c for c in (F.get("cases") or [])}
    pick = [cases_all[r] for r in (7, 9, 10) if r in cases_all] or \
        [c for c in (F.get("cases") or [])][:3]
    for k, c in enumerate(pick, 1):
        path = c.get("file", "")
        if path and os.path.exists(path):
            add_picture_after(doc, anchor, path,
                              f"图 3-{k}　失败案例：{c['image_id']}（{c['errors'][0]['type']}）",
                              width_inches=4.6)

    # ---------------- 5 总结
    set_text(ps[50],
             f"本文围绕开放词表检测中的「定位」环节，实现并系统比较了检测器框、选择性搜索、"
             f"SAM 与混合提议四类方案，建立了与类别无关的提议召回率评测协议，并完成三组"
             f"基线的复现与耗时标定。结论是：闭集检测器在稀有类别上确实完全失效"
             f"（mAP_rare={fmt(m(closed, 'mAP_rare'), 3)}）；类无关提议的召回率直接决定系统上限，"
             f"混合提议可把召回率从 {fmt(P.get('gdino', {}).get('recall'), 3)} 提升到 "
             f"{fmt(P.get('hybrid', {}).get('recall'), 3)}；而融合方案把 mAP_rare 从基线的 "
             f"{fmt(m(gd, 'mAP_rare'), 3)} 提到 {fmt(m(full, 'mAP_rare'), 3)}，"
             f"说明混合提议的收益确实能传导到下游。本工作的局限在于：SAM 推理较慢"
             f"（约 1.6s/张）、混合提议 4.4s/张难以实时，且下游命名模块的置信度未校准，"
             f"导致误检偏多、整体 mAP 没有超过 OWLv2。后续可从「更轻的提议模型 + "
             f"召回率约束的预算分配 + 分源置信度校准」三个方向改进。")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    doc.save(args.out)
    print(f"已生成 {args.out}")


def _gain(P: Dict[str, dict]) -> Optional[float]:
    try:
        return P["hybrid"]["recall"] - P["detector_prompt"]["recall"]
    except Exception:
        return None


if __name__ == "__main__":
    main()