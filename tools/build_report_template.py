# -*- coding: utf-8 -*-
"""生成课程报告模板（Word）

    python tools/build_report_template.py --out 课程报告模板.docx

严格按课程 PPT 第 8 页的提纲组织：摘要 / 绪论 / 方法描述 / 代码描述 /
实验 / 总结，并在附录给出四人差异化写作指引（避免报告雷同被平分）。
"""
from __future__ import annotations

import argparse

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_CN = "宋体"
BODY_EN = "Times New Roman"
HEAD_CN = "黑体"
HINT = RGBColor(0x88, 0x88, 0x88)
DARK = RGBColor(0x1F, 0x2A, 0x37)
ACCENT = RGBColor(0x0F, 0x7A, 0x84)


def set_run(run, size=12, bold=False, color=DARK, cn=BODY_CN, en=BODY_EN):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = en
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)


def body(doc, text, size=12, indent=True, color=DARK, space_after=6, cn=BODY_CN):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    r = p.add_run(text)
    set_run(r, size, False, color, cn=cn)
    return p


def hint(doc, text):
    """灰色提示文字，写完删掉。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.first_line_indent = Pt(24)
    r = p.add_run("【填写提示】" + text)
    set_run(r, 10.5, False, HINT, cn="楷体")
    r.font.italic = True
    return p


def heading(doc, text, level=1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(16 if level == 1 else 10)
    pf.space_after = Pt(8)
    r = p.add_run(text)
    if level == 1:
        set_run(r, 16, True, DARK, cn=HEAD_CN)
    else:
        set_run(r, 13.5, True, DARK, cn=HEAD_CN)
    return p


def build(out_path):
    doc = Document()

    # 页面设置：A4，常规页边距
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(3.0)

    # 正文默认样式
    style = doc.styles["Normal"]
    style.font.name = BODY_EN
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_CN)

    # ---------------------------------------------------------------- 标题
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(60)
    r = p.add_run("图像分析与工程实践")
    set_run(r, 26, True, DARK, cn=HEAD_CN)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("课 程 报 告")
    set_run(r, 26, True, DARK, cn=HEAD_CN)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(70)
    r = p.add_run("开放词表目标检测：面向任意场景与任意类别的检测系统")
    set_run(r, 15, True, ACCENT, cn=HEAD_CN)

    # 信息栏（无边框表格）
    info = [
        ("第　　X　　组", ""),
        ("姓　　名", ""),
        ("学　　号", ""),
        ("专业方向", ""),
        ("组内分工", ""),
        ("完成日期", "2026 年 12 月"),
    ]
    t = doc.add_table(rows=len(info), cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, (k, v) in enumerate(info):
        t.columns[0].width = Cm(4.0)
        t.columns[1].width = Cm(7.0)
        c0, c1 = t.cell(i, 0), t.cell(i, 1)
        c0.width = Cm(4.0)
        c1.width = Cm(7.0)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r0 = p0.add_run(k + "：")
        set_run(r0, 12, True, DARK)
        p1 = c1.paragraphs[0]
        r1 = p1.add_run(v or "　　　　　　　　　")
        set_run(r1, 12, False, DARK)
        # 下划线
        r1.font.underline = True

    doc.add_page_break()

    # ---------------------------------------------------------------- 摘要
    heading(doc, "摘　要")
    hint(doc, "150–250 字，一段话讲清四件事：处理什么问题、用了什么算法、"
              "你个人做了什么、实验结论是什么。不要写背景铺垫。")
    body(doc, "本文针对「输入任意图像与任意文本提示，检测图中全部目标」这一任务，"
              "提出了一种基于定位–识别解耦的开放词表目标检测方案。"
              "该方法将检测分解为类无关候选生成与多源开放词表命名两个阶段，"
              "通过噪声或模型融合词表检索、生成式描述与场景上下文先验三类证据，"
              "并对证据不足的候选执行开放集拒识。在自建的 120 幅多场景数据集上，"
              "本方案相比闭集检测器与单一开放词表基线在稀有类别上的检测精度"
              "提升了 ______ 个百分点。实验表明，______。"
              "本人负责 ______ 模块，独立实现了 ______ 部分代码，"
              "并针对 ______ 问题提出了 ______ 改进。")

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run("关键词：")
    set_run(r, 12, True, DARK)
    r2 = p.add_run("开放词表检测；类无关提议；视觉语言对齐；证据融合；开放集识别")
    set_run(r2, 12, False, DARK)

    # ---------------------------------------------------------------- 1 绪论
    heading(doc, "1　绪论")
    hint(doc, "说明问题的由来与难点的本质，再综述常见方法及其缺陷，"
              "最后明确「本报告做了什么、你个人做了什么」。这一节考察你读了多少文献。")

    heading(doc, "1.1　问题背景与难点", 2)
    hint(doc, "把三个难点讲透：任意场景、任意类别、无标注数据。"
              "重点解释为什么常规监督检测范式在这三者同时成立时必然失效。")
    body(doc, "常规目标检测器在训练阶段固定类别集合，分类头的输出维度与类别数绑定，"
              "因此无法表达训练集之外的类别；同时其性能依赖与训练集同分布的数据，"
              "在未见场景下显著退化。当上述两类约束叠加、且无法获取标注数据时，"
              "传统范式面临根本性困难。")

    heading(doc, "1.2　相关工作", 2)
    hint(doc, "按三条线索综述：①开放词表检测（ViLD、OWL-ViT、GLIP、Grounding DINO、"
              "OWLv2、YOLO-World、YOLOE）；②开放端检测与未知目标命名（GenerateU、"
              "Open-Det）；③类无关提议（SAM、DINOv2）。每类方法写清思路与局限。")
    body(doc, "开放词表检测将类别识别建模为区域表征与文本表征的匹配问题，"
              "代表性工作包括 GLIP、Grounding DINO 与 OWLv2 等。"
              "此类方法的共同局限在于其文本塔的概念覆盖范围有限，"
              "对生僻类别与细粒度类别仍然失效；开放端检测则进一步要求模型直接生成类别名，"
              "但现有方法依赖大规模数据训练且收敛较慢。")

    heading(doc, "1.3　本报告工作与个人贡献", 2)
    hint(doc, "明确写出：你自己编写了哪部分程序、在哪个方面做了改进、"
              "改进的效果如何。这一条是评分要点，必须具体到函数或模块名。")
    body(doc, "本报告的主要工作包括三点：……。"
              "本人独立完成了 ______ 模块的设计与实现（对应代码文件 ______ 中的 "
              "______ 函数），并提出了 ______ 改进，该改进使 ______ 指标提升了 ______。")

    # ---------------------------------------------------------------- 2 方法
    heading(doc, "2　方法描述")
    hint(doc, "按「总体框架 → 各模块 → 融合与拒识」展开。要给出结构图、关键公式、"
              "模块功能说明与伪代码。这一节是报告的技术主体。")

    heading(doc, "2.1　总体框架", 2)
    body(doc, "本方法将检测任务分解为提示词解析、类无关候选生成、多源开放词表命名、"
              "证据融合与拒识四个阶段。其中第一阶段将自由文本提示解析为结构化查询，"
              "第二、三阶段分别解决「在哪里」与「是什么」，"
              "第四阶段完成跨源证据融合与不确定性判定。整体流程如图 1 所示。")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("图 1　系统总体框架图")
    set_run(r, 10.5, False, HINT, cn="楷体")

    heading(doc, "2.2　提示词解析", 2)
    body(doc, "设输入提示词为 p，解析器将其映射为结构化查询 q = (n, A, R, c)，"
              "其中 n 为目标名词，A 为属性约束集合，R 为空间或语义关系，c 为数量约束。"
              "解析采用规则匹配结合词典查表的方式实现，兼顾可解释性与离线可用性。")

    heading(doc, "2.3　类无关候选生成", 2)
    body(doc, "候选生成仅依赖物体性而非类别语义，因此对域偏移不敏感。"
              "具体采用……（说明所选提议方法与参数）。")

    heading(doc, "2.4　多源开放词表命名", 2)
    body(doc, "对每个候选区域 b，分别获取四类证据：词表检索得分、生成式描述、"
              "场景上下文先验与检测器输出。词表检索通过计算区域表征与词表文本表征的"
              "余弦相似度实现，形式化地，区域 i 属于类别 l 的证据为 "
              "s_i,l = cos(f_I(b_i), f_T(l))·τ，其中 τ 为温度系数。")

    heading(doc, "2.5　证据融合与开放集拒识", 2)
    body(doc, "将各源证据视为相互独立的判断，采用噪声或模型融合："
              "P = 1 − Π_s (1 − p_s)，并乘以一致性增益 (1 + β(V − 1))，"
              "其中 V 为支撑源数量。当融合置信度低于阈值时，"
              "该候选被标记为 unknown 并输出属性化描述，而非强行赋予类别名。")
    hint(doc, "如果你对融合策略做了改进（比如分源温度校准、层级词表约束），"
              "务必单独设一小节写清楚动机、做法与效果。")

    heading(doc, "2.6　伪代码", 2)
    hint(doc, "给出核心流程的伪代码，5–15 行即可，不要贴完整源码。")

    # ---------------------------------------------------------------- 3 代码
    heading(doc, "3　代码描述")
    hint(doc, "按「主要函数 → 函数功能 → 重点描述个人编写部分」展开。"
              "建议做成表格：文件名 / 函数名 / 功能 / 是否本人编写。"
              "这一节是老师判断你是否真动手的地方，不要敷衍。")

    data = [
        ["文件", "函数 / 类", "功能", "本人编写"],
        ["ovd/prompt_parser.py", "parse()", "自由文本解析为结构化查询", "是"],
        ["ovd/prompt_parser.py", "_extract_attrs()", "属性抽取", "是"],
        ["ovd/detectors.py", "GroundingDinoDetector", "基座检测器封装", "否"],
        ["ovd/naming.py", "LexiconNamer", "词表检索命名", "是"],
        ["ovd/fusion.py", "fuse_regions()", "多源区域融合", "是"],
        ["ovd/fusion.py", "reject_unknown()", "开放集拒识", "是"],
        ["ovd/metrics.py", "average_precision()", "VOC-AP 计算", "是"],
    ]
    t = doc.add_table(rows=len(data), cols=4)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Cm(4.4), Cm(4.0), Cm(6.0), Cm(1.8)]
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = widths[j]
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(val)
            set_run(r, 10.5, bold=(i == 0))

    heading(doc, "3.1　个人编写部分详解", 2)
    hint(doc, "挑 2–3 个你写的函数，讲清楚输入输出、关键实现、为什么这么写、"
              "遇到过什么 bug 怎么解决的。写细节，别写空话。")

    # ---------------------------------------------------------------- 4 实验
    heading(doc, "4　实验")
    heading(doc, "4.1　实验设置", 2)
    body(doc, "数据集：自建多场景数据集 120 幅，覆盖教室、实验室、宿舍、校园街道与食堂，"
              "标注类别 ______ 个，其中稀有类别 ______ 个。"
              "评价指标：mAP@0.5、mAP_rare 与单图推理延迟。"
              "对比方法：闭集 YOLOv8、Grounding DINO、OWLv2 与本方案。")

    heading(doc, "4.2　主要结果", 2)
    hint(doc, "给出主表，并用一段话解释「为什么是这个结果」。"
              "重点强调闭集方法的失败与稀有类上的增益。")

    data2 = [
        ["方法", "mAP@0.5", "mAP_common", "mAP_rare", "延迟(s)"],
        ["YOLOv8（闭集）", "", "", "", ""],
        ["Grounding DINO", "", "", "", ""],
        ["OWLv2", "", "", "", ""],
        ["本方案", "", "", "", ""],
    ]
    t = doc.add_table(rows=len(data2), cols=5)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(data2):
        for j, val in enumerate(row):
            p = t.cell(i, j).paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val or ("" if i == 0 else "—"))
            set_run(r, 10.5, bold=(i == 0))

    heading(doc, "4.3　消融实验", 2)
    hint(doc, "逐个去掉模块，观察 mAP_rare 的变化。结论要能回扣设计动机，"
              "而不是简单说「加了更好」。")

    heading(doc, "4.4　失败案例与参数分析", 2)
    hint(doc, "挑 3 个典型失败案例，分析原因（类名歧义、小目标、中文未登录词等）。"
              "再分析阈值与性能的关系：阈值过高漏检、过低误检。"
              "这一节往往是拉开分数的地方。")

    # ---------------------------------------------------------------- 5 总结
    heading(doc, "5　总结")
    hint(doc, "三段：做了什么、得到了什么结论、还有什么没解决。"
              "不要重复摘要，要给出反思性的判断。")
    body(doc, "本文围绕开放词表目标检测展开，提出了定位与识别解耦的系统框架，"
              "并通过多源证据融合与开放集拒识缓解了任意类别下的命名不可靠问题。"
              "实验表明，______。本工作的局限在于 ______，"
              "后续可从 ______ 方向继续改进。")

    # ---------------------------------------------------------------- 参考文献
    heading(doc, "参考文献")
    hint(doc, "按 GB/T 7714 格式列出，建议 8–15 篇，以近三年顶会论文为主。")
    refs = [
        "[1] Li L H, Zhang P, Zhang H, et al. Grounding DINO: Marrying DINO with "
        "Grounded Pre-Training for Open-Set Object Detection[J]. arXiv:2303.05499, 2023.",
        "[2] Minderer M, Gritsenko A, Houlsby N. Scaling Open-Vocabulary Object "
        "Detection[J]. arXiv:2306.09683, 2023.",
        "[3] Wang A, Liu L, Chen H, et al. YOLOE: Real-Time Seeing Anything[C]. "
        "ICCV, 2025.",
        "[4] Minderer M, et al. Simple Open-Vocabulary Object Detection with "
        "Vision Transformers[C]. ECCV, 2022.",
        "[5] Kirillov A, Mintun E, Ravi N, et al. Segment Anything[C]. ICCV, 2023.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-24)
        r = p.add_run(ref)
        set_run(r, 10.5, False, DARK)

    # ---------------------------------------------------------------- 附录
    doc.add_page_break()
    heading(doc, "附录　四人差异化写作指引")
    p = doc.add_paragraph()
    r = p.add_run("说明：课程规则要求同一小组各成员报告必须有实质差别，"
                  "若两人内容差距较小则按报告分数平分。下表把差异点固定在"
                  "「模块归属 + 创新点 + 消融实验」三个维度，请各人只写自己那一行，"
                  "不要互相抄。")
    set_run(r, 10.5, False, HINT, cn="楷体")

    diff = [
        ["成员", "重点写的模块", "个人创新点", "必须给出的消融", "报告侧重"],
        ["A（组长）", "提示词解析、系统集成、评测框架",
         "自由文本到结构化查询的解析与属性约束过滤",
         "属性约束开关 / 提示词改写的影响", "系统设计与工程实现"],
        ["B", "类无关候选生成、数据构建",
         "经典提议与深度提议的混合策略及召回分析",
         "提议召回率、经典方法 vs. SAM", "定位模块与数据"],
        ["C", "开放词表命名、证据融合",
         "四源噪声或融合 + 一致性增益 + 拒识校准",
         "逐源移除后 mAP_rare 的变化", "命名与融合（技术核心）"],
        ["D", "图像预处理、鲁棒性、可视化",
         "退化图像前端增强；伪标签自训练蒸馏",
         "预处理开关、自训练前后对比", "鲁棒性与失败分析"],
    ]
    t = doc.add_table(rows=len(diff), cols=5)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(diff):
        for j, val in enumerate(row):
            p = t.cell(i, j).paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(val)
            set_run(r, 9.5, bold=(i == 0))

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    r = p.add_run("检查清单：")
    set_run(r, 11.5, True, DARK)
    for item in [
        "摘要里写清个人工作量，不要只写小组工作",
        "第 3 节代码描述中，本人编写部分必须具体到函数名",
        "每人都要有独立的一组实验数字或分析，不能共用一张表",
        "失败分析每人写不同的案例，不要复用",
        "参考文献可重叠，但综述文字不要整段相同",
        "全文查重前，先把组内互查一遍",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        r = p.add_run(item)
        set_run(r, 10.5, False, DARK)

    doc.save(out_path)
    print(f"已生成 {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="课程报告模板.docx")
    build(ap.parse_args().out)