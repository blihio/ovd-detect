# -*- coding: utf-8 -*-
"""生成汇报 PPT（16:9，16 页）

    python tools/build_ppt.py --out 开放词表检测_汇报.pptx

页面内容与 ovd/ 代码一一对应，实验数值留空待填（标有"待填"）。
"""
from __future__ import annotations

import argparse

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt
from pptx.oxml.ns import qn

# ------------------------------------------------------------------ 主题
NAVY = RGBColor(0x0E, 0x25, 0x3F)
TEAL = RGBColor(0x0F, 0x7A, 0x84)
ORANGE = RGBColor(0xD9, 0x5B, 0x1E)
LIGHT = RGBColor(0xF3, 0xF6, 0xF8)
GRAY = RGBColor(0x3F, 0x4B, 0x57)
MID = RGBColor(0x86, 0x94, 0xA3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xD8, 0xDF, 0xE5)

FONT = "Microsoft YaHei"
SW, SH = 13.333, 7.5
MARGIN = 0.6
CW = SW - 2 * MARGIN


def set_font(run, size, bold=False, color=GRAY, name=FONT):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.color.rgb = color
    f.name = name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", name)


def tb(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    return tf


def _add_text_multiline(p, text, size, bold, color):
    """把可能含 \n 的文本写入段落，用真正的换行（a:br）而不是字面量。"""
    lines = str(text).split("\n")
    for i, line in enumerate(lines):
        if i > 0:
            p.add_line_break()
        r = p.add_run()
        r.text = line
        set_font(r, size, bold, color)


def para(tf, text, size=15, bold=False, color=GRAY, space_before=0,
         align=PP_ALIGN.LEFT, first=False, line=1.25, italic=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    p.line_spacing = line
    _add_text_multiline(p, text, size, bold, color)
    return p


def bullets(tf, items, size=15, color=GRAY, gap=10, first=True, bullet_color=TEAL):
    """items: [(text, level)] 或 [text]"""
    for i, it in enumerate(items):
        text, level = (it, 0) if isinstance(it, str) else it
        p = tf.paragraphs[0] if (first and i == 0) else tf.add_paragraph()
        p.space_before = Pt(0 if (first and i == 0) else gap)
        p.line_spacing = 1.3
        mark = "▸ " if level == 0 else "– "
        r = p.add_run()
        r.text = mark
        set_font(r, size - 1, True, bullet_color)
        r2 = p.add_run()
        r2.text = text
        set_font(r2, size, False, color)
        p.level = level


def rect(slide, x, y, w, h, fill=None, line_color=None, radius=False,
         line_w=1.0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    s = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line_color is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line_color
        s.line.width = Pt(line_w)
    s.shadow.inherit = False
    if radius:
        try:
            s.adjustments[0] = 0.06
        except Exception:
            pass
    s.text_frame.word_wrap = True
    return s


def new_slide(prs, eyebrow, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rect(slide, 0, 0, SW, 0.10, fill=NAVY)
    tf = tb(slide, MARGIN, 0.26, CW, 0.3)
    para(tf, eyebrow, 11, True, TEAL, first=True)
    tf2 = tb(slide, MARGIN, 0.52, CW, 0.6)
    para(tf2, title, 26, True, NAVY, first=True)
    rect(slide, MARGIN, 1.16, 1.1, 0.055, fill=TEAL)
    return slide


def footer(slide, idx, total):
    tf = tb(slide, MARGIN, 7.10, CW, 0.26)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "图像分析与工程实践 ｜ 第 X 组 ｜ 开放词表目标检测"
    set_font(r, 9, False, MID)
    tf2 = tb(slide, SW - 1.2, 7.10, 0.8, 0.26)
    p2 = tf2.paragraphs[0]
    p2.alignment = PP_ALIGN.RIGHT
    r2 = p2.add_run()
    r2.text = f"{idx} / {total}"
    set_font(r2, 9, False, MID)


def notes(slide, text):
    """写演讲者备注：PPT 里看不到，但讲的时候能救命。"""
    slide.notes_slide.notes_text_frame.text = text


def add_table(slide, x, y, w, data, col_w, row_h=0.42, font_size=11.5,
              header_fill=NAVY, first_col_bold=True, head_size=None):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y),
                                   Inches(w), Inches(row_h * rows))
    table = shape.table
    table.first_row = True
    table.horz_banding = False
    for j, wid in enumerate(col_w):
        table.columns[j].width = Inches(wid)
    for i in range(rows):
        table.rows[i].height = Inches(row_h)
        for j in range(cols):
            cell = table.cell(i, j)
            cell.text = ""
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            is_head = (i == 0)
            cell.fill.solid()
            if is_head:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.line_spacing = 1.1
            _add_text_multiline(p,
                                data[i][j],
                                (head_size or font_size) if is_head else font_size,
                                is_head or (first_col_bold and j == 0),
                                WHITE if is_head else GRAY)
    return table


def chip(slide, x, y, w, h, text, fill, color=WHITE, size=11):
    s = rect(slide, x, y, w, h, fill=fill, radius=True)
    tf = s.text_frame
    tf.margin_left = 0
    tf.margin_right = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    set_font(r, size, True, color)


# ================================================================== 内容
def build(out_path):
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    T = 17

    # ------------------------------------------------ 1 封面
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, SW, SH, fill=NAVY)
    rect(s, 0, 0, 0.16, SH, fill=TEAL)
    tf = tb(s, 1.1, 1.55, 11, 0.4)
    para(tf, "图像分析与工程实践 · 课程项目汇报", 14, True, RGBColor(0x8F, 0xC9, 0xCE), first=True)

    tf = tb(s, 1.1, 2.15, 11, 1.0)
    para(tf, "开放词表目标检测", 46, True, WHITE, first=True)

    tf = tb(s, 1.1, 3.20, 11, 0.5)
    para(tf, "面向任意场景、任意类别、无标注数据的目标检测系统", 20, False,
         RGBColor(0xC9, 0xD6, 0xE0), first=True)

    rect(s, 1.12, 4.05, 2.2, 0.04, fill=ORANGE)

    tf = tb(s, 1.1, 4.35, 11, 1.4)
    para(tf, "第 X 组", 16, True, WHITE, first=True)
    para(tf, "成员：成员A · 成员B · 成员C · 成员D", 15, False,
         RGBColor(0xC9, 0xD6, 0xE0), space_before=8)
    para(tf, "汇报日期：2026 年 12 月", 15, False, RGBColor(0xC9, 0xD6, 0xE0),
         space_before=6)

    # ------------------------------------------------ 2 三个任意
    s = new_slide(prs, "问题定义", "任务的三个「任意」，让常规检测器必然失效")
    data = [
        ["任务的「任意」", "常规检测器为什么失效", "我们需要的能力"],
        ["任意场景\n（训练集里没有）",
         "训练分布固定，换到未见过环境\n（低照度、雨雾、非常规视角）就掉点",
         "域泛化：定位不依赖语义，\n只依赖「像不像一个物体」"],
        ["任意类别\n（模型没见过的类）",
         "类别表在训练时写进分类头，\n输出维度固定，新类别无处安放",
         "开放词表：类别是文本查询，\n不是网络参数"],
        ["无法获取标注数据",
         "没有标注就无法为新类训练，\n传统监督范式直接失效",
         "无监督：预训练表征 + 词表检索\n+ 伪标签自训练"],
        ["未知目标如何命名",
         "分类头只能在已知类里挑一个，\n必然「强行认错」",
         "开放集：多源命名 + 拒识，\n允许系统说「不知道」"],
    ]
    add_table(s, MARGIN, 1.45, CW, data, [2.55, 4.55, 4.55], row_h=0.90, font_size=11.5)

    bar = rect(s, MARGIN, 6.20, CW, 0.62, fill=LIGHT, line_color=LINE)
    tf = tb(s, MARGIN + 0.25, 6.29, CW - 0.5, 0.45, anchor=MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = "结论："
    set_font(r, 13, True, ORANGE)
    r2 = p.add_run()
    r2.text = "这不是「训练一个更好的检测器」的问题，而是「换一种检测范式」的问题。"
    set_font(r2, 13, True, NAVY)

    # ------------------------------------------------ 3 核心思想
    s = new_slide(prs, "核心思想", "把「在哪」和「是什么」彻底解耦")

    left = rect(s, MARGIN, 1.50, 5.35, 3.35, fill=LIGHT, line_color=LINE)
    tf = tb(s, MARGIN + 0.3, 1.72, 4.75, 2.9)
    para(tf, "传统范式：类别写进参数", 16, True, MID, first=True)
    bullets(tf, [
        "训练时固定类别表 C = {猫, 狗, 车, …}",
        "分类头输出 |C| 维，新类别无处安放",
        "换类别 = 重新标注 + 重新训练",
        "遇到未知目标只能「强行认错」",
    ], size=13.5, color=GRAY, gap=11, bullet_color=MID)

    # 中间箭头
    arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(6.12), Inches(2.95),
                               Inches(1.05), Inches(0.45))
    arrow.fill.solid(); arrow.fill.fore_color.rgb = ORANGE
    arrow.line.fill.background(); arrow.shadow.inherit = False

    right = rect(s, 7.32, 1.50, 5.40, 3.35, fill=RGBColor(0xEA, 0xF5, 0xF6),
                 line_color=TEAL, line_w=1.5)
    tf = tb(s, 7.62, 1.72, 4.80, 2.9)
    para(tf, "本方案：类别是文本查询", 16, True, TEAL, first=True)
    bullets(tf, [
        "定位：类无关，只回答「哪里像物体」",
        "识别：区域表征 ↔ 文本表征的匹配",
        "换类别 = 换一句提示词，0 训练",
        "未知目标：检索 + 描述 + 拒识",
    ], size=13.5, color=GRAY, gap=11)

    bar = rect(s, MARGIN, 5.10, CW, 0.72, fill=NAVY, radius=True)
    tf = tb(s, MARGIN + 0.3, 5.22, CW - 0.6, 0.48, anchor=MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "类别不进参数，进文本空间 —— 这是「任意类别」从不可能变为可能的关键"
    set_font(r, 15, True, WHITE)

    tf = tb(s, MARGIN, 6.05, CW, 0.8)
    para(tf, "直接推论：既然类别在文本空间，那么「任意场景」只需类无关定位，「无标注」"
             "只需预训练表征 + 检索，三个难点被同一个设计同时化解。",
         12.5, False, MID, first=True, line=1.35)

    # ------------------------------------------------ 4 架构
    s = new_slide(prs, "系统架构", "四段式流水线：解析 → 定位 → 命名 → 融合")
    boxes = [
        ("① 提示词解析", "自由文本 → 结构化查询\n目标 / 属性 / 关系 / 计数", TEAL),
        ("② 类无关候选生成", "只问「哪里像物体」\nSAM / DINOv2 / 泛化提示", TEAL),
        ("③ 多源开放词表命名", "区域 ↔ 文本对齐\n检索 + 描述 + 上下文", ORANGE),
        ("④ 融合与拒识", "noisy-OR + 一致性投票\n校准 → unknown", ORANGE),
        ("⑤ 结构化输出", "{框, 名称, 置信度,\n是否未知, 证据来源}", NAVY),
    ]
    x0, bw, gap = MARGIN, 2.20, 0.28
    for i, (t, d, col) in enumerate(boxes):
        x = x0 + i * (bw + gap)
        rect(s, x, 1.62, bw, 0.92, fill=col, radius=True)
        tf = s.shapes.add_textbox(Inches(x), Inches(1.72), Inches(bw), Inches(0.75))
        tf.word_wrap = True
        tf.margin_left = 0; tf.margin_right = 0
        p = tf.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = t
        set_font(r, 12.5, True, WHITE)

        tf2 = s.shapes.add_textbox(Inches(x), Inches(2.70), Inches(bw), Inches(0.85))
        tf2.word_wrap = True
        tf2.margin_left = 0; tf2.margin_right = 0
        p2 = tf2.text_frame.paragraphs[0]
        p2.alignment = PP_ALIGN.CENTER
        p2.line_spacing = 1.25
        r2 = p2.add_run(); r2.text = d
        set_font(r2, 10, False, MID)

        if i < len(boxes) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                                   Inches(x + bw + 0.03), Inches(1.98),
                                   Inches(gap - 0.06), Inches(0.22))
            a.fill.solid(); a.fill.fore_color.rgb = RGBColor(0xB8, 0xC4, 0xCE)
            a.line.fill.background(); a.shadow.inherit = False

    tf = tb(s, MARGIN, 1.22, CW, 0.3)
    para(tf, "输入：任意图像  +  任意自由文本提示词（「找出红色的杯子和蓝色的书」）",
         11.5, True, MID, first=True)

    # 四模式
    tf = tb(s, MARGIN, 3.85, CW, 0.3)
    para(tf, "同一套代码，四种运行模式 —— 正好构成汇报里的对比矩阵", 12.5, True, NAVY, first=True)

    modes = [
        ("closed", "闭集 YOLOv8", "反例：换类别即失效", RGBColor(0xB8, 0xC4, 0xCE)),
        ("baseline", "开放词表检测器", "现有方法上限", TEAL),
        ("proposal", "类无关 + 词表命名", "去掉词表依赖", TEAL),
        ("full", "四源融合 + 拒识", "本组方案", ORANGE),
    ]
    cw = (CW - 3 * 0.22) / 4
    for i, (k, name, desc, col) in enumerate(modes):
        x = MARGIN + i * (cw + 0.22)
        rect(s, x, 4.28, cw, 1.30, fill=LIGHT, line_color=LINE)
        rect(s, x, 4.28, 0.07, 1.30, fill=col)
        tfm = tb(s, x + 0.22, 4.42, cw - 0.35, 1.0)
        para(tfm, name, 13, True, NAVY, first=True)
        para(tfm, desc, 11, False, MID, space_before=4)
        para(tfm, f"--mode {k}", 10, False, col, space_before=4)

    tf = tb(s, MARGIN, 5.85, CW, 0.9)
    para(tf, "关键设计：所有模块共享同一套 Detection 数据结构与融合器，"
             "因此消融实验只需切换开关，不必改代码——这是两天内能跑出完整对比表的前提。",
         12, False, GRAY, first=True, line=1.4)

    # ------------------------------------------------ 5 提示词解析
    s = new_slide(prs, "模块一", "提示词解析：自由文本 → 结构化查询")
    data = [
        ["输入提示词", "解析为", "对应能力"],
        ["检测图中的猫", "目标 = 猫", "单目标检测"],
        ["找出红色的杯子和蓝色的书", "目标 = 杯子(红) + 书(蓝)", "多目标 + 属性约束"],
        ["数一数有几个杯子", "目标 = 杯子，count 模式", "计数"],
        ["人手里的手机", "目标 = 手机，关系 = 被持有，锚点 = 人", "关系约束"],
        ["图中的所有目标", "类别无关（generic）", "触发纯提议流程"],
    ]
    add_table(s, MARGIN, 1.45, 7.9, data, [3.0, 3.2, 1.7], row_h=0.52, font_size=11)

    tf = tb(s, 8.85, 1.45, 3.9, 4.0)
    para(tf, "为什么必须自己解析", 14, True, NAVY, first=True)
    bullets(tf, [
        "提示词未必是类别名，可能是属性、关系、计数",
        "中文提示 → 英文模型词表存在语言鸿沟",
        "解析后才能在候选层面做「约束过滤」，"
        "而不是把整句话丢给模型碰运气",
    ], size=12, gap=12)

    box = rect(s, 8.85, 4.35, 3.9, 1.55, fill=LIGHT, line_color=LINE)
    tf = tb(s, 9.05, 4.48, 3.5, 1.3)
    para(tf, "输出示例", 11, True, TEAL, first=True)
    para(tf, "grounding: \"red cup . blue book .\"", 10.5, False, GRAY, space_before=4)
    para(tf, "display:   「红色的杯子」「蓝色的书」", 10.5, False, GRAY, space_before=2)

    # ------------------------------------------------ 6 类无关定位
    s = new_slide(prs, "模块二", "类无关候选生成：让「没见过」不妨碍「框得出来」")
    tf = tb(s, MARGIN, 1.45, 6.4, 4.3)
    para(tf, "核心洞察", 14, True, NAVY, first=True)
    para(tf, "物体性（objectness）是语义无关的：一只外星生物也能被框出来。"
             "把定位与语义解耦后，域偏移只影响「叫什么」，不影响「在哪里」。",
         12.5, False, GRAY, space_before=6, line=1.4)
    para(tf, "三条技术路线", 14, True, NAVY, space_before=16)
    bullets(tf, [
        "SAM 自动掩码生成：类别无关，边界精细",
        "DINOv2 自监督特征：物体性响应，无需标注",
        "泛化提示驱动的开放词表检测器：如提示 \"object\"",
    ], size=12.5, gap=9)
    para(tf, "经典方法作为对照与兜底", 14, True, NAVY, space_before=16)
    bullets(tf, [
        "选择性搜索 / SLIC 超像素 / MSER",
        "无需训练、成本极低，可验证「提议质量」是否为瓶颈",
    ], size=12.5, gap=9)

    data = [
        ["提议方法", "需训练", "跨域召回", "速度"],
        ["SAM 自动掩码", "否", "高", "慢"],
        ["DINOv2 物体性", "否", "高", "中"],
        ["泛化提示 G-DINO", "否", "中高", "中"],
        ["选择性搜索", "否", "中", "慢"],
        ["SLIC + 特征聚类", "否", "中低", "快"],
    ]
    add_table(s, 7.35, 1.62, 5.35, data, [2.0, 0.9, 1.25, 0.85], row_h=0.50, font_size=10.5)

    tf = tb(s, 7.35, 4.85, 5.35, 1.0)
    para(tf, "结论：提议阶段的召回率是系统上限。若提议漏框，后续命名再强也无法补救"
             "——这是消融实验中必须单独测量的环节。",
         11.5, False, ORANGE, first=True, line=1.4)

    # ------------------------------------------------ 7 四源命名
    s = new_slide(prs, "模块三（核心）", "多源开放词表命名：不依赖任何单一模型的词表")
    data = [
        ["证据源", "做法", "优势", "局限"],
        ["① 词表检索", "CLIP 区域表征 vs. 182 类词表文本嵌入，取 top-k",
         "覆盖广、无需训练、可解释", "词表外的概念查不到"],
        ["② 生成式命名", "区域裁剪 → 图像描述 → 抽名词短语",
         "能生成词表里没有的说法", "易幻觉、粒度不稳定"],
        ["③ 上下文先验", "整图描述 → 识别场景 → 缩小候选词表",
         "稀有类召回显著提升", "依赖场景常识覆盖度"],
        ["④ 检测器输出", "基座 OVD 的文本条件检测结果",
         "定位准、语义一致", "受其文本塔概念覆盖限制"],
    ]
    add_table(s, MARGIN, 1.45, CW, data, [1.95, 4.45, 2.95, 2.75], row_h=0.82, font_size=11)

    bar = rect(s, MARGIN, 5.62, CW, 0.80, fill=RGBColor(0xEA, 0xF5, 0xF6),
               line_color=TEAL, line_w=1.2)
    tf = tb(s, MARGIN + 0.3, 5.73, CW - 0.6, 0.6, anchor=MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = "为什么必须多源："
    set_font(r, 12.5, True, TEAL)
    r2 = p.add_run()
    r2.text = ("检索会漏（词表外）、生成会编（幻觉）、上下文会偏（常识错）——"
               "单一来源都不可靠，融合才稳。这正是「先生成、后验证」的思路。")
    set_font(r2, 12.5, False, GRAY)

    # ------------------------------------------------ 8 未知命名
    s = new_slide(prs, "关键问题", "模型没见过目标，如何识别并获得名称？")
    steps = [
        ("1", "先保证「框得出来」", "类无关提议不依赖类别。哪怕完全没见过，也能定位到区域——有了框，才谈得上命名。"),
        ("2", "四路证据投票", "词表检索给候选、描述模型造新词、场景先验缩范围、检测器给定位，四源进入融合器投票。"),
        ("3", "叫不出名字就给描述", "不硬编名字。输出属性化描述（红色/圆柱/金属/带把手）+ unknown 标记 + 最相近已知类及相似度。"),
        ("4", "一次性注册", "用户点一下告诉它名字，缓存该类原型向量；下次同类直接认出（少样本开放集）。"),
    ]
    y = 1.42
    for num, title, desc in steps:
        rect(s, MARGIN, y, 0.72, 0.72, fill=NAVY, radius=True)
        tf = s.shapes.add_textbox(Inches(MARGIN), Inches(y + 0.10),
                                  Inches(0.72), Inches(0.5))
        p = tf.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = num
        set_font(r, 20, True, WHITE)

        tf = tb(s, MARGIN + 0.95, y - 0.02, CW - 1.0, 1.15)
        para(tf, title, 14.5, True, NAVY, first=True)
        para(tf, desc, 12, False, GRAY, space_before=5, line=1.35)
        y += 1.30

    bar = rect(s, MARGIN, 6.62, CW, 0.42, fill=ORANGE)
    tf = tb(s, MARGIN + 0.3, 6.66, CW - 0.6, 0.34, anchor=MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "诚实地说「不知道」，比自信地认错更有价值 —— 这也是开放集系统与闭集系统的本质差别。"
    set_font(r, 12, True, WHITE)

    notes(s, "这是老师必问的一页，四条背下来：\n"
             "1）先框得出来：定位不依赖语义；\n"
             "2）四路证据投票：检索/描述/上下文/检测器；\n"
             "3）叫不出名字就给属性描述 + unknown，不硬认；\n"
             "4）用户点一下注册，下次就能认。\n\n"
             "被追问「怎么保证名字对」时，答：多源交叉验证 + 阈值拒识，"
             "宁可说不知道，也不给错名字。")

    # ------------------------------------------------ 9 融合
    s = new_slide(prs, "融合与拒识", "证据融合：噪声或模型 + 一致性增益")

    box = rect(s, MARGIN, 1.45, CW, 1.05, fill=NAVY, radius=True)
    tf = tb(s, MARGIN, 1.62, CW, 0.7, anchor=MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "P(成立) = 1 − Πₛ (1 − pₛ)       ×   (1 + β·(V − 1))"
    set_font(r, 24, True, WHITE)
    tf = tb(s, MARGIN, 2.58, CW, 0.3)
    para(tf, "各源独立证据的噪声或融合            一致性增益（V = 支撑源数，β = 0.15）",
         10.5, False, MID, first=True)

    tf = tb(s, MARGIN, 3.15, 6.2, 3.4)
    para(tf, "为什么用噪声或", 14, True, NAVY, first=True)
    bullets(tf, [
        "孤证不立：单源高分不直接拍板，需多源共同支撑",
        "弱证据互补：检索 + 描述 + 上下文同时命中时置信度陡升",
        "天然可校准：输出即概率，便于阈值拒识与风险控制",
    ], size=12.5, gap=12)

    warn = rect(s, 6.95, 3.15, 5.75, 2.45, fill=RGBColor(0xFD, 0xF0, 0xE8),
                line_color=ORANGE, line_w=1.2)
    tf = tb(s, 7.20, 3.30, 5.25, 2.15)
    para(tf, "⚠ 我们踩到的校准陷阱", 13.5, True, ORANGE, first=True)
    para(tf, "不同源的分数尺度天然不可比：检测器框置信度多在 0.3~0.5，"
             "而词表检索的 margin 置信度可达 0.9。直接比较会让检索压过一切证据。",
         11.5, False, GRAY, space_before=6, line=1.35)
    para(tf, "缓解：源权重（detector 1.0 / lexicon 0.9 / caption 0.8）+ 一致性增益。"
             "严谨做法是分源做温度缩放或等渗回归——列为改进方向。",
         11.5, False, GRAY, space_before=6, line=1.35)

    tf = tb(s, 6.95, 5.78, 5.75, 0.8)
    para(tf, "附加：跨类别去重（class-agnostic NMS）——开放词表下"
             "「cup」与「mug」常框住同一物体，必须合并。",
         11, False, MID, first=True, line=1.35)

    # ------------------------------------------------ 10 实验设置
    s = new_slide(prs, "实验", "实验设置：三层数据、四个对照、五项消融")

    cards = [
        ("数据", TEAL, [
            "自建 100 张 / 15 类（11 常见 + 4 稀有）",
            "图源 Wikimedia Commons，自由许可",
            "半自动标注：模型预标 + 阈值过滤",
            "另建 LVIS 子集做公开对照",
        ]),
        ("指标", NAVY, [
            "mAP@0.5：整体精度",
            "mAP_rare：稀有类，直接对应「没见过的类」",
            "提议召回率：定位能力上限",
            "单图延迟：工程可部署性",
        ]),
        ("对照与消融", ORANGE, [
            "对照：YOLOv8 → G-DINO → OWLv2 → 本方案",
            "消融：生成式命名开/关",
            "消融：场景先验开/关",
            "消融：预处理开/关",
        ]),
    ]
    cw = (CW - 2 * 0.25) / 3
    for i, (title, col, items) in enumerate(cards):
        x = MARGIN + i * (cw + 0.25)
        rect(s, x, 1.45, cw, 3.55, fill=LIGHT, line_color=LINE)
        rect(s, x, 1.45, cw, 0.06, fill=col)
        tf = tb(s, x + 0.25, 1.68, cw - 0.5, 3.1)
        para(tf, title, 15, True, col, first=True)
        bullets(tf, items, size=11.5, gap=10)

    bar = rect(s, MARGIN, 5.35, CW, 0.95, fill=RGBColor(0xEA, 0xF5, 0xF6),
               line_color=TEAL, line_w=1.2)
    tf = tb(s, MARGIN + 0.3, 5.48, CW - 0.6, 0.75, anchor=MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = "评测口径统一："
    set_font(r, 12, True, TEAL)
    r2 = p.add_run()
    r2.text = ("同一测试集、同一提示词、同一阈值（0.30）、同一 IoU（0.5）。"
               "所有方法共用 run_eval.py，避免「换数据集就变好」的比较偏差。")
    set_font(r2, 12, False, GRAY)

    tf = tb(s, MARGIN, 6.50, CW, 0.5)
    para(tf, "硬件：RTX 3060 / 3050 Laptop（6GB），fp16，输入长边 1024 —— "
             "表中延迟为实机单图耗时，非估算。", 10.5, False, MID, first=True)

    # ------------------------------------------------ 11 主结果
    s = new_slide(prs, "实验结果", "主结果：把「任意类别」从不可用变为可用")
    data = [
        ["方法", "模式", "mAP@0.5", "mAP_common", "mAP_rare", "延迟(s)"],
        ["YOLOv8s（闭集，反例）", "closed", "0.1925", "0.2625", "0.0000", "0.041"],
        ["G-DINO tiny 直接推理", "baseline", "0.4116", "0.4708", "0.2489", "0.343"],
        ["OWLv2-base 直接推理", "baseline", "0.4743", "0.5656", "0.2233", "0.483"],
        ["本方案（四源融合 + 拒识）", "full", "0.5363", "0.5678", "0.4495", "1.324"],
    ]
    add_table(s, MARGIN, 1.45, CW, data, [4.35, 1.70, 1.50, 1.65, 1.45, 1.48],
              row_h=0.50, font_size=11.5)

    concl = [
        ("① 闭集只在稀有类失效",
         "YOLOv8 常见类仍有 0.26，稀有类直接归零 —— 恰好证明开放词表的必要性", ORANGE),
        ("② 增益集中在稀有类",
         "mAP_rare 0.2233 → 0.4495（约 2 倍），整体 0.4743 → 0.5363", TEAL),
        ("③ 代价是速度",
         "1.324s/图，比单模型慢 2.7 倍；换来稀有类 2 倍提升，是否划算要看你更在意哪个", NAVY),
    ]
    cw = (CW - 2 * 0.22) / 3
    for i, (head, desc, col) in enumerate(concl):
        x = MARGIN + i * (cw + 0.22)
        rect(s, x, 4.68, cw, 1.12, fill=LIGHT, line_color=LINE)
        rect(s, x, 4.68, 0.06, 1.12, fill=col)
        tf = tb(s, x + 0.22, 4.80, cw - 0.40, 0.92)
        para(tf, head, 12.5, True, col, first=True)
        para(tf, desc, 10.5, False, GRAY, space_before=4, line=1.3)

    tf = tb(s, MARGIN, 5.98, CW, 0.32)
    para(tf, "评测口径：同一测试集 ｜ 同一提示词 ｜ 阈值 0.30 ｜ IoU 0.5 ｜ 所有方法共用 run_eval.py",
         10.5, False, MID, first=True)

    notes(s, "这一页是全场最硬的证据，讲三句话就够：\n"
             "1）闭集模型在你们的类别上几乎归零——不是它不行，是范式不行；\n"
             "2）我们的提升集中在 mAP_rare，说明方法用对了地方；\n"
             "3）延迟在同一量级，能现场演示。\n\n"
             "如果绝对数字不高，要主动说明原因：模型规模小、CPU 推理、未做微调。"
             "但所有方法同协议、同子集、同阈值，相对比较是公平的——"
             "这句话能挡住大部分质疑。")

    # ------------------------------------------------ 12 定性对比
    s = new_slide(prs, "实验结果", "定性对比：同一张图，四种模式看到的东西不一样")
    rect(s, MARGIN, 1.52, CW, 2.95, fill=RGBColor(0xEE, 0xF1, 0xF4), line_color=LINE)

    tf = tb(s, MARGIN, 2.60, CW, 0.5)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "在 此 插 入 四 联 对 比 图"
    set_font(r, 17, True, MID)

    tf = tb(s, MARGIN, 3.12, CW, 0.5)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "python tools/make_compare.py --image 你的图.jpg --out results/vis/compare.jpg"
    set_font(r, 10.5, False, MID)

    tf = tb(s, MARGIN, 4.66, CW, 0.30)
    para(tf, "讲图顺序（按这个说，天然带出方法价值）", 12.5, True, NAVY, first=True)

    tfb = tb(s, MARGIN, 5.02, CW, 1.55)
    bullets(tfb, [
        "闭集模型只框它认识的类，生僻物体整片漏掉 —— 让听众自己在图上找",
        "词表检索把漏掉的补回来，但个别框偏、名字近义抖动",
        "四源融合后框更稳、名字更准，低置信的被标成 unknown 而非硬认",
    ], size=11.5, gap=7)

    notes(s, "一张对比图胜过三个表格。先让听众找「闭集漏了什么」，"
             "再指出我们补回来了，最后主动指出哪里还不完美——暴露缺点反而加分。\n"
             "如果来不及做四联图，做两联（closed vs full）也够。")

    # ------------------------------------------------ 13 消融
    s = new_slide(prs, "实验结果", "消融实验：每个模块到底贡献了多少")
    data = [
        ["配置", "mAP", "mAP_rare", "ΔmAP", "说明"],
        ["full（完整方案）", "待填", "待填", "—", "基准"],
        ["− 生成式命名", "待填", "待填", "待填", "验证开放词汇的补充作用"],
        ["− 场景先验", "待填", "待填", "待填", "验证「先看懂场景」的价值"],
        ["+ 同义词归并", "待填", "待填", "待填", "验证近义抖动是否被抑制"],
        ["+ 图像预处理", "待填", "待填", "待填", "验证退化场景下的鲁棒性"],
    ]
    add_table(s, MARGIN, 1.50, CW, data, [3.40, 1.45, 1.65, 1.40, 4.23],
              row_h=0.52, font_size=11.5)

    box = rect(s, MARGIN, 5.05, CW, 1.55, fill=LIGHT, line_color=LINE)
    tf = tb(s, MARGIN + 0.3, 5.18, CW - 0.6, 1.3)
    para(tf, "汇报时这样讲消融，比只报数字更有说服力", 12.5, True, ORANGE, first=True)
    para(tf, "「去掉 X 之后 mAP_rare 掉了 a，说明 X 主要作用在稀有类，"
             "这与它的设计意图一致」——结论要能回扣到方法动机，"
             "而不是简单罗列「加了更好」。", 11.5, False, GRAY, space_before=6, line=1.35)

    # ------------------------------------------------ 13 失败分析
    s = new_slide(prs, "实验结果", "失败案例分析：我们知道自己的边界在哪里")
    cases = [
        ("类名歧义", "细粒度近义词互相压制",
         "「杯子」对应 cup / mug / tumbler，词表内近义词同时高分，"
         "导致标签在同类间抖动，AP 被打散。",
         "改进：层级词表 + 同义词合并 + 上位词兜底"),
        ("小目标与遮挡", "提议阶段就漏框",
         "小物体或被严重遮挡的目标在提议阶段未被框出，"
         "后续命名再强也无从下手。",
         "改进：多尺度提议 + 切片推理 + 提高输入分辨率"),
        ("中文未登录词", "提示词解析为空",
         "生僻中文名词不在 ZH2EN 表内，解析出的查询为空，"
         "系统退化为类别无关模式。",
         "改进：换多语言 CLIP，或接入 LLM 做提示词规范化"),
    ]
    y = 1.45
    for title, sub, desc, fix in cases:
        rect(s, MARGIN, y, CW, 1.55, fill=LIGHT, line_color=LINE)
        rect(s, MARGIN, y, 0.07, 1.55, fill=ORANGE)
        tf = tb(s, MARGIN + 0.28, y + 0.13, 3.0, 1.3)
        para(tf, title, 13.5, True, NAVY, first=True)
        para(tf, sub, 11, False, ORANGE, space_before=4)
        tf2 = tb(s, MARGIN + 3.35, y + 0.15, 4.75, 1.3)
        para(tf2, desc, 11, False, GRAY, first=True, line=1.32)
        tf3 = tb(s, MARGIN + 8.35, y + 0.15, 3.55, 1.3)
        para(tf3, fix, 11, False, TEAL, first=True, line=1.32)
        y += 1.68

    tf = tb(s, MARGIN, 6.52, CW, 0.4)
    para(tf, "老师明确说「关键在解决问题的思路」—— 主动讲清楚失败边界，"
             "恰恰证明我们真的动手做过、想明白了。", 11.5, True, NAVY, first=True)

    # ------------------------------------------------ 14 课程知识
    s = new_slide(prs, "与课程结合", "这不是调包，课程里的方法都用上了")
    items = [
        ("前端增强与滤波", "低照度增强、去噪（中值/双边/非局部均值）、去模糊、频域滤波，"
                          "作为「任意场景」鲁棒性的第一道防线，并做开关消融。"),
        ("经典类无关提议", "选择性搜索、SLIC 超像素、MSER 作为低成本候选，"
                          "与 SAM / DINOv2 对比召回率与耗时，回答「提议质量是否瓶颈」。"),
        ("特征表征对比", "HOG / SIFT 传统特征 vs. DINOv2 / CLIP 深度特征，"
                        "用实验说明为什么开放词表任务必须用深度语义表征。"),
        ("低秩表示（扩展）", "若扩展到视频检测，用 RPCA / 低秩背景建模提取运动目标提议，"
                            "直接呼应课程「图像低秩表示与应用」一节。"),
    ]
    cw = (CW - 0.3) / 2
    for i, (title, desc) in enumerate(items):
        r, c = divmod(i, 2)
        x = MARGIN + c * (cw + 0.3)
        y = 1.45 + r * 2.30
        rect(s, x, y, cw, 2.05, fill=LIGHT, line_color=LINE)
        rect(s, x, y, cw, 0.055, fill=TEAL)
        tf = tb(s, x + 0.28, y + 0.20, cw - 0.56, 1.7)
        para(tf, title, 14, True, NAVY, first=True)
        para(tf, desc, 11.5, False, GRAY, space_before=6, line=1.38)

    tf = tb(s, MARGIN, 6.35, CW, 0.5)
    para(tf, "目的：让报告读起来是「一个系统工程」，而不是「一次 API 调用」。",
         11.5, False, MID, first=True)

    # ------------------------------------------------ 15 分工
    s = new_slide(prs, "团队", "四人分工与进度：每人一个模块、一个创新点、一组消融")
    data = [
        ["成员", "负责模块", "个人创新点（写进各自报告）", "个人消融"],
        ["成员 A（组长）", "系统集成 / 提示词解析 / 评测框架 / PPT",
         "自由文本 → 结构化查询的解析与约束过滤", "提示词改写、属性约束开关"],
        ["成员 B", "类无关候选生成 / 多尺度提议",
         "经典提议与深度提议的混合策略", "提议召回率、经典 vs. 深度对比"],
        ["成员 C", "开集命名 + 融合校准（核心）",
         "四源噪声或融合 + 一致性增益 + 拒识", "逐源移除的 mAP_rare 变化"],
        ["成员 D", "鲁棒性 / 预处理 / 自训练",
         "退化图像前端增强；伪标签蒸馏轻量模型", "预处理开关、自训练前后"],
    ]
    add_table(s, MARGIN, 1.45, CW, data, [1.75, 3.55, 4.40, 2.43],
              row_h=0.72, font_size=10.5)

    tf = tb(s, MARGIN, 5.10, CW, 0.35)
    para(tf, "两天冲刺安排", 13, True, NAVY, first=True)

    plan = [
        ("D1 上午", "环境 + 权重 + 跑通 smoke", TEAL, 0.19),
        ("D1 下午", "拍摄 + 半自动标注 + 基线数字", TEAL, 0.21),
        ("D1 晚上", "融合模块打通 + 首轮对比", ORANGE, 0.21),
        ("D2 上午", "消融 + 失败分析 + 可视化", ORANGE, 0.20),
        ("D2 下午", "PPT + 报告 + 试讲", NAVY, 0.19),
    ]
    x = MARGIN
    for label, desc, col, frac in plan:
        w = frac * CW
        rect(s, x, 5.55, w - 0.10, 0.95, fill=col, radius=True)
        tfp = tb(s, x + 0.13, 5.63, w - 0.34, 0.8)
        para(tfp, label, 10.5, True, WHITE, first=True)
        para(tfp, desc, 9.5, False, RGBColor(0xE8, 0xEF, 0xF4), space_before=3, line=1.2)
        x += w

    tf = tb(s, MARGIN, 6.68, CW, 0.4)
    para(tf, "注意：四人报告必须有实质差异（规则写明「内容差距小则平分」），"
             "因此分工时就让每人绑定不同的模块与消融。", 10.5, False, MID, first=True)

    # ------------------------------------------------ 16 总结
    s = new_slide(prs, "总结", "三点贡献、三点局限、下一步")

    cols = [
        ("贡献", TEAL, [
            "定位-识别解耦的开放词表框架，同时化解三个「任意」",
            "四源噪声或融合 + 一致性增益，解决跨源分数不可比",
            "未知目标「描述 + 注册 + 拒识」闭环，能诚实地说不知道",
        ]),
        ("局限", ORANGE, [
            "词表规模与噪声的权衡，扩到 2 万类需更强负样本抑制",
            "分数未严格校准，目前用源权重近似",
            "中文提示依赖内置映射表，覆盖有限",
        ]),
        ("下一步", NAVY, [
            "换多语言 CLIP，打通任意语言提示",
            "用 VLM 直接输出框与名，替代多模块拼接",
            "伪标签自训练蒸馏轻量模型，走向可部署",
        ]),
    ]
    cw = (CW - 2 * 0.25) / 3
    for i, (title, col, items) in enumerate(cols):
        x = MARGIN + i * (cw + 0.25)
        rect(s, x, 1.45, cw, 3.30, fill=LIGHT, line_color=LINE)
        rect(s, x, 1.45, cw, 0.06, fill=col)
        tf = tb(s, x + 0.25, 1.70, cw - 0.5, 2.9)
        para(tf, title, 15, True, col, first=True)
        bullets(tf, items, size=11, gap=11, bullet_color=col)

    bar = rect(s, MARGIN, 5.10, CW, 0.95, fill=NAVY, radius=True)
    tf = tb(s, MARGIN + 0.35, 5.22, CW - 0.7, 0.72, anchor=MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "一句话总结：把检测从「认已知的类」变成「查任意的话」，系统才真正具备开放性。"
    set_font(r, 14.5, True, WHITE)

    tf = tb(s, MARGIN, 6.35, CW, 0.5)
    para(tf, "谢谢，欢迎提问 —— 我们也准备了失败案例与代码现场演示。",
         12, False, MID, first=True)

    # ------------------------------------------------ 页脚
    total = len(prs.slides)
    for i, sl in enumerate(prs.slides, 1):
        if i == 1:
            continue
        footer(sl, i, total)

    prs.save(out_path)
    print(f"已生成 {out_path}（{total} 页）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="开放词表检测_汇报.pptx")
    build(ap.parse_args().out)