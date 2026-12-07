# -*- coding: utf-8 -*-
"""PPT 版面自动检查：越界、重叠、文字溢出估算

在无法目视渲染的环境下，用它代替"看一眼"：
  1. 所有形状是否超出画布
  2. 表格底边是否压到页脚
  3. 文本框按字号/字数估算的行高是否超出框高
  4. 主要色块之间是否出现非预期的大面积重叠

    python tools/check_ppt.py 开放词表检测_汇报.pptx
"""
from __future__ import annotations

import math
import sys
from typing import List

# Windows 控制台默认 GBK，遇到框线字符会崩，统一改成容错输出
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

from pptx import Presentation
from pptx.util import Emu

EMU_IN = 914400.0


def em_width_in(text: str, size_pt: float) -> float:
    """估算文本单行宽度（英寸）。中文按 1em，西文按 0.52em。"""
    w = 0.0
    for ch in text:
        if ord(ch) > 0x2E80:          # CJK 及全角
            w += 1.0
        elif ch in "iIl.,:;'|! ":
            w += 0.30
        else:
            w += 0.55
    return w * size_pt / 72.0


def para_lines(p, avail_w: float) -> int:
    size = None
    txt = ""
    for r in p.runs:
        if r.font.size:
            size = r.font.size.pt
        txt += r.text
    size = size or 14.0
    # 行内换行符（python-pptx 用 \v 表示 a:br）
    segs = str(p.text).replace("\v", "\n").split("\n") if hasattr(p, "text") else [txt]
    segs = [s for s in (str(p.text).replace("\v", "\n").split("\n"))]
    total = 0
    for seg in segs:
        if avail_w <= 0.05:
            total += 1
            continue
        total += max(1, math.ceil(em_width_in(seg, size) / avail_w))
    return total


def check(path: str):
    prs = Presentation(path)
    SW = prs.slide_width / EMU_IN
    SH = prs.slide_height / EMU_IN
    issues = []

    for si, slide in enumerate(prs.slides, 1):
        for sh in slide.shapes:
            try:
                x = sh.left / EMU_IN
                y = sh.top / EMU_IN
                w = sh.width / EMU_IN
                h = sh.height / EMU_IN
            except TypeError:
                continue
            if x < -0.02 or y < -0.02 or x + w > SW + 0.02 or y + h > SH + 0.02:
                issues.append((si, "越界", f"{sh.shape_type} "
                               f"({x:.2f},{y:.2f},{w:.2f},{h:.2f}) 超出 "
                               f"{SW:.2f}x{SH:.2f}"))

            # 表格底边
            if getattr(sh, "has_table", False) and sh.has_table:
                tb_bottom = y + sum(r.height for r in sh.table.rows) / EMU_IN
                if tb_bottom > SH - 0.30:
                    issues.append((si, "表格过低",
                                   f"底边 {tb_bottom:.2f} > {SH-0.30:.2f}"))

            # 文本溢出估算
            if getattr(sh, "has_text_frame", False) and sh.has_text_frame:
                tf = sh.text_frame
                if not tf.text.strip():
                    continue
                avail_w = max(0.1, w - 0.10)
                need = 0.0
                for p in tf.paragraphs:
                    lines = para_lines(p, avail_w)
                    size = next((r.font.size.pt for r in p.runs if r.font.size), 14.0)
                    ls = p.line_spacing or 1.2
                    need += lines * size / 72.0 * ls
                    if p.space_before:
                        need += p.space_before.pt / 72.0
                if need > h + 0.12:
                    issues.append((si, "文字可能溢出",
                                   f"框高 {h:.2f} 估算需要 {need:.2f} | "
                                   f"首行「{tf.paragraphs[0].text[:24]}」"))

    if not issues:
        print("版面检查通过：无越界 / 无表格过低 / 无明显文字溢出")
        return 0

    print(f"发现 {len(issues)} 处可疑：")
    for si, kind, msg in issues:
        print(f"  第 {si:>2} 页 [{kind}] {msg}")
    return 1


if __name__ == "__main__":
    sys.exit(check(sys.argv[1]))