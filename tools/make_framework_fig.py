# -*- coding: utf-8 -*-
"""生成课程报告的「系统总体框架图」（图 1）

    python tools/make_framework_fig.py --out docs/figs/framework.png

不依赖 Graphviz：用 matplotlib 画四个阶段 + 箭头 + 关键数据流，中文字体用
Windows 自带的微软雅黑/黑体。
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TITLE_FS = 12.0
BODY_FS = 8.6


def box(ax, xy, w, h, title, lines, color):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.015,rounding_size=0.04",
                                linewidth=1.4, edgecolor=color,
                                facecolor=color + "18"))
    # 标题占顶部 0.26，正文从标题下方开始，避免两者重叠
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="center",
            fontsize=TITLE_FS, fontweight="bold", color=color)
    ax.plot([x + 0.08, x + w - 0.08], [y + h - 0.30, y + h - 0.30],
            color=color, linewidth=0.8, alpha=0.5)
    # 正文整体作为一个多行文本，交给 matplotlib 处理行距，避免手算坐标重叠
    ax.text(x + 0.09, y + h - 0.38, "\n".join(lines), ha="left", va="top",
            fontsize=BODY_FS, color="#222222", linespacing=1.75)


def arrow(ax, p1, p2, label="", color="#555555", label_dy=0.05):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=15,
                                 linewidth=1.5, color=color,
                                 shrinkA=1, shrinkB=1))
    if label:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + label_dy, label,
                ha="center", va="bottom", fontsize=8.5, color=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figs/framework.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(13.2, 6.6), dpi=200)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    W, H = 2.75, 1.85
    xs = [0.25, 3.55, 6.85, 10.15]
    y_top, y_bot = 4.15, 0.55

    box(ax, (xs[0], y_top), W, H, "① 提示词解析",
        ["自由文本 → 结构化查询", "目标 n / 属性 A / 关系 R", "数量 c；中文→英文映射"],
        "#2E86DE")
    box(ax, (xs[1], y_top), W, H, "② 类无关候选生成",
        ["G-DINO + 通用提示词", "选择性搜索（经典，CPU）", "SAM 自动掩码（深度）", "混合：并集 + 类无关 NMS"],
        "#E67E22")
    box(ax, (xs[2], y_top), W, H, "③ 多源开放词表命名",
        ["CLIP 词表检索", "BLIP 生成式描述", "场景上下文先验", "检测器自身输出"],
        "#16A085")
    box(ax, (xs[3], y_top), W, H, "④ 融合与拒识",
        ["区域聚类", "noisy-OR 证据融合", "一致性增益", "低置信 → unknown"],
        "#8E44AD")

    box(ax, (xs[0], y_bot), W, H, "输入",
        ["任意图像", "任意文本提示词", "不假设固定类别集"], "#7F8C8D")
    box(ax, (xs[1], y_bot), W, H, "评测协议",
        ["mAP@0.5 / mAP_common", "mAP_rare（长尾类）", "单图延迟", "提议召回率 IoU=0.5"],
        "#C0392B")
    box(ax, (xs[2], y_bot), W, H, "输出",
        ["类别名 + 框 + 置信度", "未知目标 → 属性化描述", "可视化与失败归因"], "#2980B9")
    box(ax, (xs[3], y_bot), W, H, "本人工作",
        ["issue #3 基线复现/耗时", "issue #5 提议召回实验", "issue #11 四联图/失败分析"],
        "#D35400")

    for i in range(3):
        arrow(ax, (xs[i] + W + 0.02, y_top + H / 2), (xs[i + 1] - 0.02, y_top + H / 2))
    ax.text(xs[1] - 0.9, y_top + H / 2 + 0.08, "候选框 B", fontsize=8.5, color="#555555")
    ax.text(xs[2] - 0.9, y_top + H / 2 + 0.08, "四类证据", fontsize=8.5, color="#555555")

    arrow(ax, (xs[0] + W / 2, y_bot + H + 0.02), (xs[0] + W / 2, y_top - 0.02))
    ax.text(xs[0] + W / 2 + 0.12, (y_bot + H + y_top) / 2, "图像 + 提示词",
            fontsize=8.5, color="#555555", rotation=90, va="center")
    arrow(ax, (xs[1] + W / 2, y_bot + H + 0.02), (xs[1] + W / 2, y_top - 0.02))
    ax.text(xs[1] + W / 2 + 0.12, (y_bot + H + y_top) / 2, "同一测试集",
            fontsize=8.5, color="#555555", rotation=90, va="center")
    arrow(ax, (xs[2] + W / 2, y_bot + H + 0.02), (xs[2] + W / 2, y_top - 0.02))
    arrow(ax, (xs[3] + W / 2, y_bot + H + 0.02), (xs[3] + W / 2, y_top - 0.02))
    ax.text(xs[3] + W / 2 + 0.12, (y_bot + H + y_top) / 2, "结果 / 图 / 文档",
            fontsize=8.5, color="#555555", rotation=90, va="center")

    ax.text(6.6, 6.45, "定位–识别解耦的开放词表检测框架",
            ha="center", va="top", fontsize=17, fontweight="bold", color="#111111")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", facecolor="white")
    print(f"已生成 {args.out}")


if __name__ == "__main__":
    main()