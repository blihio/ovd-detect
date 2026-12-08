# -*- coding: utf-8 -*-
"""把 results/*/result.json 汇总成 Markdown 表格，直接粘进 PPT/报告。

    python tools/make_table.py results\\*
"""
import glob
import json
import os
import sys


def main(patterns):
    rows = []
    for pat in patterns:
        for p in glob.glob(os.path.join(pat, "result.json")):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            cfg = d["config"]
            m = d["metrics"]
            rows.append({
                "run": os.path.basename(os.path.dirname(p)),
                "mode": cfg.get("mode", ""),
                "detector": cfg.get("detector", ""),
                "prior": not cfg.get("no_prior", False),
                "caption": not cfg.get("no_caption", False),
                "mAP": m.get("mAP", 0),
                "common": m.get("mAP_common", 0),
                "rare": m.get("mAP_rare", 0),
                "n": d.get("num_images", 0),
                "lat": d.get("avg_latency_s", 0),
            })

    rows.sort(key=lambda r: -r["mAP"])

    # 相对 full 的 ΔmAP，直接对应 PPT 第 13 页消融表的「ΔmAP」列
    base = next((r["mAP"] for r in rows if r["run"] == "full"), None)

    head = ("| 配置 | mode | 检测器 | 先验 | 生成式 | mAP | mAP_common "
            "| mAP_rare | ΔmAP | 图像数 | 延迟(s) |")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [head, sep]
    for r in rows:
        delta = "—"
        if base is not None and r["run"] != "full":
            delta = f"{r['mAP'] - base:+.4f}"
        lines.append(
            f"| {r['run']} | {r['mode']} | {r['detector']} | "
            f"{'Y' if r['prior'] else 'N'} | {'Y' if r['caption'] else 'N'} | "
            f"{r['mAP']:.4f} | {r['common']:.4f} | {r['rare']:.4f} | "
            f"{delta} | {r['n']} | {r['lat']:.3f} |")

    out = "\n".join(lines)
    print(out)
    with open("results_table.md", "w", encoding="utf-8") as f:
        f.write(out + "\n")
    print("\n已写入 results_table.md")


if __name__ == "__main__":
    args = sys.argv[1:] or ["results"]
    main(args)