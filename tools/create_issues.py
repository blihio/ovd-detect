# -*- coding: utf-8 -*-
"""用 gh CLI 批量创建 GitHub issue

前置：安装 GitHub CLI 并登录
    winget install --id GitHub.cli
    gh auth login

用法：
    # 先看看会创建什么，不真建
    python tools/create_issues.py --dry-run

    # 建立标签 + 全部 issue
    python tools/create_issues.py

    # 顺带把占位符 A/B/C/D 映射成真实 GitHub 用户名
    python tools/create_issues.py --map A=alice,B=bob,C=carol,D=dave

说明：
    仓库由 gh 自动识别（在 git 仓库目录内执行即可）。
    若未安装 gh，脚本会给出退路：用 .github/ISSUES_ALL.md 手动创建。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ISSUE_DIR = os.path.join(ROOT, ".github", "issues")

LABELS = [
    ("P0", "B60205", "必须完成，阻塞他人"),
    ("P1", "D93F0B", "核心功能"),
    ("P2", "FBCA04", "加分项，可延后"),
    ("infra", "1D76DB", "环境与基建"),
    ("data", "5319E7", "数据采集与标注"),
    ("experiment", "0E8A16", "实验与评测"),
    ("deliverable", "006B75", "汇报与报告"),
    ("bug", "D73A4A", "问题反馈"),
    ("gpu", "8B5CF6", "需要 GPU"),
    ("cpu", "6B7280", "普通笔记本即可"),
    ("module:A", "C2E0C6", "提示词解析 / 数据 / 汇总"),
    ("module:B", "BFD4F2", "类无关提议 / 基线"),
    ("module:C", "F9D0C4", "命名与融合"),
    ("module:D", "E4E669", "鲁棒性 / 可视化"),
]


def parse_front_matter(text: str):
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    head = text[3:end].strip()
    body = text[end + 4:].lstrip("\n")
    meta = {}
    for line in head.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        # 只有 labels 才是列表；标题里也含 "[P0]" 这种方括号，不能一律当列表解析
        if k == "labels" and v.startswith("[") and v.endswith("]"):
            try:
                meta[k] = json.loads(v.replace("'", '"'))
            except Exception:
                meta[k] = [x.strip().strip('"\'') for x in v[1:-1].split(",") if x.strip()]
        else:
            meta[k] = v
    return meta, body


def run(cmd, check=True, capture=True):
    return subprocess.run(cmd, check=check, text=True,
                          capture_output=capture, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--map", default="", help="A=alice,B=bob,C=carol,D=dave")
    ap.add_argument("--skip-labels", action="store_true")
    args = ap.parse_args()

    if not shutil.which("gh") and not args.dry_run:
        print("未检测到 gh CLI。两种选择：\n")
        print("  A) 安装后自动创建（推荐）：")
        print("     winget install --id GitHub.cli")
        print("     gh auth login")
        print("     python tools/create_issues.py\n")
        print("  B) 手动创建：打开 .github/ISSUES_ALL.md，")
        print("     照里面的标题/标签/正文在网页上逐个新建。\n")
        return 1

    if args.dry_run is False:
        try:
            run(["gh", "auth", "status"])
        except subprocess.CalledProcessError:
            print("gh 未登录，请先执行：gh auth login")
            return 1

    amap = {}
    if args.map:
        for pair in args.map.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                amap[k.strip()] = v.strip()

    # 1) 标签
    if not args.skip_labels and not args.dry_run:
        print("== 创建标签 ==")
        for name, color, desc in LABELS:
            r = run(["gh", "label", "create", name, "--color", color,
                     "--description", desc, "--force"], check=False)
            status = "ok" if r.returncode == 0 else "已存在/跳过"
            print(f"  {name:<10} {status}")

    # 2) issue
    files = sorted(glob.glob(os.path.join(ISSUE_DIR, "*.md")))
    if not files:
        print("没有找到 issue 文件，先跑 python tools/gen_issues.py")
        return 1

    created = 0
    for path in files:
        with open(path, encoding="utf-8") as f:
            meta, body = parse_front_matter(f.read())
        title = meta.get("title", os.path.basename(path))
        labels = meta.get("labels", [])
        if isinstance(labels, str):
            labels = [labels]
        owner = str(meta.get("assignee", "")).strip()
        assignee = amap.get(owner, "")

        cmd = ["gh", "issue", "create", "--title", title, "--body", body]
        for lb in labels:
            cmd += ["--label", lb]
        if assignee:
            cmd += ["--assignee", assignee]

        if args.dry_run:
            print(f"[dry-run] {title}  labels={labels} assignee={assignee or owner}")
            continue

        r = run(cmd, check=False)
        if r.returncode == 0:
            created += 1
            print(f"  已创建：{title}\n           {r.stdout.strip()}")
        else:
            print(f"  失败：{title}\n        {r.stderr.strip()}")

    if not args.dry_run:
        print(f"\n共创建 {created}/{len(files)} 个 issue")
    return 0


if __name__ == "__main__":
    sys.exit(main())