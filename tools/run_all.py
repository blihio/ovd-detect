# -*- coding: utf-8 -*-
"""一条命令跑完全部实验并汇总（issue #10）

    python tools/run_all.py --data data/testset/annotations.json
    python tools/run_all.py --data ... --only full,closed      # 只跑指定配置
    python tools/run_all.py --data ... --limit 20              # 小样本先试

按 EVAL_PROTOCOL 固定口径：阈值 0.30、IoU 0.5、同一份标注。
每个配置输出独立目录，最后汇总成 results_table.md。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

RUNS = [
    ("closed",          ["--mode", "closed", "--detector", "yolo"]),
    ("baseline_gdino",  ["--mode", "baseline", "--detector", "gdino"]),
    ("baseline_owlv2",  ["--mode", "baseline", "--detector", "owlv2"]),
    ("proposal",        ["--mode", "proposal"]),
    ("full",            ["--mode", "full"]),
    # 以下五行对应 PPT 第 13 页消融表
    ("ablate_nocaption", ["--mode", "full", "--no-caption"]),
    ("ablate_noprior",  ["--mode", "full", "--no-prior"]),
    ("add_canon",       ["--mode", "full", "--canon", "--canon-gt"]),
    ("add_preprocess",  ["--mode", "full", "--preprocess"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="", help="逗号分隔的配置名")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=3600, help="单个配置超时秒数")
    args = ap.parse_args()

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    todo = [r for r in RUNS if not only or r[0] in only]
    if not todo:
        print(f"没有匹配的配置。可选：{[r[0] for r in RUNS]}")
        return 1

    print(f"共 {len(todo)} 个配置，逐个执行\n")
    ok, failed = [], []
    for name, extra in todo:
        cmd = [sys.executable, "run_eval.py", "--data", args.data,
               "--out", f"{args.out}/{name}"] + extra
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print(f"--- {name} ---")
        print("  " + " ".join(cmd))
        t0 = time.time()
        try:
            r = subprocess.run(cmd, timeout=args.timeout)
            if r.returncode == 0:
                ok.append(name)
                print(f"  ✓ 完成，用时 {time.time()-t0:.1f}s\n")
            else:
                failed.append((name, f"exit={r.returncode}"))
                print(f"  ✗ 失败 exit={r.returncode}\n")
        except subprocess.TimeoutExpired:
            failed.append((name, "超时"))
            print(f"  ✗ 超时（>{args.timeout}s）\n")
        except Exception as e:
            failed.append((name, str(e)))
            print(f"  ✗ 异常 {e}\n")

    print("=" * 50)
    print(f"成功 {len(ok)}/{len(todo)}")
    if failed:
        for n, why in failed:
            print(f"  失败: {n} ({why})")

    # 汇总
    if ok:
        print("\n--- 汇总 ---")
        subprocess.run([sys.executable, "tools/make_table.py", f"{args.out}/*"])
    return 0


if __name__ == "__main__":
    sys.exit(main())