# -*- coding: utf-8 -*-
"""从 HuggingFace 镜像把整个模型仓库抓到本地目录（不依赖 hf 缓存）

    python tools/fetch_hf_repo.py --repo IDEA-Research/grounding-dino-tiny \
        --out data/raw/models/grounding-dino-tiny --connections 4

为什么不用 huggingface_hub 自带下载
----------------------------------
国内镜像单连接经常卡在 100~800KB/s 且会中途停住；本脚本对 >64MB 的文件用
多连接分段下载（断点续传），小文件顺序下载，整体速度快 3~5 倍且失败可重跑。

下载后的目录可直接作为 `from_pretrained()` 的路径，配合 ovd/models.py 的
本地模型解析规则，离线也能跑。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

SKIP_SUFFIX = (".h5", ".msgpack", ".onnx", ".tflite", ".ckpt", ".ot")
KEEP_SMALL = (".json", ".txt", ".model", ".py", ".yaml", ".yml", ".md")
UA = "ovd-course/1.0"


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def list_repo(repo: str, endpoint: str, retries: int = 6):
    """镜像站对 /api/models 有 429 限流，这里做退避重试。"""
    import time
    url = f"{endpoint}/api/models/{repo}"
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with _opener().open(req, timeout=45) as r:
                data = json.load(r)
            return [s["rfilename"] for s in data.get("siblings", [])]
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 429:
                wait = 20 + 15 * i
                print(f"  [429 限流] {wait}s 后重试 ({i + 1}/{retries})", flush=True)
                time.sleep(wait)
            elif e.code >= 500:
                time.sleep(5 + 5 * i)
            else:
                raise
        except Exception as e:                       # 网络抖动
            last = e
            time.sleep(5 + 5 * i)
    raise last


def head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": UA})
    with _opener().open(req, timeout=45) as r:
        return int(r.headers.get("content-length", 0))


def download(url: str, out: str, connections: int):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    size = head_size(url)
    if os.path.exists(out) and size and os.path.getsize(out) == size:
        print(f"  [跳过] {os.path.basename(out)} 已存在")
        return True
    if size > 64 * 1024 * 1024 and connections > 1:
        cmd = [sys.executable, os.path.join("tools", "fetch_parallel.py"),
               "--no-proxy", "--connections", str(connections),
               "--url", url, "--out", out]
    else:
        cmd = [sys.executable, os.path.join("tools", "fetch_file.py"),
               "--no-proxy", "--url", url, "--out", out]
    return subprocess.call(cmd) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="https://hf-mirror.com")
    ap.add_argument("--connections", type=int, default=4)
    ap.add_argument("--include", default="", help="只下载匹配的子串，逗号分隔")
    args = ap.parse_args()

    files = list_repo(args.repo, args.endpoint)
    has_safetensors = any(f.endswith(".safetensors") for f in files)
    wanted = []
    for f in files:
        base = f.split("/")[-1]
        if f.startswith("."):
            continue
        if has_safetensors and f.endswith((".bin", ".pt", ".pth")):
            continue          # 同一权重有 safetensors 时不再下 .bin
        if any(f.endswith(s) for s in SKIP_SUFFIX):
            continue
        if args.include and not any(k in f for k in args.include.split(",")):
            continue
        wanted.append(f)

    print(f"{args.repo}: {len(wanted)} 个文件 -> {args.out}", flush=True)
    ok = True
    for f in wanted:
        url = f"{args.endpoint}/{args.repo}/resolve/main/{f}"
        dst = os.path.join(args.out, f.replace("/", os.sep))
        print(f"[{f}]", flush=True)
        if not download(url, dst, args.connections):
            ok = False
    print("完成" if ok else "有文件失败，重跑可续传", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()