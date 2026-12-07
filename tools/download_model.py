# -*- coding: utf-8 -*-
"""从 hf-mirror 直接下载模型文件到本地目录（绕开 huggingface_hub）

    python tools/download_model.py --repo IDEA-Research/grounding-dino-tiny --dest models/grounding-dino-tiny

只下必要的推理文件，跳过 .gitattributes / README。
支持断点续传与重试。
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

SKIP = {".gitattributes", "README.md", "pytorch_model.bin"}  # 有 safetensors 就不下 bin


def list_files(repo, retries=6):
    url = f"https://hf-mirror.com/api/models/{repo}"
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dsh"})
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read())
            return [s["rfilename"] for s in d.get("siblings", [])], d.get("sha", "main")
        except Exception as e:
            last = e
            print(f"    元数据请求失败 {attempt+1}/{retries}: {type(e).__name__}",
                  flush=True)
            time.sleep(3 * (attempt + 1))
    raise last


def download(url, path, retries=4):
    tmp = path + ".part"
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    for attempt in range(retries):
        try:
            headers = {"User-Agent": "dsh"}
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab") as f:
                total = int(r.headers.get("Content-Length", 0)) + have
                done = have
                while True:
                    chunk = r.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total > 5_000_000 and done % (1024 * 1024 * 8) < 262144:
                        print(f"      {done/1e6:.0f}/{total/1e6:.0f} MB", flush=True)
            os.replace(tmp, path)
            return True
        except Exception as e:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            print(f"      重试 {attempt+1}/{retries}: {type(e).__name__} "
                  f"(已下 {have/1e6:.1f}MB)", flush=True)
            time.sleep(5 * (attempt + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dest", required=True)
    args = ap.parse_args()

    files, sha = list_files(args.repo)
    base = f"https://hf-mirror.com/{args.repo}/resolve/{sha}/"
    os.makedirs(args.dest, exist_ok=True)

    print(f"仓库 {args.repo} @ {sha[:8]}，共 {len(files)} 个文件")
    ok = 0
    for fn in files:
        if fn in SKIP:
            continue
        path = os.path.join(args.dest, fn)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"  {fn:<28} 已存在，跳过")
            ok += 1
            continue
        print(f"  {fn:<28} 下载中 ...", flush=True)
        t0 = time.time()
        if download(base + fn, path):
            sz = os.path.getsize(path) / 1e6
            print(f"  {fn:<28} 完成 {sz:.1f}MB  {time.time()-t0:.0f}s")
            ok += 1
        else:
            print(f"  {fn:<28} 失败")

    # 写一个标记，方便 transformers 识别为本地模型目录
    print(f"\n完成 {ok} 个文件 -> {args.dest}")


if __name__ == "__main__":
    main()