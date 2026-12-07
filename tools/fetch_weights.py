# -*- coding: utf-8 -*-
"""多线程分块下载权重文件（支持断点续传）

    python tools/fetch_weights.py --url <直链> --dest models/xxx/model.safetensors -n 8

把文件切成 N 段并行下载，每段落盘为 <dest>.partN；全部完成后拼接。
中途中断重跑会跳过已下完的分块。
"""
from __future__ import annotations

import argparse
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = {"User-Agent": "dsh"}
lock = threading.Lock()
done_bytes = [0]


def head_size(url):
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers["Content-Length"]), r.headers.get("Accept-Ranges", "")


def fetch_range(url, start, end, path, idx, chunk_size=4 * 1024 * 1024):
    """下载 [start, end] 到 path，支持从已有字节续传。"""
    want = end - start + 1
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have >= want:
        with lock:
            done_bytes[0] += want
        return True
    headers = dict(UA)
    headers["Range"] = f"bytes={start + have}-{end}"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "ab") as f:
                while True:
                    buf = r.read(chunk_size)
                    if not buf:
                        break
                    f.write(buf)
                    with lock:
                        done_bytes[0] += len(buf)
            if os.path.getsize(path) >= want:
                return True
        except Exception as e:
            time.sleep(3 * (attempt + 1))
    return os.path.getsize(path) >= want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("-n", "--workers", type=int, default=8)
    args = ap.parse_args()

    total, ranges = head_size(args.url)
    if "bytes" not in ranges.lower():
        print("服务器不支持分段，回退单线程")
        args.workers = 1

    os.makedirs(os.path.dirname(os.path.abspath(args.dest)) or ".", exist_ok=True)
    per = total // args.workers
    spans = []
    for i in range(args.workers):
        s = i * per
        e = total - 1 if i == args.workers - 1 else (i + 1) * per - 1
        spans.append((s, e, f"{args.dest}.part{i}"))

    # 已完成的计入基数
    for s, e, p in spans:
        if os.path.exists(p):
            done_bytes[0] += min(os.path.getsize(p), e - s + 1)

    print(f"总大小 {total/1e6:.1f} MB，分 {args.workers} 段并行下载")
    t0 = time.time()
    stop = threading.Event()

    def progress():
        while not stop.is_set():
            time.sleep(5)
            if stop.is_set():
                break
            mb = done_bytes[0] / 1e6
            speed = mb / max(0.1, time.time() - t0) * 60
            print(f"    {mb:.0f}/{total/1e6:.0f} MB  ({mb/(total/1e6)*100:.0f}%)  "
                  f"{speed:.1f} MB/min", flush=True)

    th = threading.Thread(target=progress, daemon=True)
    th.start()

    ok = True
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_range, args.url, s, e, p, i): (s, e, p)
                for i, (s, e, p) in enumerate(spans)}
        for f in as_completed(futs):
            if not f.result():
                ok = False
    stop.set()

    if not ok:
        print("有分块未完成，重跑本命令可续传")
        return 1

    # 拼接
    tmp = args.dest + ".merging"
    with open(tmp, "wb") as out:
        for _, _, p in spans:
            with open(p, "rb") as f:
                while True:
                    b = f.read(8 * 1024 * 1024)
                    if not b:
                        break
                    out.write(b)
    os.replace(tmp, args.dest)
    for _, _, p in spans:
        os.remove(p)

    sz = os.path.getsize(args.dest)
    print(f"完成 {sz/1e6:.1f} MB，用时 {time.time()-t0:.0f}s -> {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())