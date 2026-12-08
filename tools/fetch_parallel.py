# -*- coding: utf-8 -*-
"""多连接分段下载器：单连接被限速时把大文件拆成 N 段并发下载

    python tools/fetch_parallel.py --url https://.../torch.whl \
        --out data/raw/wheels/torch.whl --connections 4

每段独立断点续传（.partN 文件），下完自动拼接并校验总大小。
重跑同一条命令即可继续未完成的部分。
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.request

CHUNK = 1 << 20


def _size(url: str, proxy: str | None) -> int:
    opener = _opener(proxy)
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": "ovd-course/1.0"})
    with opener.open(req, timeout=30) as r:
        return int(r.headers["Content-Length"])


def _opener(proxy: str | None):
    handler = (urllib.request.ProxyHandler({"http": proxy, "https": proxy})
               if proxy else urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(handler)


def _download_part(url, path, start, end, proxy, retries=80):
    opener = _opener(proxy)
    want = end - start + 1
    attempt = 0
    while attempt < retries:
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= want:
            return True
        pos = start + have
        req = urllib.request.Request(url, headers={
            "User-Agent": "ovd-course/1.0",
            "Range": f"bytes={pos}-{end}",
        })
        try:
            with opener.open(req, timeout=45) as r:
                mode = "ab" if have else "wb"
                with open(path, mode) as f:
                    while True:
                        buf = r.read(CHUNK)
                        if not buf:
                            break
                        f.write(buf)
            attempt += 1
        except Exception:
            attempt += 1
            time.sleep(min(4, 0.5 + attempt * 0.2))
    return os.path.getsize(path) >= want if os.path.exists(path) else False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--connections", type=int, default=4)
    ap.add_argument("--proxy", default=None)
    ap.add_argument("--no-proxy", action="store_true")
    args = ap.parse_args()
    proxy = None if args.no_proxy else args.proxy

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    total = _size(args.url, proxy)
    print(f"总大小 {total / 1e6:.1f} MB，{args.connections} 段并发", flush=True)
    if os.path.exists(args.out) and os.path.getsize(args.out) == total:
        print("已存在且大小一致，跳过")
        return

    n = args.connections
    step = (total + n - 1) // n
    parts = [(i * step, min(total - 1, (i + 1) * step - 1)) for i in range(n)]
    threads = []
    for i, (s, e) in enumerate(parts):
        p = f"{args.out}.part{i}"
        t = threading.Thread(target=_download_part,
                             args=(args.url, p, s, e, proxy), daemon=True)
        t.start()
        threads.append(t)

    last = 0.0
    while any(t.is_alive() for t in threads):
        time.sleep(10)
        got = sum(os.path.getsize(f"{args.out}.part{i}")
                  for i in range(n) if os.path.exists(f"{args.out}.part{i}"))
        print(f"  {got / 1e6:8.1f} / {total / 1e6:.1f} MB "
              f"({got / total * 100:5.1f}%)", flush=True)

    for t in threads:
        t.join()
    got = sum(os.path.getsize(f"{args.out}.part{i}")
              for i in range(n) if os.path.exists(f"{args.out}.part{i}"))
    if got != total:
        print(f"[失败] 分片合计 {got} != {total}，重跑可续传")
        sys.exit(1)
    with open(args.out, "wb") as out:
        for i in range(n):
            p = f"{args.out}.part{i}"
            with open(p, "rb") as f:
                while True:
                    buf = f.read(8 * CHUNK)
                    if not buf:
                        break
                    out.write(buf)
            os.remove(p)
    print(f"[完成] {args.out}  {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()