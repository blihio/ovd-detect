# -*- coding: utf-8 -*-
"""带断点续传的大文件下载器（国内网络不稳时用）

    python tools/fetch_file.py --url https://.../x.whl --out data/raw/wheels/x.whl

特性：
  * Range 断点续传：中断后重跑同一条命令即可接着下
  * 每个分块超时 + 自动重试，失败不丢已下载部分
  * 支持 --proxy http://127.0.0.1:7890 / --no-proxy
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request

CHUNK = 1 << 20          # 1 MiB


def build_opener(proxy: str | None):
    if proxy:
        handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    else:
        handler = urllib.request.ProxyHandler({})
    return urllib.request.build_opener(handler)


def fetch(url: str, out: str, proxy: str | None = None,
          retries: int = 60, timeout: int = 40) -> bool:
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    opener = build_opener(proxy)
    attempt = 0
    while attempt < retries:
        pos = os.path.getsize(out) if os.path.exists(out) else 0
        req = urllib.request.Request(url, headers={
            "User-Agent": "ovd-course/1.0",
            "Range": f"bytes={pos}-",
        })
        try:
            with opener.open(req, timeout=timeout) as r:
                total = int(r.headers.get("Content-Length", 0)) + pos
                mode = "ab" if pos and r.status == 206 else "wb"
                if mode == "wb":
                    pos = 0
                with open(out, mode) as f:
                    last = time.time()
                    while True:
                        buf = r.read(CHUNK)
                        if not buf:
                            break
                        f.write(buf)
                        pos += len(buf)
                        if time.time() - last > 10:
                            pct = f"{pos / total * 100:5.1f}%" if total else "?"
                            print(f"  {pos/1e6:8.1f} MB / "
                                  f"{total/1e6:8.1f} MB  {pct}", flush=True)
                            last = time.time()
            if total and os.path.getsize(out) >= total:
                print(f"[完成] {out}  {os.path.getsize(out)/1e6:.1f} MB", flush=True)
                return True
            attempt += 1
        except Exception as e:
            attempt += 1
            print(f"[重试 {attempt}/{retries}] {e}", flush=True)
            time.sleep(min(5, 1 + attempt))
    print(f"[失败] 已下载 {os.path.getsize(out)/1e6:.1f} MB，可重跑续传", flush=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--proxy", default=None)
    ap.add_argument("--no-proxy", action="store_true")
    ap.add_argument("--retries", type=int, default=60)
    args = ap.parse_args()
    proxy = None if args.no_proxy else args.proxy
    ok = fetch(args.url, args.out, proxy=proxy, retries=args.retries)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()