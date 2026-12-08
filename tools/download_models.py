# -*- coding: utf-8 -*-
"""一次性把本项目要用的 HuggingFace 权重下到项目内缓存目录

    python tools/download_models.py --models gdino,clip,sam

为什么要这个脚本
----------------
1. 默认的 HF 缓存在 C:\\Users\\<用户>\\.cache 下，组内共享不便；这里统一放到
   `data/hf-cache`（已被 .gitignore 排除），打包发群即可复用。
2. 国内直连 huggingface.co 基本不可用，脚本自动使用 hf-mirror 镜像，并支持
   断点续传（huggingface_hub 自带）。
3. 只下推理需要的文件，跳过 TF/Flax/ONNX 等重复权重，能省 30% 流量。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

MODELS = {
    "gdino": "IDEA-Research/grounding-dino-tiny",          # 约 700MB
    "owlv2": "google/owlv2-base-patch16-ensemble",          # 约 900MB
    "clip": "openai/clip-vit-base-patch32",                 # 约 600MB
    "blip": "Salesforce/blip-image-captioning-base",        # 约 1GB
    "sam": "facebook/sam-vit-base",                         # 约 375MB
}

ALLOW = ["*.json", "*.txt", "*.model", "*.safetensors", "*.bin",
         "*.py", "*.yaml"]
IGNORE = ["*.h5", "*.msgpack", "*.onnx", "*.tflite", "*.ckpt",
          "*.ot", "*.onnx_data", "*.gguf"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gdino,owlv2,clip,blip,sam")
    ap.add_argument("--cache", default=os.path.join("data", "hf-cache"))
    ap.add_argument("--endpoint", default="https://hf-mirror.com")
    ap.add_argument("--retries", type=int, default=5)
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", args.endpoint)
    os.environ.setdefault("HF_HOME", os.path.abspath(args.cache))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    from huggingface_hub import snapshot_download

    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"HF_ENDPOINT = {os.environ['HF_ENDPOINT']}")
    print(f"HF_HOME     = {os.environ['HF_HOME']}")
    failed = []
    for key in wanted:
        repo = MODELS.get(key, key)          # 也允许直接传 repo id
        print(f"\n=== {key} -> {repo} ===", flush=True)
        for attempt in range(1, args.retries + 1):
            try:
                t = time.time()
                p = snapshot_download(repo, allow_patterns=ALLOW,
                                      ignore_patterns=IGNORE,
                                      max_workers=4)
                print(f"[OK] {repo}  {time.time() - t:.0f}s  -> {p}", flush=True)
                break
            except Exception as e:
                print(f"[重试 {attempt}/{args.retries}] {type(e).__name__}: {e}",
                      flush=True)
                time.sleep(min(10, 2 * attempt))
        else:
            failed.append(repo)

    if failed:
        print(f"\n以下权重下载失败，可重跑本脚本续传：{failed}")
        sys.exit(1)
    print("\n全部权重就绪。")


if __name__ == "__main__":
    main()