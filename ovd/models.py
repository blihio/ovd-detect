# -*- coding: utf-8 -*-
"""模型路径解析：优先用本地目录，其次 HF 仓库 id

国内网络下 `from_pretrained("IDEA-Research/grounding-dino-tiny")` 经常卡住，
把权重一次性抓到 `data/raw/models/<名字>` 后，离线也能跑，还方便打包给组员。

解析顺序
--------
1. 环境变量 `OVD_<NAME>_MODEL`（绝对路径或 HF id，临时覆盖用）
2. `OVD_MODEL_ROOT`（默认 `<仓库>/data/raw/models`）下的同名目录
3. 传入的默认 HF id

名字对照
--------
gdino -> grounding-dino-tiny          owlv2 -> owlv2-base-patch16-ensemble
clip  -> clip-vit-base-patch32        blip  -> blip-image-captioning-base
sam   -> sam-vit-base
"""
from __future__ import annotations

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALIASES = {
    "gdino": "grounding-dino-tiny",
    "owlv2": "owlv2-base-patch16-ensemble",
    "clip": "clip-vit-base-patch32",
    "blip": "blip-image-captioning-base",
    "sam": "sam-vit-base",
}

_WEIGHT_SUFFIX = (".json", ".safetensors", ".bin", ".txt")


def local_root() -> str:
    return os.environ.get("OVD_MODEL_ROOT",
                          os.path.join(REPO_ROOT, "data", "raw", "models"))


def resolve(name: str, default_id: str) -> str:
    env = os.environ.get(f"OVD_{name.upper()}_MODEL")
    if env:
        return env
    path = os.path.join(local_root(), ALIASES.get(name, name))
    if os.path.isdir(path):
        try:
            names = os.listdir(path)
        except OSError:
            return default_id
        if any(n.endswith(_WEIGHT_SUFFIX) for n in names):
            return path
    return default_id