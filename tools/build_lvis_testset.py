# -*- coding: utf-8 -*-
"""从 LVIS v1 (val) 标注构建「长尾类别」开放词表测试集

背景
----
issue #2（A 负责）的正式测试集为「校园实拍 + 10 个生僻类」，在它就绪之前，
定位与评测线（#3 基线 / #5 提议召回 / #11 失败分析）需要一个**有真实标注**
的替代测试集。这里用 LVIS 的 COCO 图像子集：类别天然是长尾分布，且多数
（tripod / drone / projector / screwdriver / ladder …）**不在 COCO 80 类里**，
正好可以复现「闭集检测器必失效」的现象。

用法
----
    python tools/build_lvis_testset.py \
        --lvis data/raw/lvis/lvis_v1_val.json \
        --out data/testset --max-images 100 --per-class 8

输出（与 tools/convert_coco.py 完全一致的格式）
    data/testset/images/*.jpg
    data/testset/annotations.json
    data/testset/build_info.json      # 选择过程与类别统计，便于复现

注意
----
* 只下载被选中的图片，每张约 100–200KB，全程走 http://images.cocodataset.org。
* 图片会统一缩放到长边 --max-side，标注框同步缩放。
* 仅用于课程作业，不公开再分发（data/ 已被 .gitignore 排除）。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import urllib.request

from PIL import Image

# LVIS 的类别名和 ovd/lexicon.py 的写法不完全一致，统一到词表里的叫法，
# 否则提示词与评测标签对不上（例如 "laptop_computer" vs "laptop"）。
DEFAULT_CLASS_MAP = {
    "laptop_computer": "laptop",
    "microwave_oven": "microwave",
    "remote_control": "remote control",
    "traffic_light": "traffic light",
    "speaker_(stero_equipment)": "speaker",
    "computer_mouse": "computer mouse",
    "cellphone": "cell phone",
    "cell_phone": "cell phone",
    "sofa": "sofa",
    "couch": "sofa",
    "car_(automobile)": "car",
    "motorcycle": "motorcycle",
    "hair_drier": "hair drier",
    "teddy_bear": "teddy bear",
    "dining_table": "dining table",
    "potted_plant": "potted plant",
    "wine_glass": "wine glass",
    "sports_ball": "sports ball",
    "baseball_bat": "baseball bat",
    "baseball_glove": "baseball glove",
    "tennis_racket": "tennis racket",
    "stop_sign": "stop sign",
    "parking_meter": "parking meter",
    "fire_hydrant": "fire hydrant",
}

# 不在 COCO 80 类里的长尾类别 —— 用来检验「闭集模型换个类别就失效」
NON_COCO = [
    "tripod", "drone", "projector", "screwdriver", "ladder", "wrench",
    "printer", "microphone", "wall_socket", "speaker_(stero_equipment)",
    "camera", "whiteboard", "fire extinguisher", "oscilloscope",
]

DEFAULT_CLASSES = [
    # 生僻 / 长尾（闭集模型的盲区）
    "tripod", "drone", "projector", "screwdriver", "ladder", "wrench",
    "printer", "microphone", "speaker_(stero_equipment)", "wall_socket",
    # 常见类（作为 mAP_common，保证对比公平，不全是不可能类别）
    "cup", "laptop_computer", "book", "chair", "camera", "toaster",
    "microwave_oven", "remote_control", "traffic_light",
]


def parse_list(s: str):
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def coco_url(img: dict) -> str:
    """LVIS 里存的是 http://images.cocodataset.org/val2017/xxx.jpg。"""
    return img.get("coco_url") or img.get("flickr_url")


def select_images(images_by_id, anns_by_img, wanted_cats, per_class, max_images,
                  max_cats_per_img=8):
    """按类别轮转挑选图片：保证每个类别都有配额，且单图目标数不过多。"""
    img_classes = {}
    for iid, anns in anns_by_img.items():
        cats = {a["category_id"] for a in anns} & wanted_cats
        if cats:
            img_classes[iid] = cats

    # 单图目标类别数少 → 场景更干净，先选
    candidates = sorted(img_classes.items(), key=lambda kv: (len(kv[1]), kv[0]))

    chosen = []
    per_cat = collections.Counter()
    used = set()
    for cat in wanted_cats:          # 固定顺序，结果可复现
        for iid, cats in candidates:
            if per_cat[cat] >= per_class or len(chosen) >= max_images:
                break
            if cat not in cats or iid in used:
                continue
            if len(cats) > max_cats_per_img:
                continue
            chosen.append(iid)
            used.add(iid)
            for c in cats:
                per_cat[c] += 1
    return chosen, per_cat


# 直连 COCO 图床，绕开系统代理（代理下只有 ~30KB/s，直连可达数 MB/s）
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def download(url: str, dst: str, retries: int = 3) -> bool:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ovd-course/1.0"})
            with _OPENER.open(req, timeout=30) as r:
                data = r.read()
            with open(dst, "wb") as f:
                f.write(data)
            return True
        except Exception as e:
            if i == retries - 1:
                print(f"  [失败] {url} -> {e}")
            time.sleep(1.0 + i)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lvis", default="data/raw/lvis/lvis_v1_val.json")
    ap.add_argument("--out", default="data/testset")
    ap.add_argument("--classes", default=",".join(DEFAULT_CLASSES),
                    help="逗号分隔的 LVIS 类别名")
    ap.add_argument("--rare", default=",".join(NON_COCO),
                    help="标记为稀有类的类别（进入 mAP_rare）")
    ap.add_argument("--per-class", type=int, default=10, help="每类最多几张图")
    ap.add_argument("--max-images", type=int, default=120)
    ap.add_argument("--max-cats-per-img", type=int, default=8,
                    help="单图最多允许几个目标类别（太大则场景过于杂乱）")
    ap.add_argument("--max-side", type=int, default=1024, help="长边缩放上限")
    ap.add_argument("--min-box", type=float, default=16.0, help="过滤过小的框")
    ap.add_argument("--reuse-existing", action="store_true",
                    help="不重新挑图/下载，直接用 out/images 下已有图片生成标注")
    args = ap.parse_args()

    print(f"读取 {args.lvis} ...")
    with open(args.lvis, encoding="utf-8") as f:
        lvis = json.load(f)

    name_by_id = {c["id"]: c["name"] for c in lvis["categories"]}
    id_by_name = {c["name"]: c["id"] for c in lvis["categories"]}

    wanted = parse_list(args.classes)
    missing = [c for c in wanted if c not in id_by_name]
    if missing:
        print(f"[警告] LVIS 中不存在这些类别，已跳过：{missing}")
    wanted = [c for c in wanted if c in id_by_name]
    wanted_ids = {id_by_name[c] for c in wanted}

    anns_by_img = collections.defaultdict(list)
    for a in lvis["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    chosen, per_cat = select_images(lvis["images"], anns_by_img, wanted_ids,
                                    args.per_class, args.max_images,
                                    args.max_cats_per_img)
    print(f"选中 {len(chosen)} 张图，类别覆盖："
          f"{ {name_by_id[c]: per_cat[c] for c in wanted_ids} }")

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    img_by_id = {im["id"]: im for im in lvis["images"]}

    rare = {DEFAULT_CLASS_MAP.get(x, x).lower() for x in parse_list(args.rare)}
    kept_images, kept_anns, stat = [], [], collections.Counter()
    for n, iid in enumerate(sorted(chosen), 1):
        im = img_by_id[iid]
        url = coco_url(im)
        if not url:
            continue
        fn = f"{iid:012d}.jpg"
        dst = os.path.join(args.out, "images", fn)
        if not os.path.exists(dst):
            if not download(url, dst):
                continue
            time.sleep(0.05)
        try:
            img = Image.open(dst).convert("RGB")
        except Exception:
            os.remove(dst)
            continue

        W, H = img.size
        scale = min(1.0, args.max_side / max(W, H))
        if scale < 1.0:
            img = img.resize((max(1, int(W * scale)), max(1, int(H * scale))),
                             Image.LANCZOS)
            img.save(dst, quality=92)
        nw, nh = img.size

        kept_images.append({"id": fn, "file": f"images/{fn}",
                            "width": nw, "height": nh,
                            "coco_id": iid, "source": url})
        for a in anns_by_img[iid]:
            if a["category_id"] not in wanted_ids:
                continue
            x, y, w, h = a["bbox"]
            if w * scale < args.min_box or h * scale < args.min_box:
                continue
            label = DEFAULT_CLASS_MAP.get(name_by_id[a["category_id"]],
                                          name_by_id[a["category_id"]]).lower()
            kept_anns.append({
                "image_id": fn, "label": label,
                "box": [round(x * scale, 2), round(y * scale, 2),
                        round((x + w) * scale, 2), round((y + h) * scale, 2)],
                "rare": label in rare,
                "lvis_category": name_by_id[a["category_id"]],
            })
            stat[label] += 1

        if n % 10 == 0:
            print(f"  {n}/{len(chosen)} ...")

    payload = {
        "images": kept_images,
        "annotations": kept_anns,
        "categories": sorted(stat.keys()),
    }
    out_json = os.path.join(args.out, "annotations.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    info = {
        "source": "LVIS v1 val annotations + COCO val2017 images",
        "requested_classes": wanted,
        "num_images": len(kept_images),
        "num_annotations": len(kept_anns),
        "per_class": dict(sorted(stat.items())),
        "rare_classes": sorted(rare & set(stat.keys())),
        "max_side": args.max_side,
        "note": "临时评测集，用于 #3/#5/#11；A 的正式测试集就绪后应替换重跑",
    }
    with open(os.path.join(args.out, "build_info.json"), "w",
              encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print(f"\n完成：{len(kept_images)} 张图 / {len(kept_anns)} 个框 / "
          f"{len(stat)} 个类别 -> {out_json}")
    print("类别分布：")
    for k, v in sorted(stat.items(), key=lambda kv: -kv[1]):
        print(f"  {k:24s} {v:4d}{'  [rare]' if k in rare else ''}")


if __name__ == "__main__":
    main()