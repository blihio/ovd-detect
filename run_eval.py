# -*- coding: utf-8 -*-
"""批量评测脚本

用法示例
--------
# 1) 基线：开放词表检测器直接推理
python run_eval.py --data data/testset/annotations.json --mode baseline --out results/baseline

# 2) 本组方案：四源融合
python run_eval.py --data data/testset/annotations.json --mode full --out results/full

# 3) 去掉上下文先验（消融）
python run_eval.py --data data/testset/annotations.json --mode full --no-prior --out results/no_prior

# 4) 只要闭集反例
python run_eval.py --data data/testset/annotations.json --mode closed --detector yolo --out results/closed

# 5) 先在小样本上自检（不下载大模型也能跑通流程）
python run_eval.py --data data/testset/annotations.json --limit 3 --out results/smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

from ovd import dataset
from ovd.metrics import evaluate
from ovd.pipeline import OVDPipeline


def build_prompt(categories: List[str], style: str = "categories") -> str:
    if style == "generic":
        return "检测图中的所有目标"
    # 类别名本身是英文；解析器会原样保留
    return "检测图中的 " + "、".join(categories)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="annotations.json 路径")
    ap.add_argument("--mode", default="full",
                    choices=["closed", "baseline", "proposal", "full"])
    ap.add_argument("--detector", default="gdino",
                    choices=["gdino", "owlv2", "yoloe", "yolo_world", "yolo"])
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张，0 表示全部")
    ap.add_argument("--prompt-style", default="categories",
                    choices=["categories", "generic"])
    ap.add_argument("--no-prior", action="store_true", help="关闭上下文先验（消融）")
    ap.add_argument("--no-caption", action="store_true", help="关闭生成式命名（消融）")
    ap.add_argument("--canon", action="store_true",
                    help="开启同义词归并（issue #16），预测标签归一到规范名")
    ap.add_argument("--canon-gt", action="store_true",
                    help="评测时也归并 GT 标签；必须与 --canon 同开，且报告里注明口径")
    ap.add_argument("--attr-gate", action="store_true",
                    help="开启属性约束门控（issue #15），仅单目标带属性时生效")
    ap.add_argument("--reject-threshold", type=float, default=0.85)
    ap.add_argument("--score-threshold", type=float, default=0.30)
    ap.add_argument("--save-vis", action="store_true", help="保存可视化结果")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--detector-model", help="local detector model directory or HuggingFace ID")
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--caption-model", default="Salesforce/blip-image-captioning-base")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp32")
    ap.add_argument("--detector-max-side", type=int, help="Grounding DINO shortest-edge size (longest=1.6x)")
    ap.add_argument("--lexicon", help="UTF-8 candidate names, one per line")
    ap.add_argument("--fusion-strategy", choices=["noisy_or", "max", "weighted_mean"], default="noisy_or")
    ap.add_argument("--agreement-bonus", type=float, default=0.15)
    ap.add_argument("--min-votes", type=int, default=1)
    ap.add_argument("--naming-confidence", choices=["margin", "softmax"], default="margin")
    ap.add_argument("--calibration", help="temperature.json fitted on validation regions")
    ap.add_argument("--save-evidence", action="store_true", help="cache all sources and CLIP logits for CPU experiments")
    ap.add_argument("--disable-source", action="append", choices=["detector", "lexicon", "caption"], default=[])
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(args.data))
    images, anns, cats = dataset.load(args.data)
    gts = dataset.to_gt(anns)
    rare = dataset.rare_labels(anns)

    if args.canon_gt:
        from ovd.hierarchy import canonicalize_annotations, canonical
        if not args.canon:
            print("[提示] --canon-gt 建议与 --canon 同开，否则口径不一致")
        gts = canonicalize_annotations(gts)
        rare = sorted({canonical(r) for r in rare})
        print(f"[口径] GT 已归并到规范名，类别数 {len(set(g['label'] for g in gts))}")

    img_ids = sorted(images.keys())
    if args.limit:
        img_ids = img_ids[: args.limit]

    from ovd.lexicon import load_custom, merge
    names = merge(load_custom(args.lexicon)) if args.lexicon else None
    if names is not None and len(names) < 2:
        ap.error("--lexicon must contain at least two unique names")
    pipe = OVDPipeline(
        mode=args.mode, detector=args.detector,
        device=args.device, lexicon_names=names,
        detector_model=args.detector_model, clip_model=args.clip_model,
        caption_model=args.caption_model, precision=args.precision,
        detector_max_side=args.detector_max_side,
        box_threshold=args.score_threshold,
        use_prior=not args.no_prior,
        use_caption=not args.no_caption,
        reject_threshold=args.reject_threshold,
        use_canon=args.canon,
        use_attr_gate=args.attr_gate,
        fusion_strategy=args.fusion_strategy, agreement_bonus=args.agreement_bonus,
        min_votes=args.min_votes, naming_confidence=args.naming_confidence,
        calibration_path=args.calibration, save_evidence=args.save_evidence,
        disabled_sources=args.disable_source,
    )

    from PIL import Image
    cuda = None
    try:
        import torch
        if args.device != "cpu" and torch.cuda.is_available():
            cuda = torch.cuda
            cuda.reset_peak_memory_stats()
    except ImportError:
        pass
    preds: List[Dict] = []
    rejected: List[Dict] = []
    times: List[float] = []
    per_image_info = []

    for i, iid in enumerate(img_ids, 1):
        path = dataset.image_path(root, images[iid])
        image = dataset.open_rgb(path)
        prompt = build_prompt(cats, args.prompt_style)
        t = time.time()
        dets, info = pipe.run(image, prompt)
        if cuda is not None:
            cuda.synchronize()
        dt = time.time() - t
        times.append(dt)
        per_image_info.append({"image_id": iid, **info})

        for d in dets:
            if d.label == "unknown":
                rejected.append({"image_id": iid, "label": "unknown", "box": d.xyxy(),
                                 "score": float(d.score), "meta": d.meta})
                continue
            if d.score < args.score_threshold:
                continue
            x1, y1, x2, y2 = d.box
            preds.append({"image_id": iid, "label": d.label.lower().strip(),
                          "box": [x1, y1, x2, y2], "score": float(d.score)})

        if args.save_vis:
            try:
                from ovd.visualize import draw
                os.makedirs(os.path.join(args.out, "vis"), exist_ok=True)
                draw(image, dets, os.path.join(args.out, "vis", f"{iid}.jpg"))
            except Exception as e:
                print("可视化失败:", e)

        print(f"[{i}/{len(img_ids)}] {iid}  {dt:.2f}s  dets={len(dets)}")

    # 统一小写，避免大小写导致漏配
    selected_ids = set(img_ids)
    gts = [g for g in gts if g["image_id"] in selected_ids]
    for g in gts:
        g["label"] = g["label"].lower().strip()
    res = evaluate(preds, gts, iou_thr=0.5, rare_labels=rare)

    os.makedirs(args.out, exist_ok=True)
    payload = {
        "config": vars(args),
        "metrics": {k: v for k, v in res.items() if k != "per_class"},
        "per_class": res["per_class"],
        "num_images": len(img_ids),
        "avg_latency_s": sum(times) / max(1, len(times)),
        "warm_avg_latency_s": sum(times[1:]) / len(times[1:]) if len(times) > 1 else None,
        "cuda_peak_allocated_bytes": cuda.max_memory_allocated() if cuda is not None else None,
        "cuda_peak_reserved_bytes": cuda.max_memory_reserved() if cuda is not None else None,
        "per_image": per_image_info,
        "predictions": preds,
        "rejected": rejected,
        "image_ids": img_ids,
    }
    with open(os.path.join(args.out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 52)
    print(f"images      : {len(img_ids)}")
    print(f"mAP@0.5     : {res['mAP']:.4f}")
    print(f"mAP_common  : {res['mAP_common']:.4f}")
    print(f"mAP_rare    : {res['mAP_rare']:.4f}")
    print(f"classes     : {res['num_classes']}")
    print(f"avg latency : {sum(times)/max(1,len(times)):.3f}s")
    print("=" * 52)

    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# {args.mode} / {args.detector}\n\n")
        f.write(f"- images: {len(img_ids)}\n")
        f.write(f"- mAP@0.5: {res['mAP']:.4f}\n")
        f.write(f"- mAP_common: {res['mAP_common']:.4f}\n")
        f.write(f"- mAP_rare: {res['mAP_rare']:.4f}\n")
        f.write(f"- latency: {sum(times)/max(1,len(times)):.3f}s\n")


if __name__ == "__main__":
    main()
