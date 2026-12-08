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

# 5) 先用少量图片检查模型推理和输出
python run_eval.py --data data/testset/annotations.json --limit 3 --out results/smoke

# 6) GPU + fp16 + 换提议源
python run_eval.py --data data/testset/annotations.json --mode proposal `
    --proposal-source sam --device cuda --half --max-side 1024 --out results/proposal_sam
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

# matplotlib 默认往 %LOCALAPPDATA% 写缓存，受限账户/沙箱下会 PermissionError，
# 统一放到项目内（ultralytics 会 import matplotlib）。
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw", "mplconfig"))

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
    ap.add_argument("--caption-batch-size", type=int, default=4, help="BLIP 每批区域数")
    ap.add_argument("--caption-limit", type=int, help="每图最多描述的区域数，默认全部")
    ap.add_argument("--detector-short-side", type=int, help="Grounding DINO 推理短边")
    ap.add_argument("--preprocess", action="store_true", help="开启图像增强预处理（消融）")
    ap.add_argument("--canon", action="store_true",
                    help="开启同义词归并（issue #16），预测标签归一到规范名")
    ap.add_argument("--canon-gt", action="store_true",
                    help="评测时也归并 GT 标签；必须与 --canon 同开，且报告里注明口径")
    ap.add_argument("--attr-gate", action="store_true",
                    help="开启属性约束门控（issue #15），仅单目标带属性时生效")
    ap.add_argument("--reject-threshold", type=float, default=0.85)
    ap.add_argument("--score-threshold", type=float, default=0.30)
    ap.add_argument("--save-vis", action="store_true", help="保存可视化结果")
    ap.add_argument("--device", default="auto", help="auto / cuda / cuda:0 / cpu")
    ap.add_argument("--half", action="store_true", help="fp16 推理（仅 CUDA 生效）")
    ap.add_argument("--max-side", type=int, default=0,
                    help="图像长边缩放到该值（0 表示不缩放）；GT 框同步缩放")
    ap.add_argument("--proposal-source", default="gdino",
                    choices=["gdino", "selective_search", "sam", "hybrid"],
                    help="proposal/full 模式的类无关提议源（issue #5）")
    ap.add_argument("--lexicon", default="data",
                    choices=["data", "full"],
                    help="命名词表：data=用测试集类别（与基线提示词同集合，公平）；"
                         "full=用 ovd/lexicon.py 的全量词表（更开放，噪声更大）")
    ap.add_argument("--min-votes", type=int, default=1,
                    help="融合时一个名字至少需要几个证据源支撑（2=拒绝孤证）")
    ap.add_argument("--lexicon-file", help="自定义候选词表，每行一个名称；覆盖 --lexicon")
    ap.add_argument("--fusion-strategy", choices=["noisy_or", "max", "weighted_mean"], default="noisy_or")
    ap.add_argument("--agreement-bonus", type=float, default=0.15)
    ap.add_argument("--naming-confidence", choices=["margin", "softmax"], default="margin")
    ap.add_argument("--calibration", help="验证集拟合的温度文件；须配合 softmax")
    ap.add_argument("--save-evidence", action="store_true", help="保存完整区域 logits，用于离线校准")
    ap.add_argument("--disable-source", action="append", default=[], choices=["detector", "lexicon", "caption"])
    args = ap.parse_args()
    for flag in ("caption_batch_size", "caption_limit", "detector_short_side"):
        value = getattr(args, flag)
        if value is not None and value < 1:
            ap.error(f"--{flag.replace('_', '-')} 必须为正整数")

    root = os.path.dirname(os.path.abspath(args.data))
    images, anns, cats = dataset.load(args.data)
    names = cats if args.lexicon == "data" else None
    if args.lexicon_file:
        with open(args.lexicon_file, encoding="utf-8-sig") as f:
            names = list(dict.fromkeys(line.strip().lower() for line in f if line.strip()))
        if len(names) < 2:
            ap.error("--lexicon-file 至少需要两个不同名称")

    # 先按 --limit 收敛图片集合，并把 GT 一并裁剪。
    # 否则 --limit 小样本评测时，分母里还含着未评测图片的 GT，mAP 会被压成接近 0。
    img_ids = sorted(images)
    if args.limit:
        img_ids = img_ids[:args.limit]
    evaluated_ids = set(img_ids)
    anns = [a for a in anns if a["image_id"] in evaluated_ids]
    gts = dataset.to_gt(anns)
    rare = dataset.rare_labels(anns)

    if args.canon_gt:
        from ovd.hierarchy import canonicalize_annotations, canonical
        if not args.canon:
            print("[提示] --canon-gt 建议与 --canon 同开，否则口径不一致")
        gts = canonicalize_annotations(dataset.to_gt(anns))
        rare = sorted({canonical(r) for r in dataset.rare_labels(anns)})
        print(f"[口径] GT 已归并到规范名，类别数 {len(set(g['label'] for g in gts))}")
    else:
        gts = dataset.to_gt(anns)
        rare = dataset.rare_labels(anns)

# 缩放系数：图像按 max-side 缩小后，GT 框要同步缩放（否则全部 IoU=0）
    scales = {}
    for iid in img_ids:
        meta = images[iid]
        w, h = meta.get("width"), meta.get("height")
        if args.max_side and w and h:
            scales[iid] = min(1.0, float(args.max_side) / max(w, h))
        else:
            scales[iid] = 1.0
    for g in gts:
        s = scales.get(g["image_id"], 1.0)
        if s != 1.0:
            g["box"] = [v * s for v in g["box"]]

    pipe = OVDPipeline(
        mode=args.mode, detector=args.detector,
        device=args.device,
        box_threshold=args.score_threshold,
        use_prior=not args.no_prior,
        use_caption=not args.no_caption,
        reject_threshold=args.reject_threshold,
        use_canon=args.canon,
        use_attr_gate=args.attr_gate,
        half=args.half,
        proposal_source=args.proposal_source,
        lexicon_names=names,
        min_votes=args.min_votes,
        caption_batch_size=args.caption_batch_size,
        caption_limit=args.caption_limit,
        detector_short_side=args.detector_short_side,
        preprocess=args.preprocess,
        fusion_strategy=args.fusion_strategy,
        agreement_bonus=args.agreement_bonus,
        naming_confidence=args.naming_confidence,
        calibration_path=args.calibration,
        save_evidence=args.save_evidence,
        disabled_sources=args.disable_source,
    )

    from PIL import Image
    preds: List[Dict] = []
    times: List[float] = []
    per_image_info = []
    rejected = []
    import torch
    cuda = torch.cuda.is_available() and args.device != "cpu"
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    for i, iid in enumerate(img_ids, 1):
        path = dataset.image_path(root, images[iid])
        image = dataset.open_rgb(path)
        s = scales.get(iid, 1.0)
        if s < 1.0:
            image = image.resize((max(1, int(image.width * s)),
                                  max(1, int(image.height * s))),
                                 Image.LANCZOS)
        prompt = build_prompt(cats, args.prompt_style)
        t = time.time()
        dets, info = pipe.run(image, prompt)
        if cuda:
            torch.cuda.synchronize()
        dt = time.time() - t
        times.append(dt)
        per_image_info.append({"image_id": iid, **info})

        for d in dets:
            if d.label == "unknown":
                rejected.append({"image_id": iid, "box": d.xyxy(), "score": float(d.score),
                                 "label": d.label, "meta": d.meta})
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
    for g in gts:
        g["label"] = g["label"].lower().strip()
    res = evaluate(preds, gts, iou_thr=0.5, rare_labels=rare)

    # 第一张图包含模型加载，单独报告；稳态耗时更能反映真实吞吐
    steady = times[1:] if len(times) > 1 else times
    import statistics
    avg_lat = sum(steady) / max(1, len(steady))
    p50_lat = statistics.median(steady) if steady else 0.0

    os.makedirs(args.out, exist_ok=True)
    payload = {
        "config": vars(args),
        "metrics": {k: v for k, v in res.items() if k != "per_class"},
        "per_class": res["per_class"],
        "num_images": len(img_ids),
        "image_ids": img_ids,
        "avg_latency_s": avg_lat,
        "warm_avg_latency_s": avg_lat,
        "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
        "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if cuda else None,
        "p50_latency_s": p50_lat,
        "first_image_s": times[0] if times else None,
        "total_inference_s": sum(times),
        "per_image": per_image_info,
        "predictions": preds,
        "rejected": rejected,
    }
    with open(os.path.join(args.out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 52)
    print(f"images      : {len(img_ids)}")
    print(f"mAP@0.5     : {res['mAP']:.4f}")
    print(f"mAP_common  : {res['mAP_common']:.4f}")
    print(f"mAP_rare    : {res['mAP_rare']:.4f}")
    print(f"classes     : {res['num_classes']}")
    if times:
        print(f"latency     : avg {avg_lat:.3f}s / p50 {p50_lat:.3f}s "
              f"(首图 {times[0]:.2f}s，含模型加载)")
    print("=" * 52)

    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"# {args.mode} / {args.detector}\n\n")
        f.write(f"- images: {len(img_ids)}\n")
        f.write(f"- mAP@0.5: {res['mAP']:.4f}\n")
        f.write(f"- mAP_common: {res['mAP_common']:.4f}\n")
        f.write(f"- mAP_rare: {res['mAP_rare']:.4f}\n")
        f.write(f"- latency avg: {avg_lat:.3f}s (p50 {p50_lat:.3f}s)\n")


if __name__ == "__main__":
    main()
