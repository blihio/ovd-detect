"""Replay cached detector/caption evidence and full CLIP logits on the CPU."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .calibration import TemperatureScaler, margin_confidence, reliability
from .fusion import Detection, class_agnostic_nms, fuse_regions, iou, nms, reject_unknown
from .metrics import evaluate

SOURCE_WEIGHTS = {"detector": 1.0, "lexicon": 0.9, "caption": 0.8}


def validate_records(records):
    if not records:
        raise ValueError("evidence cache is empty; run run_eval.py --save-evidence")
    first = records[0]["evidence"]["lexicon"]
    names = first["names"]
    if len(names) < 2 or len(names) != len(set(names)):
        raise ValueError("cache requires at least two distinct vocabulary entries")
    seen = set()
    for record in records:
        iid = record["image_id"]
        if iid in seen:
            raise ValueError("duplicate image IDs in evidence cache")
        seen.add(iid)
        lex = record["evidence"]["lexicon"]
        for key in ("names", "model_id", "prompt_template"):
            if lex[key] != first[key]:
                raise ValueError("cache must use a fixed vocabulary/model/template; collect with --no-prior")
        mat = np.asarray(lex["logits"], dtype=float)
        if len(lex["boxes"]):
            if mat.shape != (len(lex["boxes"]), len(names)) or not np.isfinite(mat).all():
                raise ValueError("invalid cached logit matrix")
        elif mat.size:
            raise ValueError("logits without region boxes")
    return first


def best_gt(box, ground_truth, threshold=0.5):
    matches = [(iou(box, gt["box"]), j) for j, gt in enumerate(ground_truth)]
    value, idx = max(matches, default=(0.0, -1))
    return ground_truth[idx] if idx >= 0 and value >= threshold else None


def by_image(gts):
    out = defaultdict(list)
    for gt in gts:
        out[gt["image_id"]].append(gt)
    return out


def naming_samples(records, gts, names):
    """One sample per proposal; unmatched/background and OOV use target -1."""
    lookup, targets, logits = {name: i for i, name in enumerate(names)}, [], []
    gt_by_image = by_image(gts)
    for record in records:
        lex = record["evidence"]["lexicon"]
        indices = [lex["names"].index(n) for n in names]
        for box, row in zip(lex["boxes"], lex["logits"]):
            gt = best_gt(box, gt_by_image[record["image_id"]])
            targets.append(lookup.get(gt["label"], -1) if gt else -1)
            logits.append([row[j] for j in indices])
    return np.asarray(logits, dtype=float).reshape(-1, len(names)), np.asarray(targets, dtype=int)


def naming_reliability(records, gts, names, scaler):
    logits, targets = naming_samples(records, gts, names)
    correct = logits.argmax(axis=1) == targets
    covered = targets >= 0
    confidence = {"margin": margin_confidence(logits),
                  "softmax": TemperatureScaler().predict_proba(logits).max(axis=1),
                  "temperature": scaler.predict_proba(logits).max(axis=1)}
    return {key: {"all_proposals": reliability(p, correct),
                  "covered_regions": reliability(p[covered], correct[covered])}
            for key, p in confidence.items()}


def replay(records, names, *, scaler=None, confidence="temperature", strategy="noisy_or",
           bonus=0.15, threshold=0.85, disabled=()):
    predictions = []
    for record in records:
        evidence = record["evidence"]
        dets = [Detection(**d) for src, values in evidence["sources"].items()
                if src != "lexicon" and src not in disabled for d in values]
        lex = evidence["lexicon"]
        if lex["boxes"] and "lexicon" not in disabled:
            indices = [lex["names"].index(n) for n in names]
            logits = np.asarray(lex["logits"], dtype=float)[:, indices]
            if confidence == "margin":
                scores = margin_confidence(logits)
            elif confidence in ("temperature", "softmax"):
                model = scaler if confidence == "temperature" else TemperatureScaler()
                if model is None:
                    raise ValueError("temperature replay requires a fitted scaler")
                scores = model.predict_proba(logits).max(axis=1)
            else:
                raise ValueError("invalid naming confidence")
            for box, row, score in zip(lex["boxes"], logits, scores):
                dets.append(Detection(box, float(score), names[int(row.argmax())], "lexicon"))
        fused = fuse_regions(dets, agreement_bonus=bonus, strategy=strategy,
                             source_weights=SOURCE_WEIGHTS)
        fused = reject_unknown(class_agnostic_nms(fused, 0.65), threshold)
        predictions.extend({"image_id": record["image_id"], "label": d.label,
                            "box": d.xyxy(), "score": d.score, "meta": d.meta}
                           for d in fused)
    return predictions


def detector_baseline(records):
    """Same detector outputs and class-wise NMS as pipeline mode=baseline."""
    predictions = []
    for record in records:
        dets = nms([Detection(**d) for d in record["evidence"]["sources"].get("detector", [])], 0.5)
        predictions.extend({"image_id": record["image_id"], "label": d.label,
                            "box": d.xyxy(), "score": d.score} for d in dets)
    return predictions


def detection_counts(preds, gts):
    gt_by_image, used = by_image(gts), defaultdict(set)
    tp = 0
    for pred in sorted(preds, key=lambda p: -p["score"]):
        iid = pred["image_id"]
        candidates = [(iou(pred["box"], gt["box"]), j)
                      for j, gt in enumerate(gt_by_image[iid])
                      if j not in used[iid] and pred["label"] == gt["label"]]
        overlap, idx = max(candidates, default=(0, -1))
        if idx >= 0 and overlap >= 0.5:
            tp += 1
            used[iid].add(idx)
    fp, fn = len(preds) - tp, len(gts) - tp
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * tp / max(1, 2 * tp + fp + fn)}


def summarize(preds, gts, names, rare_labels=(), score_threshold=0.30):
    known = set(names)
    # Unknown means a GT object whose class is outside the naming vocabulary.
    # Background boxes are separate; region rejection statistics are not AP.
    named = [p for p in preds if p["label"] != "unknown" and p["score"] >= score_threshold]
    known_gt = [gt for gt in gts if gt["label"] in known]
    # Keep the AP ground-truth denominator fixed across vocabulary sizes.
    # Otherwise a small vocabulary can look better just by omitting hard classes.
    metrics = evaluate(named, gts, rare_labels=rare_labels)
    metrics["known_only_mAP"] = evaluate(named, known_gt, rare_labels=rare_labels)["mAP"]
    metrics.update(detection_counts(named, known_gt))
    gt_by_image = by_image(gts)
    cases = defaultdict(list)
    for p in preds:
        gt = best_gt(p["box"], gt_by_image[p["image_id"]])
        rejected = p["label"] == "unknown"
        kind = "background" if gt is None else ("known" if gt["label"] in known else "unknown")
        cases[kind + ("_rejected" if rejected else "_accepted")].append(
            {**p, "gt_label": gt["label"] if gt else None})
    counts = {key: len(cases[key]) for key in
              ("known_rejected", "known_accepted", "unknown_rejected", "unknown_accepted",
               "background_rejected", "background_accepted")}
    kr, ka, ur, ua = (counts[k] for k in ("known_rejected", "known_accepted", "unknown_rejected", "unknown_accepted"))
    counts["known_false_rejection_rate"] = kr / (kr + ka) if kr + ka else None
    counts["unknown_rejection_recall"] = ur / (ur + ua) if ur + ua else None
    counts["rejection_accuracy_on_objects"] = (ka + ur) / (ka + kr + ur + ua) if ka + kr + ur + ua else None
    for bucket, selected_gt in (("known", known_gt), ("unknown", [g for g in gts if g["label"] not in known])):
        covered = sum(any(p["image_id"] == gt["image_id"] and iou(p["box"], gt["box"]) >= 0.5
                          for p in preds) for gt in selected_gt)
        counts[bucket + "_gt_count"] = len(selected_gt)
        counts[bucket + "_gt_covered"] = covered
        counts[bucket + "_gt_coverage"] = covered / len(selected_gt) if selected_gt else None
    unknown_gt = [g for g in gts if g["label"] not in known]
    detected_unknown = sum(any(p["label"] == "unknown" and p["image_id"] == gt["image_id"]
                               and iou(p["box"], gt["box"]) >= 0.5 for p in preds) for gt in unknown_gt)
    counts["unknown_gt_rejected"] = detected_unknown
    counts["unknown_end_to_end_recall"] = detected_unknown / len(unknown_gt) if unknown_gt else None
    metrics["open_set"] = counts
    metrics["cases"] = {key: values[:3] for key, values in cases.items()}
    return metrics


def tune(records, gts, names, scaler, strategies=("noisy_or", "max", "weighted_mean"),
         bonuses=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30), thresholds=(0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)):
    """Select by validation detection F1 only. The test set is never passed here."""
    rows = []
    for strategy in strategies:
        for bonus in bonuses:
            # Fuse once per strategy/bonus, then reject copies at each threshold.
            base = replay(records, names, scaler=scaler, strategy=strategy, bonus=bonus, threshold=0)
            for threshold in thresholds:
                preds = [p for p in base if p["score"] >= max(0.30, threshold) and p["label"] != "unknown"]
                counts = detection_counts(preds, [gt for gt in gts if gt["label"] in set(names)])
                rows.append({"strategy": strategy, "bonus": bonus, "threshold": threshold, **counts})
    best = max(rows, key=lambda r: (r["f1"], r["precision"], -r["bonus"], r["threshold"]))
    return best, rows
