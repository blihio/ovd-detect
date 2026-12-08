"""Fit on validation evidence; evaluate once on disjoint test images.

python tools/tune_naming_fusion.py --data annotations.json \
    --validation results/val/result.json --test results/test/result.json --out results/member_c
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ovd import dataset
from ovd.calibration import TemperatureScaler, nll
from ovd.experiments import (detector_baseline, naming_reliability, naming_samples, replay,
                             summarize, tune, validate_records)


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def load_cache(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    records = raw.get("per_image", [])
    signature = validate_records(records)
    return records, signature, raw.get("config", {})


def make_plots(output, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for size, experiment in report["vocabularies"].items():
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot([0, 1], [0, 1], "k--", label="ideal")
        for label, metric in experiment["reliability"].items():
            points = [b for b in metric["all_proposals"]["bins"] if b["count"]]
            ax.plot([b["confidence"] for b in points], [b["accuracy"] for b in points], "o-", label=label)
        ax.set(xlabel="Mean confidence", ylabel="Observed region accuracy", xlim=(0, 1), ylim=(0, 1),
               title=f"Test proposals, vocabulary={size}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"reliability_{size}.png", dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for strategy in ("noisy_or", "max", "weighted_mean"):
            best = experiment["selected_by_strategy"][strategy]
            rows = [r for r in experiment["validation_grid"]
                    if r["strategy"] == strategy and r["bonus"] == best["bonus"]]
            axes[0].plot([r["threshold"] for r in rows], [r["recall"] for r in rows], "o-", label=strategy)
            axes[1].plot([r["threshold"] for r in rows], [r["fp"] for r in rows], "o-", label=strategy)
        axes[0].set(xlabel="Rejection threshold", ylabel="Validation detection recall", ylim=(0, 1))
        axes[1].set(xlabel="Rejection threshold", ylabel="Validation false positives")
        for ax in axes:
            ax.legend()
        fig.tight_layout()
        fig.savefig(output / f"thresholds_{size}.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    sizes = sorted(map(int, report["vocabularies"]))
    ax.plot(sizes, [report["vocabularies"][str(s)]["test"]["temperature"]["mAP"] for s in sizes], "o-")
    ax.set(xlabel="Candidate vocabulary size", ylabel="Test mAP@0.5", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(output / "vocabulary.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--validation", required=True, help="run_eval.py result.json with --save-evidence --no-prior")
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", default="results/member_c")
    parser.add_argument("--sizes", default="100,182,500", help="candidate prefix sizes; 0 means full cache vocabulary")
    parser.add_argument("--no-plots", action="store_true", help="skip PNG generation when matplotlib is unavailable")
    args = parser.parse_args()
    val, signature, val_config = load_cache(args.validation)
    test, other_signature, test_config = load_cache(args.test)
    for config in (val_config, test_config):
        if any(config.get(k) for k in ("canon", "canon_gt", "attr_gate")):
            parser.error("offline replay requires raw-label caches without canon/canon-gt/attr-gate")
    if signature["names"] != other_signature["names"] or any(
            signature[k] != other_signature[k] for k in ("model_id", "prompt_template")):
        parser.error("validation/test caches must share vocabulary, CLIP model and prompt template")
    for key in ("mode", "detector", "prompt_style", "score_threshold", "no_prior", "no_caption", "device", "lexicon",
                "half", "detector_short_side", "caption_batch_size", "caption_limit", "proposal_source",
                "preprocess", "max_side", "lexicon_file"):
        if val_config.get(key) != test_config.get(key):
            parser.error(f"validation/test collection config differs: {key}")
    val_ids, test_ids = {r["image_id"] for r in val}, {r["image_id"] for r in test}
    if val_ids & test_ids:
        parser.error("validation and test image IDs overlap; split by image before collecting evidence")
    images, anns, _ = dataset.load(args.data)
    if not (val_ids | test_ids) <= set(images):
        parser.error("cache image IDs are absent from annotation file")
    gts = dataset.to_gt(anns)
    for gt in gts:
        gt["label"] = gt["label"].lower().strip()
        meta = images[gt["image_id"]]
        maximum = val_config.get("max_side", 0)
        if maximum and meta.get("width") and meta.get("height"):
            scale = min(1.0, maximum / max(meta["width"], meta["height"]))
            gt["box"] = [v * scale for v in gt["box"]]
    val_gt, test_gt = ([g for g in gts if g["image_id"] in ids] for ids in (val_ids, test_ids))
    if not val_gt or not test_gt:
        parser.error("both image splits must have ground-truth annotations")
    rare = dataset.rare_labels(anns)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    report = {"validation_images": sorted(val_ids, key=str), "test_images": sorted(test_ids, key=str),
              "collection_config": val_config, "selection_metric": "validation known-class detection F1 at IoU=0.5",
              "vocabularies": {}, "skipped_sizes": []}
    for requested in dict.fromkeys(int(s) for s in args.sizes.split(",")):
        size = requested or len(signature["names"])
        if size < 2 or size > len(signature["names"]):
            report["skipped_sizes"].append({"size": size, "reason": "not enough distinct cached candidate logits"})
            continue
        names = signature["names"][:size]
        x, y = naming_samples(val, val_gt, names)
        covered = y >= 0
        if not covered.any():
            parser.error(f"no matched in-vocabulary validation regions for size {size}")
        scaler = TemperatureScaler().fit(x[covered], y[covered])
        test_x, test_y = naming_samples(test, test_gt, names)
        test_covered = test_y >= 0
        scaler.save(output / f"temperature_{size}.json", names=names, model_id=signature["model_id"],
                    prompt_template=signature["prompt_template"])
        best, grid = tune(val, val_gt, names, scaler)
        settings = {"strategy": best["strategy"], "bonus": best["bonus"], "threshold": best["threshold"]}
        results = {}
        results["detector_only"] = summarize(detector_baseline(test), test_gt, names, rare)
        for confidence in ("margin", "softmax", "temperature"):
            predictions = replay(test, names, scaler=scaler, confidence=confidence, **settings)
            results[confidence] = summarize(predictions, test_gt, names, rare)
        selected_by_strategy = {}
        for strategy in ("noisy_or", "max", "weighted_mean"):
            chosen = max((r for r in grid if r["strategy"] == strategy),
                         key=lambda r: (r["f1"], r["precision"], -r["bonus"], r["threshold"]))
            selected_by_strategy[strategy] = chosen
            predictions = replay(test, names, scaler=scaler, strategy=strategy,
                                 bonus=chosen["bonus"], threshold=chosen["threshold"])
            results[strategy] = summarize(predictions, test_gt, names, rare)
        for source in ("detector", "lexicon", "caption"):
            results[f"without_{source}"] = summarize(
                replay(test, names, scaler=scaler, disabled=(source,), **settings), test_gt, names, rare)
        results["without_agreement"] = summarize(
            replay(test, names, scaler=scaler, **{**settings, "bonus": 0}), test_gt, names, rare)
        report["vocabularies"][str(size)] = {
            "temperature": scaler.temperature, "fit_regions": int(covered.sum()),
            "validation_nll_before": nll(x[covered], y[covered]),
            "validation_nll_after": nll(x[covered], y[covered], scaler.temperature),
            "test_nll_before": nll(test_x[test_covered], test_y[test_covered]) if test_covered.any() else None,
            "test_nll_after": nll(test_x[test_covered], test_y[test_covered], scaler.temperature) if test_covered.any() else None,
            "test": results, "selected": best, "selected_by_strategy": selected_by_strategy,
            "validation_grid": grid, "reliability": naming_reliability(test, test_gt, names, scaler),
            "test_gt_vocabulary_coverage": sum(g["label"] in set(names) for g in test_gt) / len(test_gt)}
    if not report["vocabularies"]:
        parser.error("no requested vocabulary size is available")
    (output / "experiments.json").write_text(json.dumps(clean(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    lines = ["# Member C: held-out experiments", "",
             "Parameters selected on validation images only; all table scores below are from test images.", "",
             "Open-set counts classify matched output regions; unmatched background is counted separately.",
             "They do not measure recall of objects that never produced a proposal.", "",
             "| Vocabulary | Variant | mAP@0.5 | mAP_rare | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|"]
    for size, exp in report["vocabularies"].items():
        for name, result in exp["test"].items():
            cells = [f"{result[k]:.4f}" for k in ("mAP", "mAP_rare", "precision", "recall", "f1")]
            lines.append(f"| {size} | {name} | " + " | ".join(cells) + " |")
    lines.extend(["", "Skipped vocabulary sizes: " + json.dumps(report["skipped_sizes"]), "",
                  "Temperature scaling preserves naming rank; any detection AP change comes from scores, rejection, or fusion.",
                  "A full-vocabulary caption/detector source is held fixed when varying the retrieval vocabulary.",
                  "Check experiments.json for case counts: fewer than three examples means that requirement is still unmet."])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not args.no_plots:
        make_plots(output, report)
    print(f"Saved {output / 'experiments.json'}")


if __name__ == "__main__":
    main()
