"""Model-free regression tests; fixtures are not experimental measurements."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from ovd.calibration import TemperatureScaler, margin_confidence, nll, probabilities, reliability
from ovd.experiments import naming_samples, replay, summarize, tune, validate_records
from ovd.fusion import Detection, fuse_regions, reject_unknown
from ovd.metrics import evaluate
from ovd.pipeline import OVDPipeline
from tools.export_lexicon import experiment_lexicon


def record(iid, label="cup"):
    return {"image_id": iid, "evidence": {"sources": {
        "detector": [{"box": [0, 0, 10, 10], "score": 0.7, "label": label, "source": "detector"}]},
        "lexicon": {"names": ["cup", "book"], "boxes": [[0, 0, 10, 10]],
                    "logits": [[3, 1]], "model_id": "fixture", "prompt_template": "{}"}}}


class CalibrationTests(unittest.TestCase):
    def test_temperature_fit_reduces_nll_without_changing_rank(self):
        x = np.array([[12., 0.], [11., 0.], [0., 12.], [0., 11.]])
        y = np.array([0, 1, 1, 0])
        scaler = TemperatureScaler().fit(x, y)
        self.assertLess(nll(x, y, scaler.temperature), nll(x, y))
        np.testing.assert_array_equal(x.argmax(1), scaler.predict_proba(x).argmax(1))

    def test_softmax_stability_and_full_vocabulary(self):
        np.testing.assert_allclose(probabilities([[10000., 10000.]]), [[0.5, 0.5]])
        self.assertLess(probabilities([[2., 1., 1.]]).max(), probabilities([[2., 1.]]).max())
        self.assertEqual(probabilities(np.empty((0, 2))).shape, (0, 2))

    def test_invalid_calibration_inputs(self):
        for x in ([[1]], [[float("nan"), 0]], [1, 2]):
            with self.assertRaises(ValueError):
                probabilities(x)
        with self.assertRaises(ValueError):
            TemperatureScaler(0)
        for y in ([2], [0.5], []):
            with self.assertRaises(ValueError):
                TemperatureScaler().fit([[1, 0]], y)

    def test_reliability_includes_probability_one_and_empty(self):
        result = reliability([0, 1], [0, 1])
        self.assertEqual(result["ece"], 0)
        self.assertEqual(result["bins"][-1]["count"], 1)
        self.assertIsNone(reliability([], [])["ece"])

    def test_saved_calibration_is_bound_to_model_template_and_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "temperature.json"
            kwargs = dict(names=["a", "b"], model_id="fixture", prompt_template="{}")
            TemperatureScaler(2).save(path, **kwargs)
            self.assertEqual(TemperatureScaler.load(path, **kwargs).temperature, 2)
            for changed in (dict(names=["b", "a"]), dict(model_id="other"), dict(prompt_template="a {}")):
                with self.assertRaises(ValueError):
                    TemperatureScaler.load(path, **{**kwargs, **changed})

    def test_original_margin(self):
        self.assertAlmostEqual(float(margin_confidence([[1, 1]])[0]), 0.5)


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.dets = [Detection([0, 0, 10, 10], 0.6, "cup", "a"),
                     Detection([0, 0, 10, 10], 0.4, "cup", "b")]

    def test_strategy_formulas(self):
        expected = {"noisy_or": 0.76, "max": 0.6, "weighted_mean": 0.5}
        for strategy, value in expected.items():
            result = fuse_regions(self.dets, strategy=strategy, agreement_bonus=0)
            self.assertAlmostEqual(result[0].score, value)

    def test_weights_applied_once_in_weighted_mean(self):
        result = fuse_regions(self.dets, strategy="weighted_mean", agreement_bonus=0,
                              source_weights={"a": 0.5, "b": 1})
        self.assertAlmostEqual(result[0].score, (0.6 * 0.5 + 0.4) / 1.5)

    def test_duplicates_cannot_inflate_score_votes_or_move_box(self):
        base = fuse_regions(self.dets)[0]
        extra = Detection([1, 1, 11, 11], 0.3, "cup", "a")
        result = fuse_regions(self.dets + [extra])[0]
        self.assertEqual(result.score, base.score)
        self.assertEqual(result.box, base.box)
        self.assertEqual(result.meta["votes"], 2)

    def test_rejection_is_repeatable_and_does_not_mutate(self):
        original = copy.deepcopy(self.dets)
        rejected = reject_unknown(self.dets, 0.8)
        self.assertEqual(rejected[0].meta["original_label"], "cup")
        self.assertEqual(self.dets, original)
        self.assertEqual(reject_unknown(rejected, 0.9)[0].meta["original_label"], "cup")
        self.assertEqual(reject_unknown(self.dets, 0.4)[1].label, "cup")

    def test_disabled_source_does_not_vote(self):
        result = fuse_regions(self.dets, source_weights={"a": 0})[0]
        self.assertEqual(result.meta["sources"], ["b"])
        self.assertEqual(fuse_regions(self.dets, source_weights={"a": 0, "b": 0}), [])

    def test_invalid_strategy_and_scores(self):
        with self.assertRaises(ValueError):
            fuse_regions([], strategy="invalid")
        with self.assertRaises(ValueError):
            fuse_regions([Detection([0, 0, 1, 1], float("nan"), "cup")])
        with self.assertRaises(ValueError):
            reject_unknown([], -1)


class ExperimentTests(unittest.TestCase):
    def test_image_identity_is_required_for_ap(self):
        gt = [{"image_id": "a", "label": "cup", "box": [0, 0, 10, 10]}]
        pred = [{"image_id": "b", "label": "cup", "box": [0, 0, 10, 10], "score": 0.9}]
        self.assertEqual(evaluate(pred, gt)["mAP"], 0)

    def test_global_ranking_and_one_to_one_matching(self):
        gt = [{"image_id": "a", "label": "cup", "box": [0, 0, 10, 10]},
              {"image_id": "b", "label": "cup", "box": [0, 0, 10, 10]}]
        pred = [{**gt[0], "score": 0.9}, {**gt[0], "score": 0.8}, {**gt[1], "score": 0.7}]
        self.assertAlmostEqual(evaluate(pred, gt)["mAP"], 5 / 6)

    def test_cache_validation_and_oov_samples(self):
        records = [record("a")]
        validate_records(records)
        gts = [{"image_id": "a", "label": "unknown_class", "box": [0, 0, 10, 10]}]
        x, y = naming_samples(records, gts, ["cup", "book"])
        self.assertEqual(x.shape, (1, 2))
        self.assertEqual(y.tolist(), [-1])
        with self.assertRaises(ValueError):
            validate_records(records * 2)

    def test_replay_keeps_inputs_unchanged(self):
        records = [record("a")]
        before = copy.deepcopy(records)
        predictions = replay(records, ["cup", "book"], scaler=TemperatureScaler(), threshold=0.95, bonus=0)
        self.assertEqual(predictions[0]["label"], "unknown")
        self.assertEqual(records, before)
        self.assertEqual(replay(records, ["cup", "book"], scaler=TemperatureScaler(), threshold=0.6)[0]["label"], "cup")

    def test_unknown_object_counts_exclude_background(self):
        gt = [{"image_id": "a", "label": "other", "box": [0, 0, 10, 10]}]
        predictions = [{"image_id": "a", "label": "unknown", "box": [0, 0, 10, 10], "score": 0.4},
                       {"image_id": "b", "label": "unknown", "box": [0, 0, 10, 10], "score": 0.4}]
        result = summarize(predictions, gt, ["cup", "book"])["open_set"]
        self.assertEqual(result["unknown_rejected"], 1)
        self.assertEqual(result["background_rejected"], 1)
        self.assertIsNone(result["known_false_rejection_rate"])

    def test_grid_visits_expected_values(self):
        records = [record("a")]
        gt = [{"image_id": "a", "label": "cup", "box": [0, 0, 10, 10]}]
        best, grid = tune(records, gt, ["cup", "book"], TemperatureScaler())
        self.assertEqual(len(grid), 3 * 6 * 8)
        self.assertEqual(best["f1"], 1)

    def test_nested_vocabularies_are_real_unique_names(self):
        full = experiment_lexicon(500)
        self.assertEqual(len(set(full)), 500)
        self.assertEqual(full[:100], experiment_lexicon(100))
        self.assertEqual(full[:182], experiment_lexicon(182))

    def test_cli_rejects_overlapping_validation_test_images(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache.json"
            cache.write_text(json.dumps({"per_image": [record("a")]}), encoding="utf-8")
            proc = subprocess.run([sys.executable, str(root / "tools/tune_naming_fusion.py"),
                "--validation", str(cache), "--test", str(cache), "--data", "unused", "--no-plots"], capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(b"overlap", proc.stderr)

    def test_cli_generates_fitted_artifact_and_test_report(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for split in ("validation", "test"):
                (tmp / f"{split}.json").write_text(json.dumps({"per_image": [record(split)]}), encoding="utf-8")
            data = {"images": [{"id": split} for split in ("validation", "test")],
                    "annotations": [{"image_id": split, "label": "cup", "box": [0, 0, 10, 10]}
                                    for split in ("validation", "test")]}
            (tmp / "data.json").write_text(json.dumps(data), encoding="utf-8")
            proc = subprocess.run([sys.executable, str(root / "tools/tune_naming_fusion.py"),
                "--validation", str(tmp / "validation.json"), "--test", str(tmp / "test.json"),
                "--data", str(tmp / "data.json"), "--out", str(tmp / "out"), "--sizes", "0", "--no-plots"],
                capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
            report = json.loads((tmp / "out/experiments.json").read_text(encoding="utf-8"))
            self.assertEqual(report["validation_images"], ["validation"])
            self.assertEqual(report["test_images"], ["test"])
            self.assertEqual(len(report["vocabularies"]["2"]["validation_grid"]), 144)
            self.assertTrue((tmp / "out/temperature_2.json").exists())


class PipelineTests(unittest.TestCase):
    def test_transparent_diagram_keeps_visible_black_shape(self):
        from ovd.dataset import open_rgb
        with tempfile.TemporaryDirectory() as tmp:
            image = Image.new("LA", (2, 1), (0, 0))
            image.putpixel((0, 0), (0, 255))
            path = Path(tmp) / "transparent.png"
            image.save(path)
            rgb = open_rgb(str(path))
            self.assertEqual(rgb.getpixel((0, 0)), (0, 0, 0))
            self.assertEqual(rgb.getpixel((1, 0)), (255, 255, 255))

    def test_existing_canonical_postprocess_remains_available(self):
        class Detector:
            def detect(self, image, query):
                return [Detection([0, 0, 10, 10], 0.7, "mug", "detector")]
        pipe = OVDPipeline(mode="baseline", use_canon=True, fusion_strategy="max")
        pipe._det = Detector()
        predictions, _ = pipe.run(Image.new("RGB", (20, 20)), "cup")
        self.assertEqual(predictions[0].label, "cup")

    def test_run_eval_limit_uses_only_processed_ground_truth(self):
        import run_eval
        class Pipeline:
            def __init__(self, **kwargs):
                pass
            def run(self, image, prompt):
                return [Detection([0, 0, 10, 10], 0.9, "cup")], {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.new("RGB", (20, 20)).save(tmp / "image.jpg")
            data = {"images": [{"id": iid, "file": "image.jpg"} for iid in ("a", "b")],
                    "annotations": [{"image_id": iid, "label": "cup", "box": [0, 0, 10, 10]} for iid in ("a", "b")]}
            (tmp / "data.json").write_text(json.dumps(data), encoding="utf-8")
            with patch.object(run_eval, "OVDPipeline", Pipeline), patch.object(sys, "argv", [
                "run_eval.py", "--data", str(tmp / "data.json"), "--out", str(tmp / "out"), "--limit", "1"]):
                run_eval.main()
            result = json.loads((tmp / "out/result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["image_ids"], ["a"])
            self.assertEqual(result["metrics"]["mAP"], 1)

    def test_cached_pipeline_evidence_and_fusion_without_models(self):
        class Detector:
            def detect(self, image, query):
                return [Detection([0, 0, 10, 10], 0.7, "cup", "detector")]

        class Namer:
            names, model_id, template = ["cup", "book"], "fixture", "{}"
            def score_regions(self, image, boxes):
                return np.array([[3, 1]] * len(boxes)).reshape(-1, 2)

        pipe = OVDPipeline(use_caption=False, use_prior=False, lexicon_names=["cup", "book"], save_evidence=True,
                           naming_confidence="softmax", fusion_strategy="max", agreement_bonus=0,
                           reject_threshold=0.5)
        pipe._det, pipe._namer = Detector(), Namer()
        pipe._namer_names = ["cup", "book"]
        predictions, info = pipe.run(Image.new("RGB", (20, 20)), "cup")
        self.assertEqual(predictions[0].label, "cup")
        self.assertEqual(predictions[0].meta["strategy"], "max")
        self.assertEqual(info["evidence"]["lexicon"]["logits"], [[3, 1]])
        self.assertIs(pipe._generic_detector(), pipe._det)
        self.assertIsNone(pipe._captioner)

    def test_caption_limit_handles_external_proposal_boxes(self):
        class Detector:
            def detect(self, image, query):
                return [Detection([0, 0, 10, 10], 0.7, "cup", "detector")]
        class Proposals:
            def generate(self, image):
                return [[20, 20, 30, 30]]
        class Namer:
            names, model_id, template = ["cup", "book"], "fixture", "{}"
            def score_regions(self, image, boxes):
                return np.array([[3, 1]] * len(boxes))
        class Captioner:
            def caption_boxes(self, image, boxes):
                self.boxes = boxes
                return ["a cup"] * len(boxes)
        pipe = OVDPipeline(use_prior=False, lexicon_names=["cup", "book"],
                           proposal_source="selective_search", caption_limit=2, preprocess=True)
        pipe._det, pipe._proposal_gen = Detector(), Proposals()
        pipe._namer, pipe._namer_names = Namer(), ["cup", "book"]
        pipe._captioner = Captioner()
        with patch("ovd.preprocess.preprocess_image", side_effect=lambda image: (image, ["fixture"])):
            _, info = pipe.run(Image.new("RGB", (40, 40)), "cup")
        self.assertEqual(info["proposal_source"], "selective_search")
        self.assertEqual(info["preprocess"], ["fixture"])
        self.assertEqual(len(pipe._captioner.boxes), 2)
        self.assertEqual(pipe._captioner.boxes[0], [0, 0, 10, 10])

    def test_main_cli_keeps_lexicon_choices_and_scales_gt(self):
        import run_eval
        seen = {}
        class Pipeline:
            def __init__(self, **kwargs):
                seen.update(kwargs)
            def run(self, image, prompt):
                self_size = image.size
                assert self_size == (10, 10)
                return [Detection([0, 0, 10, 10], 0.9, "cup")], {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.new("RGB", (20, 20)).save(tmp / "image.jpg")
            data = {"images": [{"id": "a", "file": "image.jpg", "width": 20, "height": 20}],
                    "annotations": [{"image_id": "a", "label": "cup", "box": [0, 0, 20, 20]}]}
            (tmp / "data.json").write_text(json.dumps(data), encoding="utf-8")
            with patch.object(run_eval, "OVDPipeline", Pipeline), patch.object(sys, "argv", [
                "run_eval.py", "--data", str(tmp / "data.json"), "--out", str(tmp / "out"),
                "--max-side", "10", "--half", "--lexicon", "data", "--caption-batch-size", "2"]):
                run_eval.main()
            result = json.loads((tmp / "out/result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["metrics"]["mAP"], 1)
            self.assertEqual(seen["lexicon_names"], ["cup"])
            self.assertTrue(seen["half"])
            self.assertEqual(seen["caption_batch_size"], 2)


if __name__ == "__main__":
    unittest.main()
