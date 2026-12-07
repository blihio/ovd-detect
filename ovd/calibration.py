"""Temperature scaling and reliability metrics (NumPy only).

Fit on held-out, in-vocabulary regions. Softmax confidence is conditional on
the candidate vocabulary; it is not a probability that an object is known.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def probabilities(logits, temperature=1.0):
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("logits must be finite (N, C), with C >= 2")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    # Subtract before division to avoid overflow for very small temperatures.
    z = (x - x.max(axis=1, keepdims=True)) / temperature
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(logits, targets, temperature=1.0):
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets)
    probabilities(x, temperature)  # validate shape, finite values and T
    if y.shape != (len(x),) or not len(y) or y.dtype.kind not in "iu":
        raise ValueError("targets must be a nonempty integer vector")
    if (y < 0).any() or (y >= x.shape[1]).any():
        raise ValueError("targets must index the candidate vocabulary")
    z = (x - x.max(axis=1, keepdims=True)) / temperature
    return float(np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(y)), y]))


@dataclass
class TemperatureScaler:
    temperature: float = 1.0

    def __post_init__(self):
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be positive and finite")

    def fit(self, logits, targets):
        """Minimize multiclass NLL on T in [0.01, 100], without SciPy."""
        nll(logits, targets)
        # NLL is convex in inverse temperature. Golden-section search works
        # on log(T) because the objective is unimodal there as well.
        lo, hi = np.log(0.01), np.log(100.0)
        ratio = (np.sqrt(5.0) - 1.0) / 2.0
        a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        fa, fb = nll(logits, targets, np.exp(a)), nll(logits, targets, np.exp(b))
        for _ in range(80):
            if fa <= fb:
                hi, b, fb = b, a, fa
                a = hi - ratio * (hi - lo)
                fa = nll(logits, targets, np.exp(a))
            else:
                lo, a, fa = a, b, fb
                b = lo + ratio * (hi - lo)
                fb = nll(logits, targets, np.exp(b))
        candidates = [0.01, 1.0, 100.0, float(np.exp((lo + hi) / 2))]
        self.temperature = min(candidates, key=lambda t: nll(logits, targets, t))
        return self

    def predict_proba(self, logits):
        return probabilities(logits, self.temperature)

    def save(self, path, *, names, model_id, prompt_template):
        payload = {**asdict(self), "version": 1, "names": list(names),
                   "model_id": model_id, "prompt_template": prompt_template}
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path, *, names, model_id, prompt_template):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = {"version": 1, "names": list(names), "model_id": model_id,
                    "prompt_template": prompt_template}
        if any(payload.get(k) != v for k, v in expected.items()):
            raise ValueError("calibration model/template/vocabulary mismatch; refit for this configuration")
        return cls(payload["temperature"])


def reliability(confidence, correct, bins=10):
    """Top-label ECE, Brier score, and equal-width reliability bins."""
    p, y = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    if p.ndim != 1 or y.shape != p.shape or bins < 1:
        raise ValueError("confidence and correctness must be matching vectors")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("confidence must be finite probabilities")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("correctness must be binary")
    ids = np.minimum((p * bins).astype(int), bins - 1)
    rows, ece = [], 0.0
    for i in range(bins):
        mask = ids == i
        count = int(mask.sum())
        conf = float(p[mask].mean()) if count else None
        acc = float(y[mask].mean()) if count else None
        if count:
            ece += count / len(p) * abs(conf - acc)
        rows.append({"lower": i / bins, "upper": (i + 1) / bins,
                     "count": count, "confidence": conf, "accuracy": acc})
    return {"count": len(p), "ece": ece if len(p) else None,
            "brier": float(np.mean((p - y) ** 2)) if len(p) else None, "bins": rows}


def margin_confidence(logits):
    """The original top-1/top-2 margin sigmoid, for a fair ablation."""
    x = np.asarray(logits, dtype=float)
    probabilities(x)  # shared validation
    best = np.sort(x, axis=1)[:, -2:]
    return 1.0 / (1.0 + np.exp(-np.clip(best[:, 1] - best[:, 0], 0, 700)))
