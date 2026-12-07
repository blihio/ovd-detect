# Member C: held-out experiments

Parameters selected on validation images only; all table scores below are from test images.

Open-set counts classify matched output regions; unmatched background is counted separately.
They do not measure recall of objects that never produced a proposal.

| Vocabulary | Variant | mAP@0.5 | mAP_rare | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 500 | detector_only | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 500 | margin | 0.2595 | 0.2232 | 0.3770 | 0.2771 | 0.3194 |
| 500 | softmax | 0.1498 | 0.1607 | 0.4333 | 0.1566 | 0.2301 |
| 500 | temperature | 0.1727 | 0.1607 | 0.4286 | 0.1807 | 0.2542 |
| 500 | noisy_or | 0.1727 | 0.1607 | 0.4286 | 0.1807 | 0.2542 |
| 500 | max | 0.2128 | 0.1607 | 0.4130 | 0.2289 | 0.2946 |
| 500 | weighted_mean | 0.1933 | 0.1607 | 0.4359 | 0.2048 | 0.2787 |
| 500 | without_detector | 0.1727 | 0.1607 | 0.4286 | 0.1807 | 0.2542 |
| 500 | without_lexicon | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 500 | without_caption | 0.1259 | 0.1250 | 0.3846 | 0.1205 | 0.1835 |
| 500 | without_agreement | 0.1727 | 0.1607 | 0.4412 | 0.1807 | 0.2564 |

Skipped vocabulary sizes: []

Temperature scaling preserves naming rank; any detection AP change comes from scores, rejection, or fusion.
A full-vocabulary caption/detector source is held fixed when varying the retrieval vocabulary.
Check experiments.json for case counts: fewer than three examples means that requirement is still unmet.
