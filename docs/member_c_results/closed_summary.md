# Member C: held-out experiments

Parameters selected on validation images only; all table scores below are from test images.

Open-set counts classify matched output regions; unmatched background is counted separately.
They do not measure recall of objects that never produced a proposal.

| Vocabulary | Variant | mAP@0.5 | mAP_rare | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 100 | detector_only | 0.2983 | 0.0060 | 0.1289 | 0.4915 | 0.2042 |
| 100 | margin | 0.2234 | 0.0000 | 0.4516 | 0.4746 | 0.4628 |
| 100 | softmax | 0.1962 | 0.0000 | 0.4898 | 0.4068 | 0.4444 |
| 100 | temperature | 0.1962 | 0.0000 | 0.4898 | 0.4068 | 0.4444 |
| 100 | noisy_or | 0.1962 | 0.0000 | 0.4898 | 0.4068 | 0.4444 |
| 100 | max | 0.1052 | 0.0000 | 0.6316 | 0.2034 | 0.3077 |
| 100 | weighted_mean | 0.2232 | 0.0000 | 0.4407 | 0.4407 | 0.4407 |
| 100 | without_detector | 0.0824 | 0.0000 | 0.5500 | 0.1864 | 0.2785 |
| 100 | without_lexicon | 0.0805 | 0.0000 | 0.5714 | 0.1356 | 0.2192 |
| 100 | without_caption | 0.1137 | 0.0000 | 0.5714 | 0.2034 | 0.3000 |
| 100 | without_agreement | 0.0797 | 0.0000 | 0.6429 | 0.1525 | 0.2466 |
| 182 | detector_only | 0.2983 | 0.0060 | 0.1822 | 0.4505 | 0.2595 |
| 182 | margin | 0.4684 | 0.3978 | 0.4528 | 0.5275 | 0.4873 |
| 182 | softmax | 0.4344 | 0.3353 | 0.5542 | 0.5055 | 0.5287 |
| 182 | temperature | 0.4344 | 0.3353 | 0.5542 | 0.5055 | 0.5287 |
| 182 | noisy_or | 0.4344 | 0.3353 | 0.5542 | 0.5055 | 0.5287 |
| 182 | max | 0.4437 | 0.3353 | 0.4414 | 0.5385 | 0.4851 |
| 182 | weighted_mean | 0.4005 | 0.2996 | 0.4674 | 0.4725 | 0.4699 |
| 182 | without_detector | 0.2962 | 0.2996 | 0.5490 | 0.3077 | 0.3944 |
| 182 | without_lexicon | 0.1477 | 0.0357 | 0.5758 | 0.2088 | 0.3065 |
| 182 | without_caption | 0.2998 | 0.2639 | 0.6042 | 0.3187 | 0.4173 |
| 182 | without_agreement | 0.3000 | 0.2639 | 0.6078 | 0.3407 | 0.4366 |
| 500 | detector_only | 0.2983 | 0.0060 | 0.1822 | 0.4505 | 0.2595 |
| 500 | margin | 0.4560 | 0.3978 | 0.3577 | 0.5385 | 0.4298 |
| 500 | softmax | 0.4168 | 0.3353 | 0.4842 | 0.5055 | 0.4946 |
| 500 | temperature | 0.4141 | 0.3353 | 0.4894 | 0.5055 | 0.4973 |
| 500 | noisy_or | 0.4141 | 0.3353 | 0.4894 | 0.5055 | 0.4973 |
| 500 | max | 0.4117 | 0.3353 | 0.4694 | 0.5055 | 0.4868 |
| 500 | weighted_mean | 0.3370 | 0.2996 | 0.4932 | 0.3956 | 0.4390 |
| 500 | without_detector | 0.2938 | 0.2996 | 0.4746 | 0.3077 | 0.3733 |
| 500 | without_lexicon | 0.2197 | 0.0357 | 0.5577 | 0.3187 | 0.4056 |
| 500 | without_caption | 0.3410 | 0.2639 | 0.5873 | 0.4066 | 0.4805 |
| 500 | without_agreement | 0.4040 | 0.3353 | 0.5238 | 0.4835 | 0.5029 |

Skipped vocabulary sizes: []

Temperature scaling preserves naming rank; any detection AP change comes from scores, rejection, or fusion.
A full-vocabulary caption/detector source is held fixed when varying the retrieval vocabulary.
Check experiments.json for case counts: fewer than three examples means that requirement is still unmet.
