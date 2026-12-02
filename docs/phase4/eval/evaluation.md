## Model evaluation (2026-12-02)

Data: 7066 validation images, split stratified 50/50, seed 42 into 3533 calibration and 3533 test images.
Resize mode chosen on the calibration half: **match_training** (test-half accuracy: INTER_LINEAR 50.3%, match_training 51.6%).

| Test half | Before calibration | After calibration |
|---|---|---|
| Accuracy | 51.6% | 51.6% (unchanged) |
| Macro-F1 | 0.468 | 0.468 (unchanged) |
| Mean confidence | 95.0% | 52.5% |
| Expected calibration error | 0.434 | 0.034 |
| Negative log-likelihood | 6.703 | 1.367 |
| Brier score | 0.899 | 0.637 |

Temperature T = 9.734 (fitted on the calibration half; T > 1 means the raw scores were overconfident).

| "Not sure" threshold | Answered | Accuracy when answered |
|---|---|---|
| Old: 55% on raw scores | 98.1% | 52.2% |
| New: 58% on calibrated scores (target 70%) | 39.0% | 69.3% |

| Class | Recall | Precision | F1 | Test images |
|---|---|---|---|---|
| angry | 40.0% | 49.2% | 0.441 | 480 |
| disgust | 21.8% | 85.7% | 0.348 | 55 |
| fear | 26.5% | 38.0% | 0.312 | 509 |
| happy | 69.2% | 76.9% | 0.729 | 913 |
| neutral | 74.3% | 36.9% | 0.493 | 608 |
| sad | 23.4% | 44.5% | 0.306 | 569 |
| surprise | 67.2% | 62.8% | 0.649 | 399 |

Release gate: **PASS**
- macro-F1 not worse than current model: BASELINE (no stored evaluation; this run becomes the baseline)
- calibration error <= 0.05 (QA4 target): PASS (0.0344)
