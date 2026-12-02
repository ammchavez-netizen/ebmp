## Robustness on new faces

Full pipeline: yunet face detector, match_training resize, T = 9.733, "Not sure" below 58%.

| Set | Condition | Images | Face found | Accuracy | Macro-F1 | "Not sure" | Accuracy when sure |
|---|---|---|---|---|---|---|---|
| JAFFE | frontal | 213 | 100.0% | 35.2% | 0.286 | 68.1% | 64.7% |
| KDEF | full left | 980 | 99.6% | 16.9% | 0.126 | 92.1% | 15.6% |
| KDEF | half left | 979 | 99.7% | 28.8% | 0.242 | 90.6% | 44.6% |
| KDEF | straight | 980 | 100.0% | 42.1% | 0.380 | 73.0% | 75.8% |
| KDEF | half right | 979 | 99.9% | 26.3% | 0.225 | 80.0% | 33.7% |
| KDEF | full right | 980 | 99.6% | 16.3% | 0.089 | 70.0% | 19.5% |
| Lighting | gamma 0.5 | 1193 | 100.0% | 41.2% | 0.366 | 70.7% | 72.9% |
| Lighting | gamma 1.0 | 1193 | 100.0% | 40.9% | 0.366 | 72.1% | 73.6% |
| Lighting | gamma 2.0 | 1193 | 100.0% | 36.8% | 0.304 | 73.8% | 67.4% |
| Lighting | gamma 3.0 | 1193 | 100.0% | 32.9% | 0.259 | 76.7% | 54.3% |
| Resize | INTER_LINEAR | 1193 | 100.0% | 35.5% | 0.290 | 77.1% | 63.0% |
| Resize | match_training | 1193 | 100.0% | 40.9% | 0.366 | 72.1% | 73.6% |
