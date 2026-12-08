| Subset | n | Traditional pipeline | Raw Tesseract baseline |
|---|---|---|---|
| single digits (clean) | 40 | 75.0% | 0.0% |
| two-digit numbers (clean) | 20 | 70.0% | 0.0% |
| null plates (clean) | 10 | 100.0% | 0.0% |
| **all clean** | 70 | **77.1%** | **0.0%** |

| Robustness (digits 0-9) | n | Accuracy | dAcc vs clean |
|---|---|---|---|
| clean (same plates) | 10 | 70.0% | - |
| illuminant | 10 | 80.0% | +10.0% |
| noise | 10 | 70.0% | +0.0% |
| jpeg | 10 | 80.0% | +10.0% |
| downsample | 10 | 90.0% | +20.0% |

Latency per plate (CPU, 1 core): median 2.26 s, p95 2.43 s