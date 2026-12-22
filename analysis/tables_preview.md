| Group | Language | Prompt | n | Dice, mean ± SD | HD95 (mm), mean ± SD | Detection rate | Technical failures, n |
|---|---|---|---|---|---|---|---|
| A (English atomic) | en | `lung nodule` | 300 | 0.687 ± 0.251 | 52.3 ± 74.0 | 97.0% | 0 |
| A (English atomic) | en | `lesion` | 300 | 0.614 ± 0.310 | 59.2 ± 73.3 | 95.7% | 0 |
| D (Mixed/clinical) | zh | `肺内小结节伴毛刺` | 300 | 0.573 ± 0.308 | 64.4 ± 71.5 | 92.0% | 0 |
| A (English atomic) | en | `tumor` | 300 | 0.554 ± 0.335 | 73.4 ± 80.3 | 87.7% | 0 |
| B (Chinese atomic) | zh | `肺部结节` | 300 | 0.552 ± 0.322 | 65.8 ± 73.1 | 89.0% | 0 |
| D (Mixed/clinical) | mix | `肺结节 nodule` | 300 | 0.523 ± 0.343 | 71.0 ± 77.7 | 87.3% | 0 |
| D (Mixed/clinical) | zh | `直径大于5mm的肺结节` | 300 | 0.522 ± 0.342 | 69.9 ± 72.7 | 90.3% | 0 |
| C (Chinese attribute-rich) | zh | `胸膜下结节` | 300 | 0.518 ± 0.336 | 68.4 ± 71.3 | 85.0% | 0 |
| D (Mixed/clinical) | zh | `右肺上叶磨玻璃结节` | 300 | 0.500 ± 0.336 | 75.6 ± 73.0 | 85.3% | 0 |
| C (Chinese attribute-rich) | zh | `带毛刺的肺结节` | 300 | 0.498 ± 0.343 | 75.4 ± 71.8 | 87.0% | 0 |
| D (Mixed/clinical) | mix | `ground-glass nodule 磨玻璃结节` | 300 | 0.475 ± 0.344 | 80.0 ± 80.8 | 82.7% | 0 |
| C (Chinese attribute-rich) | zh | `磨玻璃结节` | 300 | 0.457 ± 0.372 | 83.9 ± 83.7 | 83.0% | 0 |
| A (English atomic) | en | `pulmonary nodule` | 300 | 0.426 ± 0.343 | 85.2 ± 80.6 | 81.3% | 0 |
| C (Chinese attribute-rich) | zh | `右肺上叶结节` | 300 | 0.415 ± 0.350 | 86.6 ± 72.2 | 74.7% | 0 |
| B (Chinese atomic) | zh | `肺结节` | 300 | 0.385 ± 0.373 | 91.7 ± 80.7 | 75.0% | 0 |
| A (English atomic) | en | `nodule` | 300 | 0.335 ± 0.352 | 94.0 ± 74.5 | 66.3% | 0 |
| C (Chinese attribute-rich) | zh | `实性肺结节` | 300 | 0.312 ± 0.340 | 89.3 ± 63.1 | 60.3% | 0 |
| B (Chinese atomic) | zh | `结节` | 300 | 0.117 ± 0.278 | 139.2 ± 71.2 | 23.0% | 0 |
| B (Chinese atomic) | zh | `病灶` | 300 | 0.045 ± 0.163 | 145.6 ± 63.7 | 10.0% | 0 |
| B (Chinese atomic) | zh | `肿瘤` | 300 | 0.019 ± 0.076 | 164.6 ± 53.5 | 5.0% | 0 |

| Model | English prompt | Chinese prompt | Dice (EN) | Dice (ZH) | Δ (EN−ZH) [95% CI] | Detection (EN) | Detection (ZH) | p | q (BH) |
|---|---|---|---|---|---|---|---|---|---|
| SAM3 | `nodule` | `结节` | 0.036 | 0.007 | 0.029 [0.014, 0.046] | 19.3% | 0.7% | 0.137 | 0.137 |
| SAM3 | `lung nodule` | `肺结节` | 0.326 | 0.008 | 0.318 [0.278, 0.361] | 64.3% | 0.3% | <0.001 | <0.001 |
| SAM3 | `pulmonary nodule` | `肺部结节` | 0.188 | 0.007 | 0.181 [0.147, 0.219] | 34.0% | 0.0% | <0.001 | <0.001 |
| SAM3 | `lesion` | `病灶` | 0.311 | 0.004 | 0.307 [0.267, 0.347] | 62.3% | 0.0% | <0.001 | <0.001 |
| SAM3 | `tumor` | `肿瘤` | 0.258 | 0.038 | 0.220 [0.183, 0.256] | 51.3% | 13.7% | <0.001 | <0.001 |
| Medical SAM3 | `nodule` | `结节` | 0.004 | 0.008 | -0.004 [-0.011, 0.001] | 0.7% | 2.3% | <0.001 | <0.001 |
| Medical SAM3 | `lung nodule` | `肺结节` | 0.008 | 0.003 | 0.005 [0.003, 0.007] | 0.0% | 0.7% | <0.001 | <0.001 |
| Medical SAM3 | `pulmonary nodule` | `肺部结节` | 0.007 | 0.006 | 0.001 [-0.006, 0.005] | 0.0% | 1.0% | <0.001 | <0.001 |
| Medical SAM3 | `lesion` | `病灶` | 0.010 | 0.002 | 0.008 [0.006, 0.010] | 0.0% | 0.7% | <0.001 | <0.001 |
| Medical SAM3 | `tumor` | `肿瘤` | 0.054 | 0.004 | 0.049 [0.031, 0.070] | 16.7% | 0.7% | <0.001 | <0.001 |
| MedSAM3-v1 | `nodule` | `结节` | 0.335 | 0.117 | 0.218 [0.185, 0.254] | 66.3% | 23.0% | <0.001 | <0.001 |
| MedSAM3-v1 | `lung nodule` | `肺结节` | 0.687 | 0.385 | 0.303 [0.264, 0.340] | 97.0% | 75.0% | <0.001 | <0.001 |
| MedSAM3-v1 | `pulmonary nodule` | `肺部结节` | 0.426 | 0.552 | -0.126 [-0.157, -0.095] | 81.3% | 89.0% | <0.001 | <0.001 |
| MedSAM3-v1 | `lesion` | `病灶` | 0.614 | 0.045 | 0.568 [0.532, 0.602] | 95.7% | 10.0% | <0.001 | <0.001 |
| MedSAM3-v1 | `tumor` | `肿瘤` | 0.554 | 0.019 | 0.535 [0.499, 0.572] | 87.7% | 5.0% | <0.001 | <0.001 |

| Prompt | Group | SAM3 Dice | Medical SAM3 Dice | MedSAM3-v1 Dice | SAM3 detection | Medical SAM3 detection | MedSAM3-v1 detection |
|---|---|---|---|---|---|---|---|
| `lung nodule` | A (English atomic) | 0.326 | 0.008 | 0.687 | 64.3% | 0.0% | 97.0% |
| `lesion` | A (English atomic) | 0.311 | 0.010 | 0.614 | 62.3% | 0.0% | 95.7% |
| `肺内小结节伴毛刺` | D (Mixed/clinical) | 0.008 | 0.007 | 0.573 | 0.3% | 2.0% | 92.0% |
| `tumor` | A (English atomic) | 0.258 | 0.054 | 0.554 | 51.3% | 16.7% | 87.7% |
| `肺部结节` | B (Chinese atomic) | 0.007 | 0.006 | 0.552 | 0.0% | 1.0% | 89.0% |
| `肺结节 nodule` | D (Mixed/clinical) | 0.007 | 0.003 | 0.523 | 0.0% | 0.7% | 87.3% |
| `直径大于5mm的肺结节` | D (Mixed/clinical) | 0.009 | 0.006 | 0.522 | 0.7% | 1.3% | 90.3% |
| `胸膜下结节` | C (Chinese attribute-rich) | 0.009 | 0.005 | 0.518 | 0.7% | 1.3% | 85.0% |
| `右肺上叶磨玻璃结节` | D (Mixed/clinical) | 0.007 | 0.006 | 0.500 | 0.7% | 2.7% | 85.3% |
| `带毛刺的肺结节` | C (Chinese attribute-rich) | 0.008 | 0.003 | 0.498 | 0.3% | 0.3% | 87.0% |
| `ground-glass nodule 磨玻璃结节` | D (Mixed/clinical) | 0.020 | 0.005 | 0.475 | 10.0% | 1.3% | 82.7% |
| `磨玻璃结节` | C (Chinese attribute-rich) | 0.007 | 0.005 | 0.457 | 0.0% | 1.7% | 83.0% |
| `pulmonary nodule` | A (English atomic) | 0.188 | 0.007 | 0.426 | 34.0% | 0.0% | 81.3% |
| `右肺上叶结节` | C (Chinese attribute-rich) | 0.008 | 0.016 | 0.415 | 0.3% | 4.0% | 74.7% |
| `肺结节` | B (Chinese atomic) | 0.008 | 0.003 | 0.385 | 0.3% | 0.7% | 75.0% |
| `nodule` | A (English atomic) | 0.036 | 0.004 | 0.335 | 19.3% | 0.7% | 66.3% |
| `实性肺结节` | C (Chinese attribute-rich) | 0.008 | 0.002 | 0.312 | 0.7% | 0.7% | 60.3% |
| `结节` | B (Chinese atomic) | 0.007 | 0.008 | 0.117 | 0.7% | 2.3% | 23.0% |
| `病灶` | B (Chinese atomic) | 0.004 | 0.002 | 0.045 | 0.0% | 0.7% | 10.0% |
| `肿瘤` | B (Chinese atomic) | 0.038 | 0.004 | 0.019 | 13.7% | 0.7% | 5.0% |

| Prompt | Group | Relative diameter error, median | >25% error, proportion | Lung-RADS v2026 size-band change, solid nodules | ≥2 mm shift, proportion |
|---|---|---|---|---|---|
| `lung nodule` | A (English atomic) | 12.3% | 21.3% | 32.1% | 39.0% |
| `lesion` | A (English atomic) | 14.4% | 37.3% | 44.9% | 51.7% |
| `肺内小结节伴毛刺` | D (Mixed/clinical) | 18.5% | 37.7% | 39.7% | 58.0% |
| `tumor` | A (English atomic) | 22.0% | 47.7% | 46.2% | 58.7% |
| `肺部结节` | B (Chinese atomic) | 17.2% | 38.0% | 44.4% | 58.7% |
| `肺结节 nodule` | D (Mixed/clinical) | 21.6% | 47.0% | 51.3% | 64.3% |
| `直径大于5mm的肺结节` | D (Mixed/clinical) | 19.9% | 44.0% | 47.9% | 64.3% |
| `胸膜下结节` | C (Chinese attribute-rich) | 18.3% | 38.3% | 43.6% | 58.7% |
| `右肺上叶磨玻璃结节` | D (Mixed/clinical) | 22.3% | 46.7% | 50.4% | 66.0% |
| `带毛刺的肺结节` | C (Chinese attribute-rich) | 23.5% | 49.0% | 48.7% | 68.3% |
| `ground-glass nodule 磨玻璃结节` | D (Mixed/clinical) | 37.7% | 57.0% | 51.3% | 65.3% |
| `磨玻璃结节` | C (Chinese attribute-rich) | 28.2% | 51.7% | 51.7% | 69.3% |
| `pulmonary nodule` | A (English atomic) | 71.5% | 67.3% | 56.8% | 74.0% |
| `右肺上叶结节` | C (Chinese attribute-rich) | 26.5% | 51.0% | 54.3% | 67.3% |
| `肺结节` | B (Chinese atomic) | 58.9% | 59.0% | 54.3% | 76.7% |
| `nodule` | A (English atomic) | 47.5% | 60.0% | 57.7% | 74.0% |
| `实性肺结节` | C (Chinese attribute-rich) | 31.0% | 54.3% | 52.6% | 73.3% |
| `结节` | B (Chinese atomic) | 955.0% | 85.3% | 67.9% | 93.0% |
| `病灶` | B (Chinese atomic) | 874.5% | 88.7% | 68.4% | 94.0% |
| `肿瘤` | B (Chinese atomic) | 1362.3% | 99.3% | 69.2% | 99.7% |