# Chinese clinical terminology prompts for CT pulmonary nodule segmentation

**A pre-registered benchmark of three text-driven foundation models (SAM 3, MedSAM3-v1, Medical SAM3)**

[Pre-registration (OSF)](https://doi.org/10.17605/OSF.IO/KG3V4) · [GitHub](https://github.com/PengZhiLuo/lung-nodule-chinese-prompts)

## What this repository contains

This repository is the reproducibility package for a prospective, pre-registered zero-shot
benchmark of how Chinese clinical terminology affects text-prompted CT lung-nodule segmentation.
Three hundred pulmonary nodules (median diameter 8.0 mm) were sampled from LUNA16 subsets 0–4
(derived from LIDC-IDRI) with seed 42. Each nodule was evaluated on five consecutive axial slices
with 20 locked prompts (5 English atomic, 5 Chinese atomic, 5 Chinese attribute-rich, 5 mixed or
clinical) in three open-vocabulary text-promptable models: SAM 3, MedSAM3-v1 and Medical SAM3.
An oracle bounding box (derived from the reference mask) provided a spatial-prompt ceiling for
SAM 3 and Medical SAM3. Reference masks were the LIDC-IDRI consensus contours (voxels contoured
by at least two of up to four thoracic radiologists).

No CT images or patient-identifiable data are redistributed. All image data are publicly available
from The Cancer Imaging Archive (LUNA16 and LIDC-IDRI) subject to their data-use terms.

Key output: 18,000 text-prompt case records (3 models × 20 prompts × 300 cases), 600 oracle-box
records (2 models × 300 cases), 90,000 slice-level records, aggregated result tables, the
analysis code and derived figures. Headline values: mean Dice across 20 prompts was 0.426
(MedSAM3-v1), 0.064 (SAM 3) and 0.008 (Medical SAM3); the paired English-minus-Chinese Dice
difference was 0.300, 0.211 and 0.012, respectively; the oracle box reached Dice 0.910 and
0.896 with 100% detection and recovered every text-prompt failure.

The companion manuscript (Clinical Imaging submission) is not included here because it is under
review. Cite this archive and the OSF protocol if you use the code, prompts or result tables.

## Repository layout

```
.
├── code/                     # inference, reference-standard and aggregation scripts (Python)
│   ├── config.py             # the 20 locked prompts, seed 42, windowing, detection threshold
│   ├── adapters.py           # uniform adapters for SAM 3, Medical SAM3, MedSAM3-v1, mock
│   ├── lidc_gt.py            # LIDC-IDRI XML contours -> consensus/union/intersection masks
│   ├── prepare_data.py       # fixed-seed case sampling and 5-slice extraction
│   ├── run_inference.py      # text-prompt inference (resumable)
│   ├── run_box_prompt.py     # oracle-box (box-only) and text-plus-box inference
│   ├── aggregate.py          # result tables, paired tests, clinical-consequence metrics
│   ├── metrics.py            # Dice, IoU, HD95, detection helpers
│   └── README_zh.md          # detailed set-up notes (Chinese)
├── results/                  # CSV result tables (see "Results files" below)
├── analysis/                 # pre-registered statistical analysis and its outputs
│   ├── prereg_analysis.py    # H1–H4 tests, bootstrap CIs, BH-FDR, McNemar, Wilson CIs
│   ├── prereg_analysis.json  # machine-readable analysis output
│   ├── results_stats.txt     # console summary
│   └── tables_preview.md     # manuscript tables
├── figures/                  # Figure 1–3 (300 dpi PNG)
├── scripts/                  # figure/table generation, manuscript assembly and optional re-analysis
│   ├── make_ci_assets.py     # Figures 1–3 and CI tables from the result CSVs
│   ├── build_ci_manuscript.py, ci_tables.json  # assemble the submitted manuscript tables
│   ├── analyze_box_text.py   # exploratory text-plus-box summary
│   ├── run_inference_sens.py, analyze_sensitivity.py   # union/intersection reference-standard sensitivity (re-runs inference)
│   ├── prepare_lndb_external.py, run_external.py, analyze_external.py  # external validation in LNDb
│   └── (re-analysis scripts import `config.py`/`adapters.py`; copy them next to `code/` before running)
├── LICENSE                   # MIT (code)
└── CITATION.cff
```

## Results files

| File | Rows | Content |
|---|---|---|
| `results/raw_results.csv` | 18,000 | One row per model × case × prompt: Dice, HD95, detected, predicted/reference diameter, status |
| `results/slice_results.csv` | 90,000 | One row per model × case × slice × prompt (per-slice metrics) |
| `results/box_results.csv` | 600 (+ text-plus-box if run) | Oracle-box records: model, condition (`box_only` or `box+text:<prompt>`), Dice, HD95, detection, status |
| `results/samples_100.csv` | 300 | Sampled cases with seed 42, nodule centre/diameter/slice count (local path columns removed) |
| `results/lidc_gt_manifest.csv` | 300 | Reference-standard QC: readers, inter-reader Dice, texture rating, mask volumes, matching distance |
| `results/agg_<model>_<table>.csv` | per model | Aggregated Table 1 (main), Table 2 (paired), Table 3 (stratified), clinical consequences |
| `results/clinical_consequences.csv` | 20 | Exploratory simulated diameter/size-band consequences (MedSAM3-v1) |

Column conventions: `dice` is case-level per-slice mean Dice over five slices; `detected = 1` if any
slice had a non-empty prediction with IoU ≥ 0.10; `diameter_mm` is the recorded LUNA16 nodule
diameter; `d_ref_mm` and `d_pred_mm` are maximum in-plane caliper diameters; `status` is `ok`,
`empty`, or `error:<message>`. Clinical-consequence columns are exploratory simulated quantities,
not patient outcomes.

## Reproducing the experiment

1. **Environment:** Python ≥3.12, PyTorch ≥2.7, CUDA ≥12.6. `pip install -r code/requirements.txt`.
2. **Data:** download LUNA16 (subsets 0–4) and the LIDC-IDRI XML annotations from TCIA and place
   them as described in `code/README_zh.md`; download the public model checkpoints described
   there (SAM 3, Medical SAM3, MedSAM3-v1).
3. **Sampling and reference masks:** `python code/prepare_data.py` (300 cases, seed 42) and
   `python code/lidc_gt.py` (consensus ≥2-reader masks plus stored union/intersection masks).
4. **Text prompts:** `python code/run_inference.py --model sam3` (and `medsam3`, `joey_medsam3`;
   resumable; ~1–4 h per model on one modern GPU).
5. **Oracle box:** `python code/run_box_prompt.py --model sam3` and `--model medsam3`.
   Exploratory text-plus-box: add `--with-text "<prompt>"` (see the release notes).
6. **Aggregation and analysis:** run `aggregate.py` per model (save each model's four tables
   under distinct names), then `python analysis/prereg_analysis.py`.

The 20 prompts, pairing map, seed, window settings and detection threshold are frozen in
`code/config.py` and match the OSF registration.

## Pre-registration and deviations

The protocol, 20 prompts, reference-standard definition, primary endpoint and analysis plan were
registered before any model inference: OSF DOI [10.17605/OSF.IO/KG3V4](https://doi.org/10.17605/OSF.IO/KG3V4).
Execution deviations (text-plus-box exploratory condition, union/intersection sensitivity
analyses, texture grade granularity) are documented in an OSF registered update and in the
manuscript's Limitations section.

## License

Code: MIT (`LICENSE`). Aggregated result tables and figures: CC BY 4.0. Source CT images and
LIDC-IDRI/LUNA16 annotations remain subject to TCIA data-use terms and are not redistributed.

## Citation

See `CITATION.cff`. Please cite the OSF registration and the Zenodo archive DOI.
