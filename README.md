# Chinese clinical terminology prompts for CT pulmonary nodule segmentation

**A pre-registered benchmark of three text-driven foundation models (SAM 3, MedSAM3-v1, Medical SAM3)**

[Pre-registration (OSF)](https://doi.org/10.17605/OSF.IO/KG3V4) · [Archived release (Zenodo, concept DOI)](https://doi.org/10.5281/zenodo.25530919) · [GitHub](https://github.com/PengZhiLuo/lung-nodule-chinese-prompts)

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

Key outputs: 18,000 text-prompt case records (3 models × 20 prompts × 300 cases), 600 box-only
plus 3,600 text-plus-box records (2 models), 18,000 reference-mask sensitivity records (3
reference definitions per record in a single forward pass), 6,660 external-validation records in
LNDb (111 scans × 20 prompts × 3 models), 90,000 slice-level records, aggregated tables, figures
and analysis code.

Headline values. Mean text-prompt Dice across the 20 prompts was 0.426 (MedSAM3-v1), 0.064
(SAM 3) and 0.008 (Medical SAM3); the paired English-minus-Chinese Dice difference was 0.300,
0.211 and 0.012, respectively. The oracle box reached Dice 0.910 and 0.896 with 100% detection
and recovered every text-prompt failure. In external validation (LNDb training set, 111 scans),
mean Dice was 0.299, 0.028 and 0.001, and the paired English-minus-Chinese difference remained
positive (0.201, 0.099 and 0.003; all p < 0.001). The primary paired difference remained positive
and significant with union and intersection reference masks (all p < 1 × 10⁻³⁰). Adding a text
prompt to the oracle box produced no meaningful Dice gain (|Δ| ≤ 0.012 in all but one condition);
Medical SAM3 with `lung nodule` degraded (Δ −0.329; detection 76.7%).

The companion manuscript (Clinical Imaging submission) is not included here because it is under
review. Cite this archive and the OSF protocol if you use the code, prompts or result tables.

## Version history

- **v1.0.0 (22 December 2026).** Primary benchmark: 18,000 text-prompt records, 600 oracle-box
  records, slices, aggregated tables and figures; code and OSF registration.
- **v1.1.0 (25 December 2026).** Adds the pre-registered follow-up analyses: (i) external
  validation in 111 LNDb scans; (ii) union/intersection reference-mask sensitivity; (iii)
  exploratory text-plus-box condition (2 models × 6 prompts × 300 cases). Fixes the
  text-plus-box adapter path for Medical SAM3 and adds the analysis scripts and result tables for
  all three analyses. See `CHANGELOG.md`.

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
├── scripts/                  # figure/table generation, manuscript assembly and re-analysis
│   ├── make_ci_assets.py     # Figures 1–3 and CI tables from the result CSVs
│   ├── build_ci_manuscript.py, ci_tables.json  # assemble manuscript tables
│   ├── analyze_box_text.py   # paired text-plus-box vs box-only analyses
│   ├── run_inference_sens.py, analyze_sensitivity.py   # union/intersection sensitivity
│   ├── prepare_lndb_external.py, run_external.py, analyze_external.py  # LNDb validation
│   └── (re-analysis scripts import `config.py`/`adapters.py`; copy them next to `code/` before running)
├── CHANGELOG.md
├── LICENSE                   # MIT (code)
└── CITATION.cff
```

## Results files

| File | Rows | Content |
|---|---|---|
| `results/raw_results.csv` | 18,000 | Primary text-prompt results: one row per model × case × prompt (Dice, HD95, detected, diameters, status) |
| `results/slice_results.csv` | 90,000 | Primary per-slice metrics (model × case × slice × prompt) |
| `results/box_results.csv` | 4,200 | Oracle-box records: model, condition (`box_only` or `box+text:<prompt>`), mean slice Dice, volume Dice, HD95, detection, status |
| `results/box_text_summary.csv` | 12 | Text-plus-box vs box-only: n, Dice, ΔDice (95% CI), Wilcoxon p, BH q, detection, status counts |
| `results/box_text_vs_textonly.csv` | 12 | Text-plus-box vs text-only for the same six prompts: ΔDice (95% CI), detection, p and q |
| `results/raw_results_sens.csv` | 18,000 | Reference-mask sensitivity: consensus, union and intersection metrics per model × case × prompt (computed in one forward pass) |
| `results/sensitivity_summary.csv` | 9 | Case-mean Dice, H1 ΔDice (95% CI), p, positive/negative/zero counts and detection for each model × reference definition |
| `results/sensitivity_pairs.csv` | 45 | Pair-level (E1–E5 vs C1–C5) sensitivity results for each model × reference definition |
| `results/sensitivity_summary.json` | — | Machine-readable summary plus row-level agreement checks between the sensitivity run and the primary results |
| `results/raw_results_external.csv` | 6,660 | External validation: one row per model × LNDb scan × prompt |
| `results/external_summary.csv` | 3 | External case-mean Dice (95% CI), H1 ΔDice (95% CI), p, positive/negative/zero counts and detection |
| `results/external_summary.json` | — | External-validation machine-readable summary |
| `results/external_vs_main.csv`, `external_pairs.csv` | 3 / 15 | Main-vs-external comparison and pair-level external results |
| `results/samples_lndb.csv` | 111 | External-validation scan manifest (LNDb training scans with ≥2-reader consensus) |
| `results/samples_100.csv` | 300 | Primary sampled cases (seed 42; local path columns removed) |
| `results/lidc_gt_manifest.csv` | 300 | Reference-standard QC: readers, inter-reader Dice, texture rating, mask volumes, matching distance |
| `results/agg_<model>_<table>.csv` | per model | Aggregated Table 1 (main), Table 2 (paired), Table 3 (stratified), clinical consequences |
| `results/clinical_consequences.csv` | 20 | Exploratory simulated diameter/size-band consequences (MedSAM3-v1) |

Column conventions: `dice` in `raw_results.csv` and `raw_results_sens.csv` is case-level mean
Dice over five slices; `dice_mean_slice` in `box_results.csv` is the same quantity, whereas
`dice_vol` and `hd95_vol` are volume-level values. `detected = 1` if any slice had a non-empty
prediction with IoU ≥ 0.10; `diameter_mm` is the recorded LUNA16 nodule diameter; `d_ref_mm` and
`d_pred_mm` are maximum in-plane caliper diameters; `status` is `ok`, `empty`, or
`error:<message>`. Clinical-consequence columns are exploratory simulated quantities, not patient
outcomes.

## Reproducing the experiment

1. **Environment:** Python ≥3.12, PyTorch ≥2.7, CUDA ≥12.6. `pip install -r code/requirements.txt`.
2. **Data:** download LUNA16 (subsets 0–4) and the LIDC-IDRI XML annotations from TCIA and place
   them as described in `code/README_zh.md`; download the public model checkpoints described
   there (SAM 3, Medical SAM3, MedSAM3-v1).
3. **Sampling and reference masks:** `python code/prepare_data.py` (300 cases, seed 42) and
   `python code/lidc_gt.py` (consensus ≥2-reader masks plus stored union/intersection masks).
4. **Text prompts (primary):** `python code/run_inference.py --model sam3` (and `medsam3`,
   `joey_medsam3`; resumable; ~1–4 h per model on one modern GPU).
5. **Oracle box and text-plus-box:** `python code/run_box_prompt.py --model sam3` and `--model
   medsam3`; exploratory text-plus-box adds `--with-text "<prompt>"` for each of the six
   registered prompts.
6. **Reference-mask sensitivity:** `python scripts/run_inference_sens.py --model <model>` for the
   three models (default 20 prompts), then `python scripts/analyze_sensitivity.py --sens
   results/raw_results_sens.csv --orig results/raw_results.csv --out-dir results`.
7. **External validation (LNDb):** obtain the LNDb training CTs and masks as described in
   `scripts/prepare_lndb_external.py`, then run `scripts/run_external.py --model <model>
   --data-dir external/lndb` for the three models and `scripts/analyze_external.py` to produce
   `results/external_*` files and `results/samples_lndb.csv` (all stored flat in `results/`).
8. **Aggregation and analysis:** run `aggregate.py` per model (save each model's four tables
   under distinct names), then `python analysis/prereg_analysis.py`; text-plus-box summaries:
   `python scripts/analyze_box_text.py --csv results/box_results.csv`.

The 20 prompts, pairing map, seed, window settings and detection threshold are frozen in
`code/config.py` and match the OSF registration.

## Pre-registration, updates and deviations

The protocol, 20 prompts, reference-standard definition, primary endpoint and analysis plan were
registered before any model inference: OSF DOI [10.17605/OSF.IO/KG3V4](https://doi.org/10.17605/OSF.IO/KG3V4).
OSF Update 1 (approved 21 December 2026) disclosed execution deviations and fixed the protocols
for the three follow-up analyses before their execution; Update 2 (approved 22 December 2026)
corrected the external-validation cohort to the LNDb training set because the public test split
has no pixel-level masks; Update 3 (25 December 2026) reports the results. See the OSF
registration for the full texts and the manuscript's Limitations section for a summary.

## License

Code: MIT (`LICENSE`). Aggregated result tables and figures: CC BY 4.0. Source CT images and
LIDC-IDRI/LUNA16 annotations remain subject to TCIA data-use terms and are not redistributed.

## Citation

See `CITATION.cff`. Please cite the OSF registration (https://doi.org/10.17605/OSF.IO/KG3V4) and
the Zenodo archive: concept DOI [10.5281/zenodo.25530919](https://doi.org/10.5281/zenodo.25530919);
v1.0.0 version DOI 10.5281/zenodo.25530920; v1.1.0 version DOI is recorded on the Zenodo record
after release.
