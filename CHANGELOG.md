# Changelog

## v1.1.0 — 25 December 2026

Pre-registered follow-up analyses added (OSF Update 1 protocols; OSF Update 2 external cohort
correction; results reported in OSF Update 3).

### New results

- **External validation (LNDb training set, 111 scans; 6,660 records).** Stored flat in `results/`:
  `raw_results_external.csv`, `external_summary.csv`, `external_summary.json`, `external_vs_main.csv`,
  `external_pairs.csv` and `samples_lndb.csv`.
  Case-mean Dice: MedSAM3-v1 0.299, SAM 3 0.028, Medical SAM3 0.001; paired English–Chinese
  differences 0.201, 0.099 and 0.003 (all p < 0.001); prompt ranking preserved (ρ = 0.964 and
  0.851 for MedSAM3-v1 and SAM 3).
- **Union/intersection reference-mask sensitivity (300 cases × 20 prompts × 3 models; 18,000
  records).** `results/raw_results_sens.csv`, `sensitivity_summary.csv`,
  `sensitivity_pairs.csv`, `sensitivity_summary.json`. The primary paired difference remained
  positive and significant under every reference definition (all p < 1 × 10⁻³⁰).
- **Exploratory text-plus-box condition (SAM 3 and Medical SAM3 × 6 prompts × 300 cases; 3,600
  records + 600 box-only records).** `results/box_results.csv` (4,200 rows),
  `box_text_summary.csv`, `box_text_vs_textonly.csv`. Adding text to the oracle box produced no
  meaningful Dice gain in all but one condition; Medical SAM3 with `lung nodule` degraded by
  −0.329 Dice with detection falling to 76.7%.

### Code and scripts

- `code/adapters.py`: fixed the Medical SAM3 text-plus-box path so CUDA masks/scores are moved to
  NumPy before best-mask selection (`_tensors_to_np`).
- Added/updated scripts in `scripts/`: `run_inference_sens.py`, `analyze_sensitivity.py`,
  `prepare_lndb_external.py`, `run_external.py`, `analyze_external.py`, `analyze_box_text.py`.
- `README.md` updated with v1.1.0 files, headline values and reproduction steps.
- `CITATION.cff` version 1.1.0 (date-released 2026-12-25).

### Notes

- The sensitivity re-run was performed in a separate session on a different GPU. Consensus
  aggregate estimates agreed with the primary analysis within 0.001 (case-mean Dice) and 0.0012
  (H1 ΔDice); per-record values showed small numerical variation attributable to non-deterministic
  GPU execution. Consensus, union and intersection outcomes were computed in the same forward
  pass, so the paired sensitivity comparison is internally consistent.
- `results/raw_results_sens_slices.csv` (270,000 per-slice rows for the sensitivity run) is not
  included in the repository to keep the archive compact; the case-level file contains all
  analysis endpoints.

## v1.0.0 — 22 December 2026

Initial archived release: primary pre-registered benchmark (300 nodules × 20 locked prompts ×
3 models; 18,000 text-prompt records; 600 oracle-box records), slice-level results, aggregated
tables, figures, analysis code, OSF registration linkage and Zenodo archive.
