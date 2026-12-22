"""
外部验证（LNDb）结果汇总：按预注册同一套主分析口径算 H1 及总体指标，并与主队列并排。

用法：
  python analyze_external.py --ext external/lndb/results/raw_results_external.csv \
      --samples external/lndb/samples_lndb.csv --main results/raw_results.csv \
      --out-dir external/lndb/results

输出：
  external_summary.csv / external_summary.json
  external_pairs.csv         （各模型 5 组中英配对差值）
  external_vs_main.csv       （若给了 --main：主队列 vs 外部验证 并排）
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

MODELS = ["sam3", "medsam3", "joey_medsam3"]
PAIRS = [("E1", "C1"), ("E2", "C2"), ("E3", "C3"), ("E4", "C4"), ("E5", "C5")]
B = 2000


def boot_ci(x, rng):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0 or np.all(x == 0):
        return float("nan")
    try:
        return float(wilcoxon(x).pvalue)
    except Exception:
        return float("nan")


def h1_by_model(df, rng):
    out = {}
    for m in df["model"].astype(str).unique():
        sub = df[df["model"].astype(str) == m]
        piv = sub.pivot_table(index="case_id", columns="prompt_id", values="dice", aggfunc="first")
        if not all(e in piv.columns and z in piv.columns for e, z in PAIRS):
            continue
        d = pd.concat([piv[e] - piv[z] for e, z in PAIRS], axis=1).mean(axis=1).dropna()
        lo, hi = boot_ci(d.values, rng)
        case_mean = sub.groupby("case_id")["dice"].mean()
        lo_c, hi_c = boot_ci(case_mean.values, rng)
        out[m] = dict(
            n_cases=int(sub["case_id"].nunique()), n_records=int(len(sub)),
            case_mean_dice=float(case_mean.mean()), case_mean_ci_lo=lo_c, case_mean_ci_hi=hi_c,
            pooled_dice=float(sub["dice"].mean()),
            detection_overall=float(sub["detected"].mean()),
            hd95_detected_mean=float(sub.loc[sub["detected"] == 1, "hd95"].mean()),
            h1_mean=float(d.mean()), h1_ci_lo=lo, h1_ci_hi=hi, h1_p_wilcoxon=wilcoxon_p(d.values),
            h1_pos=int((d > 0).sum()), h1_neg=int((d < 0).sum()), h1_zero=int((d == 0).sum()),
            pairs=[dict(pair=f"{e}-{z}", mean_delta=float((piv[e] - piv[z]).mean()),
                        median_delta=float((piv[e] - piv[z]).median()))
                   for e, z in PAIRS],
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True)
    ap.add_argument("--samples", default=None)
    ap.add_argument("--main", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    ext_p = Path(a.ext)
    out_dir = Path(a.out_dir or ext_p.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    ext = pd.read_csv(ext_p, encoding="utf-8-sig")
    ext["model"] = ext["model"].astype(str)
    ext_h1 = h1_by_model(ext, rng)
    models = [m for m in MODELS if m in ext_h1] + sorted(set(ext_h1) - set(MODELS))

    desc = {}
    if a.samples and Path(a.samples).exists():
        s = pd.read_csv(a.samples, encoding="utf-8-sig")
        s = s[s["status"].astype(str) == "ok"]
        if len(s):
            desc = dict(
                n_cases=int(len(s)), diameter_mm_median=float(s["diameter_mm"].astype(float).median()),
                diameter_mm_iqr=[float(s["diameter_mm"].astype(float).quantile(.25)),
                                 float(s["diameter_mm"].astype(float).quantile(.75))],
                n_readers_counts={str(k): int(v) for k, v in s["n_readers"].value_counts().sort_index().items()},
                interreader_dice_mean=float(pd.to_numeric(s["interreader_dice"], errors="coerce").mean()),
            )

    main_h1 = {}
    if a.main and Path(a.main).exists():
        main_df = pd.read_csv(a.main, encoding="utf-8-sig")
        main_df["model"] = main_df["model"].astype(str)
        main_h1 = h1_by_model(main_df, rng)

    rows = []
    for m in models:
        d = ext_h1[m]
        rec = dict(model=m, **{k: v for k, v in d.items() if k != "pairs"})
        rows.append(rec)
    summary = pd.DataFrame(rows)

    pair_rows = []
    for m in models:
        for p in ext_h1[m]["pairs"]:
            pair_rows.append(dict(model=m, **p))
    pairs = pd.DataFrame(pair_rows)

    summary.to_csv(out_dir / "external_summary.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(out_dir / "external_pairs.csv", index=False, encoding="utf-8-sig")
    with open(out_dir / "external_summary.json", "w", encoding="utf-8") as f:
        json.dump(dict(cohort=desc, external=ext_h1, main=main_h1), f, ensure_ascii=False, indent=1, default=float)

    print("== 外部验证队列 ==")
    print(desc if desc else "（未提供 samples_lndb.csv）")
    pd.set_option("display.width", 240)
    print("\n== 外部验证各模型 ==")
    cols = ["model", "n_cases", "case_mean_dice", "case_mean_ci_lo", "case_mean_ci_hi",
            "detection_overall", "h1_mean", "h1_ci_lo", "h1_ci_hi", "h1_p_wilcoxon"]
    print(summary[cols].round(4).to_string(index=False) if len(summary) else "（无结果）")

    if main_h1:
        comp = []
        for m in models:
            if m not in main_h1:
                continue
            e, b = ext_h1[m], main_h1[m]
            comp.append(dict(
                model=m,
                main_case_mean_dice=round(b["case_mean_dice"], 4), ext_case_mean_dice=round(e["case_mean_dice"], 4),
                main_h1_mean=round(b["h1_mean"], 4), ext_h1_mean=round(e["h1_mean"], 4),
                ext_h1_ci=f"{e['h1_ci_lo']:.3f} to {e['h1_ci_hi']:.3f}",
                main_detection=round(b["detection_overall"], 3), ext_detection=round(e["detection_overall"], 3),
            ))
        comp_df = pd.DataFrame(comp)
        comp_df.to_csv(out_dir / "external_vs_main.csv", index=False, encoding="utf-8-sig")
        print("\n== 主队列 vs 外部验证 ==")
        print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
