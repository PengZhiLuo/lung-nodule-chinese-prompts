"""
汇总 union/intersection 参考标准敏感性结果（对应 run_inference_sens.py 的输出）。

用法：
    python analyze_sensitivity.py --sens results/raw_results_sens.csv \
        --orig results/raw_results.csv --out-dir results

输出：
    results/sensitivity_summary.csv   每个模型×参考标准一行（H1 主分析 + 总体）
    results/sensitivity_pairs.csv     每个模型×参考标准×中英配对一行
    results/sensitivity_summary.json  含与原 consensus 结果的逐行一致性核对
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

MODELS = ["sam3", "medsam3", "joey_medsam3"]
PAIRS = [("E1", "C1"), ("E2", "C2"), ("E3", "C3"), ("E4", "C4"), ("E5", "C5")]
REFS = [("consensus", ""), ("union", "_union"), ("inter", "_inter")]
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


def summarize(raw, orig=None):
    rng = np.random.default_rng(42)
    summary, pairs = [], []
    models = [m for m in MODELS if m in set(raw["model"].astype(str))]
    models += sorted(set(raw["model"].astype(str)) - set(models))
    for m in models:
        sub_m = raw[raw["model"] == m]
        if sub_m.empty:
            continue
        for ref, suf in REFS:
            col = f"dice{suf}"
            det_col = f"detected{suf}"
            if col not in sub_m.columns:
                continue
            sub = sub_m[["case_id", "prompt_id", "group", col] + ([det_col] if det_col in sub_m.columns else [])].copy()
            sub = sub.rename(columns={col: "dice", det_col: "detected"})
            piv = sub.pivot_table(index="case_id", columns="prompt_id", values="dice", aggfunc="first")
            if not all(e in piv.columns and z in piv.columns for e, z in PAIRS):
                continue
            d_case = pd.concat([piv[e] - piv[z] for e, z in PAIRS], axis=1).mean(axis=1).dropna()
            lo, hi = boot_ci(d_case.values, rng)
            case_mean = sub.groupby("case_id")["dice"].mean()
            lo_c, hi_c = boot_ci(case_mean.values, rng)
            summary.append(dict(
                model=m, ref=ref, n_cases=int(sub["case_id"].nunique()),
                case_mean_dice=float(case_mean.mean()), case_mean_ci_lo=lo_c, case_mean_ci_hi=hi_c,
                h1_mean=float(d_case.mean()), h1_ci_lo=lo, h1_ci_hi=hi,
                h1_p_wilcoxon=wilcoxon_p(d_case.values),
                h1_pos=int((d_case > 0).sum()), h1_neg=int((d_case < 0).sum()), h1_zero=int((d_case == 0).sum()),
                detection_overall=(float(sub["detected"].mean()) if "detected" in sub.columns else float("nan")),
            ))
            for e, z in PAIRS:
                dd = (piv[e] - piv[z]).dropna()
                pairs.append(dict(model=m, ref=ref, pair=f"{e}-{z}",
                                  mean_delta=float(dd.mean()), median_delta=float(dd.median()),
                                  p_wilcoxon=wilcoxon_p(dd.values)))

    ver = None
    if orig is not None and len(orig):
        merged = raw.merge(orig, on=["model", "key"], suffixes=("_sens", "_orig"))
        if len(merged):
            det = {}
            for col in ["dice", "hd95", "dice_best_slice", "detected"]:
                a, b = merged.get(f"{col}_sens"), merged.get(f"{col}_orig")
                if a is None or b is None:
                    continue
                a = pd.to_numeric(a, errors="coerce")
                b = pd.to_numeric(b, errors="coerce")
                both = a.notna() & b.notna()
                diff = (a[both] - b[both]).abs()
                det[col] = dict(n_compared=int(both.sum()),
                                max_abs_diff=float(diff.max()) if len(diff) else float("nan"),
                                n_diff_gt_1e_6=int((diff > 1e-6).sum()))
            ver = dict(n_rows_merged=int(len(merged)), fields=det)
    return pd.DataFrame(summary), pd.DataFrame(pairs), ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sens", required=True)
    ap.add_argument("--orig", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    sens_p = Path(a.sens)
    out_dir = Path(a.out_dir or sens_p.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(sens_p, encoding="utf-8-sig")
    orig = None
    if a.orig and Path(a.orig).exists():
        orig = pd.read_csv(a.orig, encoding="utf-8-sig")
    summary, pairs, ver = summarize(raw, orig)
    summary.to_csv(out_dir / "sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(out_dir / "sensitivity_pairs.csv", index=False, encoding="utf-8-sig")
    with open(out_dir / "sensitivity_summary.json", "w", encoding="utf-8") as f:
        json.dump(dict(summary=summary.to_dict("records"), pairs=pairs.to_dict("records"),
                       verification=ver), f, ensure_ascii=False, indent=1, default=float)

    pd.set_option("display.width", 220)
    print("== 参考标准敏感性：各模型 × 参考标准 ==")
    cols = ["model", "ref", "n_cases", "case_mean_dice", "h1_mean", "h1_ci_lo", "h1_ci_hi",
            "h1_p_wilcoxon", "detection_overall"]
    print(summary[cols].round(4).to_string(index=False) if len(summary) else "（无结果）")
    if ver:
        print("\n== 与原 consensus 结果逐行核对 ==")
        for k, v in ver["fields"].items():
            print(f"  {k}: n={v['n_compared']} max|diff|={v['max_abs_diff']:.3g} >1e-6={v['n_diff_gt_1e_6']}")
    else:
        print("\n[warn] 未提供 --orig raw_results.csv，跳过重跑一致性核对")


if __name__ == "__main__":
    main()
