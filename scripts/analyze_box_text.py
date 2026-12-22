"""Summarise the exploratory text-plus-box condition against the oracle box-only
ceiling, using the shared results/box_results.csv produced by run_box_prompt.py.

Usage:
    python analyze_box_text.py --csv results/box_results.csv [--out box_text_summary.csv]

Paired unit: case (one row per model x condition x case_id in box_results.csv).
Delta = Dice(box+text) - Dice(box_only); positive means adding text improved on the
box-only ceiling, negative means the text prompt degraded it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q[order] = np.clip(ranked, 0, 1)
    return q


def boot_ci(x, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def main(csv_path, out_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    need = {"model", "condition", "case_id", "dice_mean_slice", "detected", "status"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"missing columns in {csv_path}: {sorted(missing)}")

    text_cond = df[df.condition.str.startswith("box+text:")]
    if text_cond.empty:
        raise SystemExit(
            "No box+text rows found. Run run_box_prompt.py --with-text '<prompt>' first.\n"
            f"Conditions present: {sorted(df.condition.unique())}"
        )

    rows = []
    for model, g in text_cond.groupby("model"):
        base = df[(df.model == model) & (df.condition == "box_only")].set_index("case_id")
        if base.empty:
            print(f"[warn] no box_only rows for {model}; comparison skipped")
            continue
        prompts = sorted(g.condition.unique())
        model_rows = []
        for cond in prompts:
            cur = g[g.condition == cond].set_index("case_id")
            common = base.index.intersection(cur.index)
            b = base.loc[common]
            t = cur.loc[common]
            delta = (t.dice_mean_slice - b.dice_mean_slice).to_numpy(dtype=float)
            try:
                p = float(wilcoxon(delta, alternative="two-sided").pvalue)
            except ValueError:  # all differences zero
                p = float("nan")
            lo, hi = boot_ci(delta)
            model_rows.append(dict(
                model=model,
                prompt=cond.split("box+text:", 1)[1],
                n_paired=len(common),
                dice_box_only=float(b.dice_mean_slice.mean()),
                dice_text_box=float(t.dice_mean_slice.mean()),
                delta_mean=float(np.mean(delta)) if len(delta) else np.nan,
                delta_ci_lo=lo,
                delta_ci_hi=hi,
                delta_median=float(np.median(delta)) if len(delta) else np.nan,
                pct_drop_gt_0_05=float(np.mean(delta < -0.05) * 100),
                pct_gain_gt_0_05=float(np.mean(delta > 0.05) * 100),
                detect_box_only=float(b.detected.mean() * 100),
                detect_text_box=float(t.detected.mean() * 100),
                n_ok_text_box=int((t.status == "ok").sum()),
                n_empty_text_box=int((t.status == "empty").sum()),
                n_error_text_box=int(t.status.astype(str).str.startswith("error:").sum()),
                wilcoxon_p=p,
            ))
        if model_rows:
            q = bh_fdr([r["wilcoxon_p"] if np.isfinite(r["wilcoxon_p"]) else 0.0 for r in model_rows])
            for r, qq in zip(model_rows, q):
                r["bh_q_within_model"] = float(qq)
            rows.extend(model_rows)

    if not rows:
        raise SystemExit("nothing to summarise")
    out = pd.DataFrame(rows)
    out_path = Path(out_path) if out_path else Path(csv_path).parent / "box_text_summary.csv"
    out.to_csv(out_path, index=False, encoding="utf-8")
    cols = ["model", "prompt", "n_paired", "dice_box_only", "dice_text_box", "delta_mean",
            "delta_ci_lo", "delta_ci_hi", "pct_drop_gt_0_05", "detect_box_only",
            "detect_text_box", "wilcoxon_p", "bh_q_within_model"]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(out[cols].round(3).to_string(index=False))
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/box_results.csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.csv, a.out)
