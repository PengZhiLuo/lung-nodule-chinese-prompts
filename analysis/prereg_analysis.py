"""预注册主分析：基于 sam3_results/raw_results.csv + box_results.csv 复算 H1-H4。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

R = Path(__file__).parent / "sam3_results"
raw = pd.read_csv(R / "raw_results.csv")
box = pd.read_csv(R / "box_results.csv")
rng = np.random.default_rng(42)
B = 2000
MODELS = ["sam3", "medsam3", "joey_medsam3"]
PAIRS = [("E1", "C1"), ("E2", "C2"), ("E3", "C3"), ("E4", "C4"), ("E5", "C5")]
ZH_FOR_ATTR = ["C6", "C7", "C8", "C9", "C10"]


def boot_ci(x, n=B):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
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


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0, c - h)), float(min(1, c + h))


out = {"primary": {}, "h2": {}, "h3": {}, "h4": {}, "groups": {}, "detection": {}}

# ---------- group means ----------
g = raw.groupby(["model", "group"]).agg(n=("dice", "size"), dice_mean=("dice", "mean"),
                                         dice_sd=("dice", "std"),
                                         det=("detected", "mean")).reset_index()
out["groups"] = g.round(4).to_dict("records")

# ---------- H1: primary case-level paired diff (mean over 5 pairs) ----------
piv = raw.pivot_table(index=["model", "case_id"], columns="prompt_id", values="dice", aggfunc="first")
for m in MODELS:
    sub = piv.loc[m]
    d_case = pd.concat([sub[e] - sub[z] for e, z in PAIRS], axis=1).mean(axis=1)
    lo, hi = boot_ci(d_case)
    out["primary"][m] = dict(
        n=int(len(d_case)), mean=float(d_case.mean()), sd=float(d_case.std(ddof=1)),
        ci95=[lo, hi], median=float(d_case.median()),
        p_wilcoxon=wilcoxon_p(d_case),
        n_pos=int((d_case > 0).sum()), n_neg=int((d_case < 0).sum()), n_zero=int((d_case == 0).sum()),
    )
    # per-pair wilcoxon + BH
    rows = []
    for e, z in PAIRS:
        dd = (sub[e] - sub[z]).dropna()
        rows.append(dict(en=e, zh=z, mean=float(dd.mean()), sd=float(dd.std(ddof=1)),
                         p=wilcoxon_p(dd), ci95=list(boot_ci(dd))))
    pv = np.array([r["p"] for r in rows], dtype=float)
    order = np.argsort(pv)
    m5 = len(pv)
    adj = np.empty(m5); adj[order] = np.minimum.accumulate((pv[order] * m5 / np.arange(1, m5 + 1))[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    for r, q in zip(rows, adj):
        r["q_bh"] = float(q)
    out["primary"][m]["pairs"] = rows

    # detection McNemar per pair (exact)
    det = raw[(raw.model == m)].pivot_table(index="case_id", columns="prompt_id", values="detected", aggfunc="first")
    dn = []
    for e, z in PAIRS:
        b = int(((det[e] == 1) & (det[z] == 0)).sum())
        c = int(((det[e] == 0) & (det[z] == 1)).sum())
        p = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else float("nan")
        dn.append(dict(en=e, zh=z, det_en=float(det[e].mean()), det_zh=float(det[z].mean()),
                       b=b, c=c, p_exact=p))
    # overall detection: mean over 20 prompts, by group
    out["detection"][m] = dn

# ---------- H2: attribute decrement vs atomic decrement ----------
for m in MODELS:
    sub = piv.loc[m]
    attr = pd.concat([sub["E2"] - sub[z] for z in ZH_FOR_ATTR], axis=1).mean(axis=1)
    atom = pd.concat([sub[e] - sub[z] for e, z in PAIRS], axis=1).mean(axis=1)
    diff = attr - atom
    lo_a, hi_a = boot_ci(attr); lo_t, hi_t = boot_ci(atom); lo_d, hi_d = boot_ci(diff)
    out["h2"][m] = dict(attr_mean=float(attr.mean()), attr_ci=[lo_a, hi_a],
                        atom_mean=float(atom.mean()), atom_ci=[lo_t, hi_t],
                        diff_mean=float(diff.mean()), diff_ci=[lo_d, hi_d],
                        p_wilcoxon=wilcoxon_p(diff),
                        phr=float((attr > atom).mean()))

# ---------- H3: gap across models (descriptive) ----------
for m in MODELS:
    out["h3"][m] = out["primary"][m]["mean"], out["primary"][m]["ci95"]

# ---------- H4: box upper bound / rescue ----------
text_mean = raw.groupby(["model", "case_id"])["dice"].mean().reset_index()
text_det = raw.groupby(["model", "case_id"])["detected"].max().reset_index()
for m in ["sam3", "medsam3"]:
    b = box[box.model == m].set_index("case_id")
    t = text_mean[text_mean.model == m].set_index("case_id")["dice"]
    td = text_det[text_det.model == m].set_index("case_id")["detected"]
    common = b.index.intersection(t.index)
    d_box = b.loc[common, "dice_mean_slice"].astype(float)
    d_txt = t.loc[common].astype(float)
    gain = d_box - d_txt
    # rescue: cases with empty text prediction (any text prompt -> dice==0?) define at case level
    # (a) cases whose ALL 20 text prompts had dice==0
    all_empty = raw[(raw.model == m)].groupby("case_id")["dice"].max() == 0
    rescue_base = common[all_empty.loc[common].values]
    # (b) case-prompt empty predictions that become non-empty with box
    empties = raw[(raw.model == m) & (raw.dice == 0)]
    n_empty = int(len(empties))
    det_box = b.loc[common, "detected"].astype(float)
    rescue_any = int(all_empty.loc[common].sum())
    # rescue rate: among case-prompt empty records, fraction whose case box prediction is non-empty & detected
    box_hit = b.loc[empties.case_id.values, "detected"].values
    lo, hi = wilson(int(box_hit.sum()), n_empty)
    # box-only overall
    out["h4"][m] = dict(
        n=int(len(common)),
        box_dice=float(d_box.mean()), box_dice_sd=float(d_box.std(ddof=1)),
        box_detect=float(det_box.mean()),
        text_dice_mean=float(d_txt.mean()),
        text_dice_all_case_mean=float(raw[raw.model == m].groupby("case_id")["dice"].mean().mean()),
        gain_vs_alltext_meancase=float((d_box - raw[raw.model == m].groupby("case_id")["dice"].mean().loc[common]).mean()),
        n_cases_all20_text_zero=int(all_empty.sum()),
        n_cases_text_det_any=int((td.loc[common].values == 1).sum()),
        n_empty_case_prompt_records=n_empty,
        rescue_rate_empty_records=float(box_hit.mean()),
        rescue_ci=[lo, hi],
        box_ge_0_5=float((d_box >= 0.5).mean()),
        box_ge_0_8=float((d_box >= 0.8).mean()),
        text_ge_0_5=float((d_txt >= 0.5).mean()),
    )

# ---------- clinical consequences summary ----------
cl = {}
for m in MODELS:
    c = pd.read_csv(R / f"agg_{m}_clinical_consequences.csv")
    # group-level weighted by n
    s = {}
    for col in ["rel_err_median", "gt25_rate", "band_change_rate", "shift2mm_rate", "band_change_rate_solid"]:
        if col in c.columns:
            v = c[col].astype(float)
            w = c["n"].astype(float) if col != "band_change_rate_solid" else c.get("n_solid", c["n"]).astype(float)
            ok = v.notna() & (w.notna())
            s[col] = float((v[ok] * w[ok]).sum() / w[ok].sum())
    # overall at case-prompt level from raw
    out_cl = s
    cl[m] = out_cl
out["clinical"] = cl

# overall text mean dice / detection per model over all 20 prompts (case-level average)
out["overall"] = {}
for m in MODELS:
    sub = raw[raw.model == m]
    c = sub.groupby("case_id")["dice"].mean()
    lo, hi = boot_ci(c)
    out["overall"][m] = dict(mean_dice_overall=float(sub.dice.mean()),
                             case_mean_dice=float(c.mean()), case_mean_ci=[lo, hi],
                             detection_rate_overall=float(sub.detected.mean()),
                             hd95_mean_detected=float(sub[sub.detected == 1].hd95.mean()))

# detection rates by group and pair level
pg = raw.groupby(["model", "prompt_id", "prompt_text", "group"]).agg(
    dice=("dice", "mean"), det=("detected", "mean"), hd95=("hd95", "mean")).reset_index()
out["prompt_stats"] = pg.round(4).to_dict("records")

with open(Path(__file__).parent / "prereg_analysis.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, default=float)

pd.set_option("display.width", 240)
print("== PRIMARY (H1) ==")
for m in MODELS:
    d = out["primary"][m]
    print(f"{m:12s} n={d['n']} mean={d['mean']:.4f} sd={d['sd']:.4f} CI={d['ci95'][0]:.4f},{d['ci95'][1]:.4f} p={d['p_wilcoxon']:.3g} pos/neg/zero={d['n_pos']}/{d['n_neg']}/{d['n_zero']}")
    for r in d["pairs"]:
        print(f"   {r['en']}-{r['zh']}: mean={r['mean']:.4f} CI=({r['ci95'][0]:.3f},{r['ci95'][1]:.3f}) p={r['p']:.3g} q={r['q_bh']:.3g}")
print("\n== H2 ==")
for m in MODELS:
    d = out["h2"][m]; print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
print("\n== H4 ==")
for m in ["sam3", "medsam3"]:
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["h4"][m].items()})
print("\n== OVERALL ==")
for m in MODELS:
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["overall"][m].items()})
print("\n== DETECTION McNemar ==")
for m in MODELS:
    for r in out["detection"][m]:
        print(m, r)
print("\n== CLINICAL ==")
for m in MODELS:
    print(m, {k: round(v, 4) for k, v in out["clinical"][m].items()})
print("\n== GROUP MEANS ==")
print(g.round(3).to_string())
