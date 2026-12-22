"""Build Clinical Imaging submission assets: 3 figures (300 dpi PNG) + 3 markdown tables.
Reads workspace/sam3_results (raw_results.csv, agg_*.csv, prereg_analysis.json).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

WS = Path(r"C:\Users\LPZ\WorkBuddy\2026-12-20-14-26-46")
R = WS / "sam3_results"
PKG = Path(r"C:\Users\LPZ\Desktop\肺结节中文提示词评测_研究包\92_ClinicalImaging投稿")
FIG = PKG / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---------- fonts ----------
for f in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8.5
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["savefig.bbox"] = "tight"

MODELS = [("sam3", "SAM 3", "#1b9e77"), ("joey_medsam3", "MedSAM3-v1", "#d95f02"), ("medsam3", "Medical SAM3", "#7570b3")]
raw = pd.read_csv(R / "raw_results.csv")
pre = json.load(open(WS / "prereg_analysis.json", encoding="utf-8"))

# ================= Figure 1: prompt-level Dice by model =================
t1 = {}
for m, _, _ in MODELS:
    d = pd.read_csv(R / f"agg_{m}_table1_main.csv")
    t1[m] = d.set_index("prompt_id")[["group", "prompt_text", "dice_mean", "detection_rate"]]
order = t1["joey_medsam3"].sort_values("dice_mean", ascending=False).index.tolist()
group_tag = {"A_en_atomic": "E", "B_zh_atomic": "C", "C_zh_attribute": "C", "D_mixed": "M"}
x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(7.4, 3.5))
offs = {"sam3": -0.22, "joey_medsam3": 0.0, "medsam3": 0.22}
for m, lab, col in MODELS:
    vals = t1[m].loc[order, "dice_mean"].values
    ax.plot(x + offs[m], vals, "o", ms=4.6, color=col, label=lab, alpha=0.9, mec="white", mew=0.5)
ax.set_xticks(x)
labels = [f"{r.prompt_text}" for _, r in t1["joey_medsam3"].loc[order].iterrows()]
ax.set_xticklabels(labels, rotation=48, ha="right", fontsize=7.6)
ax.set_ylabel("Mean Dice (n = 300 per prompt)")
ax.set_ylim(-0.02, 0.78)
ax.grid(axis="y", ls=":", lw=0.5, color="#bbbbbb")
ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=8, handletextpad=0.3, columnspacing=1.0)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.savefig(FIG / "Figure1_prompt_dice.png", dpi=300)
plt.close(fig)

# ================= Figure 2: paired differences forest (3 panels) =================
PAIR_EN = {"E1": "nodule", "E2": "lung nodule", "E3": "pulmonary nodule", "E4": "lesion", "E5": "tumor"}
PAIR_ZH = {"C1": "结节", "C2": "肺结节", "C3": "肺部结节", "C4": "病灶", "C5": "肿瘤"}
fig, axes = plt.subplots(1, 3, sharey=True, figsize=(7.4, 2.9))
yp = np.arange(5)[::-1]
for ax, (m, lab, col) in zip(axes, MODELS):
    pairs = pre["primary"][m]["pairs"]
    means = [p["mean"] for p in pairs]
    lo = [p["ci95"][0] for p in pairs]
    hi = [p["ci95"][1] for p in pairs]
    q = [p["q_bh"] for p in pairs]
    ax.axvline(0, color="#555555", lw=0.8, ls="--")
    for y, mu, l, h, qq in zip(yp, means, lo, hi, q):
        ax.errorbar(mu, y, xerr=[[mu - l], [h - mu]], fmt="o", ms=4.5, color=col,
                    ecolor=col, elinewidth=1.1, capsize=2, mec="white", mew=0.5)
        star = "*" if qq < 0.05 else "ns"
        ax.annotate(star, (max(h, mu) + 0.03, y), xytext=(-1, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=7, color="#333333")
    ax.set_title(lab, fontsize=9, pad=4)
    ax.set_xlim(-0.32, 0.78)
    ax.set_ylim(-0.6, 4.7)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", ls=":", lw=0.5, color="#cccccc")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Paired $\\Delta$ Dice (EN $-$ ZH)", fontsize=8)
axes[0].set_yticks(yp)
axes[0].set_yticklabels([f"{PAIR_EN[e]} vs {PAIR_ZH[c]}" for e, c in
                         [("E1", "C1"), ("E2", "C2"), ("E3", "C3"), ("E4", "C4"), ("E5", "C5")]], fontsize=8)
fig.text(0.5, -0.04, "* q < 0.05 (Benjamini$-$Hochberg within the five-pair family); ns = not significant. "
         "Bars: 95% bootstrap CI (2,000 case-level resamples).", ha="center", fontsize=7.2, color="#333333")
fig.tight_layout()
fig.savefig(FIG / "Figure2_paired_difference.png", dpi=300)
plt.close(fig)

# ================= Figure 3: text vs oracle box ceiling =================
ns = {"sam3": "SAM 3", "joey_medsam3": "MedSAM3-v1", "medsam3": "Medical SAM3"}
models = ["sam3", "joey_medsam3", "medsam3"]
all_text = [pre["overall"][m]["mean_dice_overall"] for m in models]
best_text = [t1[m]["dice_mean"].max() for m in models]
box_val = {"sam3": pre["h4"]["sam3"]["box_dice"], "medsam3": pre["h4"]["medsam3"]["box_dice"]}
x = np.arange(len(models))
w = 0.25
fig, ax = plt.subplots(figsize=(6.0, 3.1))
b1 = ax.bar(x - w, all_text, w, color="#bdbdbd", edgecolor="#555555", lw=0.5, label="All 20 text prompts (mean)")
b2 = ax.bar(x, best_text, w, color="#8da0cb", edgecolor="#555555", lw=0.5, label="Best text prompt")
vals3 = [box_val.get(m, np.nan) for m in models]
b3 = ax.bar(x + w, [v if not np.isnan(v) else 0 for v in vals3], w,
            color="#4daf4a", edgecolor="#555555", lw=0.5, label="Oracle bounding box")
for bars in (b1, b2, b3):
    for r in bars:
        h = r.get_height()
        if h > 0:
            ax.annotate(f"{h:.3f}", (r.get_x() + r.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.4)
ax.annotate("not available", (x[1] + w, 0.03), ha="center", va="bottom", fontsize=7.2, color="#666666")
ax.set_xticks(x)
ax.set_xticklabels([ns[m] for m in models])
ax.set_ylabel("Mean Dice")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", ls=":", lw=0.5, color="#cccccc")
ax.legend(frameon=False, loc="upper left", fontsize=7.6)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.savefig(FIG / "Figure3_text_vs_box.png", dpi=300)
plt.close(fig)

# ================= Tables =================
GRP = {"A_en_atomic": "A English atomic", "B_zh_atomic": "B Chinese atomic",
       "C_zh_attribute": "C Chinese attribute-rich", "D_mixed": "D Mixed/clinical"}

# Table 1: prompt-level across three models, ordered by MedSAM3-v1 Dice
lines = ["| Prompt | Group | SAM 3 Dice | MedSAM3-v1 Dice | Medical SAM3 Dice | SAM 3 detection | MedSAM3-v1 detection | Medical SAM3 detection |",
         "|---|---|---|---|---|---|---|---|"]
for pid in order:
    rt = t1["joey_medsam3"].loc[pid]
    txt = str(rt.prompt_text)
    row = [f"`{txt}`", GRP[rt.group]]
    row += [f"{t1[m].loc[pid, 'dice_mean']:.3f}" for m in ["sam3", "joey_medsam3", "medsam3"]]
    row += [f"{t1[m].loc[pid, 'detection_rate']*100:.1f}%" for m in ["sam3", "joey_medsam3", "medsam3"]]
    lines.append("| " + " | ".join(row) + " |")
table1 = "\n".join(lines)

# Table 2: paired comparisons (order: model, then pair E1..E5)
lines = ["| Model | English | Chinese | Dice EN | Dice ZH | Δ (EN − ZH) [95% CI] | Detection EN | Detection ZH | q (BH) |",
         "|---|---|---|---|---|---|---|---|---|"]
name_map = {"sam3": "SAM 3", "medsam3": "Medical SAM3", "joey_medsam3": "MedSAM3-v1"}
for m in ["sam3", "joey_medsam3", "medsam3"]:
    t2 = pd.read_csv(R / f"agg_{m}_table2_pairs.csv").set_index("en_id")
    for p in pre["primary"][m]["pairs"]:
        e, z = p["en"], p["zh"]
        r = t2.loc[e]
        ci = p["ci95"]
        qv = p["q_bh"]
        qs = "&lt;0.001" if qv < 0.001 else f"{qv:.3f}"
        row = [name_map[m], f"`{r.en_text}`", f"`{r.zh_text}`", f"{r.dice_en_mean:.3f}", f"{r.dice_zh_mean:.3f}",
               f"{p['mean']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]",
               f"{r.det_en*100:.1f}%", f"{r.det_zh*100:.1f}%", qs]
        lines.append("| " + " | ".join(row) + " |")
table2 = "\n".join(lines)

# Table 3: clinical-consequence endpoints by prompt for MedSAM3-v1
c = pd.read_csv(R / "agg_joey_medsam3_clinical_consequences.csv").sort_values("dice_mean", ascending=False) if "dice_mean" in pd.read_csv(R / "agg_joey_medsam3_clinical_consequences.csv").columns else None
c = pd.read_csv(R / "agg_joey_medsam3_clinical_consequences.csv")
c["dice_sort"] = c["prompt_id"].map(t1["joey_medsam3"]["dice_mean"])
c = c.sort_values("dice_sort", ascending=False)
lines = ["| Prompt | Group | Median relative diameter error | >25% error | Lung-RADS v2026 band change (solid nodules, n = 234) | ≥2 mm difference |",
         "|---|---|---|---|---|---|"]
for _, r in c.iterrows():
    rel = r.rel_err_median * 100
    rels = f"{rel:.1f}%"
    lines.append("| " + " | ".join([f"`{r.prompt_text}`", GRP[r.group], rels,
                f"{r.gt25_rate*100:.1f}%", f"{r.band_change_rate_solid*100:.1f}%", f"{r.shift2mm_rate*100:.1f}%"]) + " |")
table3 = "\n".join(lines)

(WS / "ci_tables.json").write_text(json.dumps({"table1": table1, "table2": table2, "table3": table3}, ensure_ascii=False, indent=1), encoding="utf-8")
print("figures ->", FIG)
print("tables written; rows:", table1.count("\n")-1, table2.count("\n")-1, table3.count("\n")-1)
print(table2)
