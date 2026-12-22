"""
结果汇总：从 raw_results.csv 生成 table1 / table2 / table3。

用法：
    python aggregate.py                # 汇总 config.MODEL 的结果
    python aggregate.py --model sam3   # 指定模型
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config as C


def _bh_fdr(pvals):
    """Benjamini-Hochberg 校正。"""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    adj = np.minimum.accumulate((p[order] * m / (np.arange(m) + 1))[::-1])[::-1]
    out[order] = np.clip(adj, 0, 1)
    return out


def _lung_rads_v2026_band(d_mm):
    """Lung-RADS v2026 实性结节基线尺寸带：0=<6 mm, 1=6–<8, 2=8–<15, 3=≥15。
    空预测/未检出（d<=0）记为 -1：任何 band 都算「类别改变」，避免把空预测当成 <6 mm。"""
    try:
        v = float(d_mm)
    except (TypeError, ValueError):
        return -1
    if not np.isfinite(v) or v <= 0:
        return -1
    if v < 6:
        return 0
    if v < 8:
        return 1
    if v < 15:
        return 2
    return 3


def clinical_consequences(df):
    """临床后果次级终点（按 model × prompt 汇总）-> results/clinical_consequences.csv。

    依赖 raw_results.csv 里的 d_pred_mm / d_ref_mm（新版 run_inference.py 写入）。
      1) rel_err > 25%：相对直径误差超 25% 的病例比例（空预测 d_pred=0 → 计为超限）
      2) 尺寸带改变：d_pred 与 d_ref 落入不同 Lung-RADS v2026 实性结节尺寸带的比例
      3) |d_pred − d_ref| ≥ 2 mm：相当于 v2026「12 个月内平均径增长 ≥2 mm」的增长阈值
    实性结节子集（texture_mode==5，来自 results/lidc_gt_manifest.csv）单独给一列。
    """
    if "d_pred_mm" not in df.columns or "d_ref_mm" not in df.columns:
        print("[warn] raw_results.csv 缺 d_pred_mm/d_ref_mm（旧版结果）；跳过临床后果汇总，重跑推理即可补齐")
        return None
    d = df.copy()
    d["d_ref_mm"] = pd.to_numeric(d["d_ref_mm"], errors="coerce")
    d["d_pred_mm"] = pd.to_numeric(d["d_pred_mm"], errors="coerce")
    d = d[d["d_ref_mm"] > 0].copy()
    if d.empty:
        print("[warn] 没有有效的 d_ref_mm，跳过临床后果汇总")
        return None
    d["rel_err"] = (d["d_pred_mm"] - d["d_ref_mm"]).abs() / d["d_ref_mm"]
    d["gt25"] = (d["rel_err"] > 0.25).astype(float)
    d["band_ref"] = d["d_ref_mm"].map(_lung_rads_v2026_band)
    d["band_pred"] = d["d_pred_mm"].map(_lung_rads_v2026_band)
    d["band_change"] = (d["band_ref"] != d["band_pred"]).astype(float)
    d["shift_ge2mm"] = ((d["d_pred_mm"] - d["d_ref_mm"]).abs() >= 2.0).astype(float)

    man_p = C.RESULTS_DIR / "lidc_gt_manifest.csv"
    if man_p.exists():
        try:
            man = pd.read_csv(man_p, encoding="utf-8-sig")
            if {"case_id", "texture_mode"} <= set(man.columns):
                tm = man[["case_id", "texture_mode"]].copy()
                tm["case_id"] = tm["case_id"].astype(str)
                d["case_id"] = d["case_id"].astype(str)
                d = d.merge(tm, on="case_id", how="left")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 读 lidc_gt_manifest.csv 失败（实性分层留空）：{e}")

    g = d.groupby(["group", "lang", "prompt_id", "prompt_text"], as_index=False).agg(
        n=("rel_err", "size"),
        rel_err_median=("rel_err", "median"),
        gt25_rate=("gt25", "mean"),
        band_change_rate=("band_change", "mean"),
        shift2mm_rate=("shift_ge2mm", "mean"),
    )
    if "texture_mode" in d.columns:
        solid = d[d["texture_mode"] == 5]
        if not solid.empty:
            gs = solid.groupby("prompt_id", as_index=False).agg(
                n_solid=("band_change", "size"),
                band_change_rate_solid=("band_change", "mean"),
            )
            g = g.merge(gs, on="prompt_id", how="left")
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    g.to_csv(C.RESULTS_DIR / "clinical_consequences.csv", index=False, encoding="utf-8-sig")
    print(f"[done] 临床后果: {len(g)} 行 -> clinical_consequences.csv")
    return g


def aggregate(model_name=None):
    name = model_name or C.MODEL
    path = C.RESULTS_DIR / "raw_results.csv"
    if not path.exists():
        raise FileNotFoundError("先运行 run_inference.py 生成 raw_results.csv")
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[df.model == name].copy()
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Table 1: 20 个提示词性能总表（复用 Xu 等 Table 6 格式）────
    t1 = df.groupby(["group", "lang", "prompt_id", "prompt_text"], as_index=False).agg(
        n=("dice", "size"),
        dice_mean=("dice", "mean"), dice_std=("dice", "std"),
        dice_best_slice=("dice_best_slice", "mean"),
        hd95_mean=("hd95", "mean"), hd95_std=("hd95", "std"),
        detection_rate=("detected", "mean"),
        n_error=("status", lambda s: int(s.astype(str).str.startswith("error:").sum())),
    ).sort_values(["group", "dice_mean"], ascending=[True, False])
    t1.to_csv(C.RESULTS_DIR / "table1_main.csv", index=False, encoding="utf-8-sig")
    print(f"[done] table1: {len(t1)} 行 -> table1_main.csv")

    # ── Table 2: 中英配对（配对 Wilcoxon + FDR）─────────────────
    prompt_map = {p["id"]: p for p in C.PROMPTS}
    summary = []
    for p in C.PROMPTS:
        if p["lang"] != "en" or not p["pair"]:
            continue
        zh_id = p["pair"]
        en_g = df[df.prompt_id == p["id"]][["case_id", "dice", "detected"]]
        zh_g = df[df.prompt_id == zh_id][["case_id", "dice", "detected"]]
        m = en_g.merge(zh_g, on="case_id", suffixes=("_en", "_zh"))
        if m.empty:
            continue
        d = (m.dice_en - m.dice_zh).dropna()
        pval = float("nan")
        if len(d) >= 5 and (d != 0).any():
            try:
                pval = float(wilcoxon(d).pvalue)
            except Exception:
                pass
        summary.append(dict(
            en_id=p["id"], en_text=p["text"], zh_id=zh_id,
            zh_text=prompt_map[zh_id]["text"], n=len(m),
            dice_en_mean=m.dice_en.mean(), dice_zh_mean=m.dice_zh.mean(),
            delta_mean=d.mean(), delta_std=d.std(),
            det_en=m.detected_en.mean(), det_zh=m.detected_zh.mean(),
            p_value=pval,
        ))
    t2 = pd.DataFrame(summary)
    if not t2.empty:
        t2["q_value_bh"] = _bh_fdr(t2.p_value.values)
        t2 = t2.sort_values("delta_mean", ascending=False)
        t2.to_csv(C.RESULTS_DIR / "table2_pairs.csv", index=False, encoding="utf-8-sig")
        print(f"[done] table2: {len(t2)} 组 -> table2_pairs.csv")
    else:
        print("[warn] table2 无配对数据（是否跑了英文 A 组和中文 B 组？）")

    # ── Table 3: 按结节直径分层 ────────────────────────────────
    bins = [0, 6, 12, np.inf]
    labels = ["<6mm", "6-12mm", ">=12mm"]
    df["size_bin"] = pd.cut(df.diameter_mm, bins=bins, labels=labels)
    t3 = df.groupby(["size_bin", "prompt_id", "prompt_text"], observed=True, as_index=False).agg(
        n=("dice", "size"), dice_mean=("dice", "mean"),
        detection_rate=("detected", "mean"),
    )
    t3.to_csv(C.RESULTS_DIR / "table3_stratified.csv", index=False, encoding="utf-8-sig")
    print(f"[done] table3: {len(t3)} 行 -> table3_stratified.csv")

    # ── Table 4: 临床后果端点（25% 阈值 / Lung-RADS v2026 尺寸带 / 2 mm 增长阈值）
    clinical_consequences(df)
    return t1, t2, t3


def write_template():
    """写一个空的结果 CSV 模板，方便你人工检查列结构。"""
    cols = ["key", "case_id", "seriesuid", "diameter_mm", "d_ref_mm", "d_pred_mm",
            "prompt_id", "prompt_text",
            "group", "lang", "pair", "model", "dice", "hd95", "dice_best_slice",
            "detected", "n_slices", "n_candidates", "status"]
    path = C.RESULTS_DIR / "raw_results_TEMPLATE.csv"
    pd.DataFrame(columns=cols).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[done] 空模板 -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--template", action="store_true", help="生成空的结果 CSV 模板")
    args = ap.parse_args()
    if args.template:
        write_template()
    else:
        aggregate(args.model)
