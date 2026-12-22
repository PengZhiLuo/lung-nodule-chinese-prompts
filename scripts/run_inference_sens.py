"""
参考标准敏感性分析（预注册 11.7-1）：同一次推理同时算 consensus / union / inter 三套 GT 的指标。

为什么必须重跑：原 run_inference.py 只在内存里算指标，没有保存预测 mask，
所以 union/intersection 敏感性不能靠已有 CSV 反推，必须重新前向一遍。
好在 GT 缓存（lidc_gt.py 产出）里已经存了 masks / masks_union / masks_inter，
因此只需一次推理、三列输出，不用跑三遍。

用法（在 AutoDL 代码目录，和 run_inference.py 同一位置）：
    python run_inference_sens.py --model sam3 --limit 2          # 先试 2 例
    python run_inference_sens.py --model sam3                    # 全量 300 例
    python run_inference_sens.py --model medsam3
    python run_inference_sens.py --model joey_medsam3
    python run_inference_sens.py --model mock --limit 2          # 自检（不占 GPU）

输出：
    results/raw_results_sens.csv
      每行 = (病例, 提示词)，主列（dice/hd95/dice_best_slice/detected/d_ref_mm）
      对应 consensus；union 后缀 _union；inter 后缀 _inter。
      另把 consensus 列与原 raw_results.csv 逐行核对，确认重跑没有漂移。
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import metrics as M
from adapters import build_adapter

REFS = ("consensus", "union", "inter")
SUFFIX = {"consensus": "", "union": "_union", "inter": "_inter"}


def load_ref_cache(case_id, cache_dir):
    """读 GT 缓存：要求含 masks（consensus），masks_union / masks_inter 缺失时记 None。"""
    p = Path(cache_dir) / f"{case_id}.npz"
    with np.load(p) as d:
        out = dict(
            images=d["images"],
            spacing=tuple(float(x) for x in d["spacing"]),
            diameter_mm=float(d["diameter_mm"]),
        )
        out["masks"] = {"consensus": d["masks"].astype(bool)}
        for name in ("union", "inter"):
            key = f"masks_{name}"
            out["masks"][name] = d[key].astype(bool) if key in d.files else None
    return out


PRIMARY_IDS = {"E1", "E2", "E3", "E4", "E5", "C1", "C2", "C3", "C4", "C5"}


def run(model_name=None, limit=None, samples_path=None, cache_dir=None, out_path=None,
        resume=True, compute_hd95=True, flush_every=100, prompts="all"):
    name = model_name or C.MODEL
    adapter = build_adapter(name)
    prompt_list = C.PROMPTS if prompts == "all" else [p for p in C.PROMPTS if p["id"] in PRIMARY_IDS]
    samples_path = Path(samples_path or (C.RESULTS_DIR / "samples_100.csv"))
    cache_dir = Path(cache_dir or C.GT_CACHE_DIR)
    out_path = Path(out_path or (C.RESULTS_DIR / "raw_results_sens.csv"))
    if not samples_path.exists():
        raise FileNotFoundError(f"找不到样本表 {samples_path}")

    samples = pd.read_csv(samples_path, encoding="utf-8-sig")
    if limit:
        samples = samples.head(limit)

    done = set()
    if resume and out_path.exists():
        old = pd.read_csv(out_path, encoding="utf-8-sig")
        if "key" in old.columns and "model" in old.columns:
            done = set(old.loc[old.model == name, "key"].astype(str))

    case_rows, slice_rows = [], []
    t0 = time.time()
    missing_union = missing_inter = False
    total = len(samples) * len(prompt_list)
    cnt = 0
    n_flushed = 0

    def flush_progress():
        nonlocal n_flushed
        if not case_rows:
            return
        new_case = pd.DataFrame(case_rows)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and resume:
            old = pd.read_csv(out_path, encoding="utf-8-sig")
            if "model" in old.columns and "key" in old.columns:
                is_other = old["model"].astype(str) != str(name)
                new_keys = set(new_case["key"].astype(str))
                keep_old = old[is_other | ~old["key"].astype(str).isin(new_keys)]
            else:
                keep_old = old
            merged = pd.concat([keep_old, new_case], ignore_index=True)
        else:
            merged = new_case
        tmp = out_path.with_name(out_path.name + ".tmp")
        merged.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, out_path)
        if slice_rows:
            new_s = pd.DataFrame(slice_rows)
            sp = out_path.with_name(out_path.stem + "_slices.csv")
            if sp.exists() and resume:
                old_s = pd.read_csv(sp, encoding="utf-8-sig")
                if "model" in old_s.columns:
                    keep_s = old_s[(old_s.model.astype(str) != str(name))
                                   | (~old_s["case_id"].astype(str).isin(set(new_s["case_id"].astype(str))))]
                else:
                    keep_s = old_s
                merged_s = pd.concat([keep_s, new_s], ignore_index=True)
            else:
                merged_s = new_s
            tmp_s = sp.with_name(sp.name + ".tmp")
            merged_s.to_csv(tmp_s, index=False, encoding="utf-8-sig")
            os.replace(tmp_s, sp)
        n_flushed = len(case_rows)

    for _, row in samples.iterrows():
        cache = load_ref_cache(str(row.case_id), cache_dir)
        imgs = cache["images"]
        gts = cache["masks"]
        spacing = cache["spacing"]                     # (sz, sy, sx)
        spacing_xy = (float(spacing[2]), float(spacing[1]))
        if gts["union"] is None:
            missing_union = True
        if gts["inter"] is None:
            missing_inter = True
        d_ref = {}
        for r in REFS:
            g = gts[r]
            d_ref[r] = float(M.max_caliper_diameter(g, spacing_xy)) if g is not None else float("nan")

        for pr in prompt_list:
            key = f"{row['case_id']}||{pr['id']}"
            cnt += 1
            if key in done:
                continue

            preds, statuses, n_cand = [], [], 0
            per_slice = {r: {"dice": [], "det": []} for r in REFS}
            for si in range(imgs.shape[0]):
                pred, status, nc = adapter.predict(imgs[si], pr["text"])
                preds.append(pred)
                statuses.append(status)
                n_cand = max(n_cand, nc)
                for r in REFS:
                    g = gts[r]
                    if g is None:
                        continue
                    det_s, _ = M.detected(pred, g[si], C.DETECTION_IOU_THRESHOLD)
                    per_slice[r]["dice"].append(M.dice(pred, g[si]))
                    per_slice[r]["det"].append(det_s)
                    slice_rows.append(dict(
                        case_id=row.case_id, slice_idx=si, prompt_id=pr["id"],
                        prompt_text=pr["text"], group=pr["group"], lang=pr["lang"],
                        model=name, ref=r, dice=M.dice(pred, g[si]), detected=det_s,
                        status=status,
                    ))

            preds = np.stack(preds)   # (n,H,W) bool
            d_pred_mm = M.max_caliper_diameter(preds, spacing_xy)
            errs = [s for s in statuses if str(s).startswith("error:")]
            status_case = errs[0] if errs else ("empty" if not preds.any() else "ok")

            rec = dict(
                key=key, case_id=row.case_id,
                seriesuid=row.get("seriesuid", row.case_id),
                diameter_mm=cache["diameter_mm"],
                d_pred_mm=d_pred_mm,
                prompt_id=pr["id"], prompt_text=pr["text"],
                group=pr["group"], lang=pr["lang"], pair=pr["pair"],
                model=name, n_slices=len(preds),
                n_candidates=n_cand, status=status_case,
            )
            for r in REFS:
                suf = SUFFIX[r]
                g = gts[r]
                if g is None:
                    for k in ("dice", "hd95", "dice_best_slice", "detected", "d_ref_mm"):
                        rec[f"{k}{suf}"] = float("nan")
                    continue
                rec[f"dice{suf}"] = M.dice(preds, g)
                rec[f"hd95{suf}"] = (M.hd95(preds, g, spacing=spacing) if compute_hd95 else float("nan"))
                rec[f"dice_best_slice{suf}"] = max(per_slice[r]["dice"]) if per_slice[r]["dice"] else float("nan")
                rec[f"detected{suf}"] = int(any(per_slice[r]["det"]))
                rec[f"d_ref_mm{suf}"] = d_ref[r]
            case_rows.append(rec)

        if len(case_rows) - n_flushed >= flush_every:
            flush_progress()
            print(f"[info] {cnt}/{total} 例×提示词，已写入 {len(case_rows)} 条", flush=True)

    flush_progress()
    print(f"[done] {name}: {len(case_rows)} 条 -> {out_path}（用时 {time.time()-t0:.0f}s）")
    if missing_union:
        print("[warn] 有病例的 GT 缓存缺 masks_union；请确认使用 lidc_gt.py 生成的 cache/slices_gt")
    if missing_inter:
        print("[warn] 有病例的 GT 缓存缺 masks_inter；请确认使用 lidc_gt.py 生成的 cache/slices_gt")
    return pd.DataFrame(case_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="mock / sam3 / medsam3 / joey_medsam3")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--samples", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-hd95", action="store_true", help="跳过 HD95（省 CPU；Dice 不受影响）")
    ap.add_argument("--flush-every", type=int, default=100)
    ap.add_argument("--prompts", choices=["all", "primary"], default="all",
                    help="all=20 个锁定提示词；primary=仅 E1-E5/C1-C5（H1 主分析用到的 10 个，省一半 GPU 时间）")
    a = ap.parse_args()
    run(model_name=a.model, limit=a.limit, samples_path=a.samples, cache_dir=a.cache_dir,
        out_path=a.out, resume=not a.no_resume, compute_hd95=not a.no_hd95,
        flush_every=a.flush_every, prompts=a.prompts)


if __name__ == "__main__":
    main()
