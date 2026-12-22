"""
外部验证推理：对 prepare_lndb_external.py 生成的 LNDb 缓存跑 20 个锁定提示词 × 3 个模型。

用法（在代码目录运行）：
  python run_external.py --data-dir external/lndb --model mock --limit 2   # 自检
  python run_external.py --data-dir external/lndb --model sam3             # 全量
  python run_external.py --data-dir external/lndb --model medsam3
  python run_external.py --data-dir external/lndb --model joey_medsam3

输出：
  {data-dir}/results/raw_results_external.csv
  列与主实验 raw_results.csv 一致（case_id 为 LNDb 编号；diameter_mm 为共识 mask 等效直径）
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


def load_external_cache(case_id, cache_dir):
    p = Path(cache_dir) / f"{case_id}.npz"
    with np.load(p) as d:
        return dict(
            images=d["images"],
            masks=d["masks"].astype(bool),
            spacing=tuple(float(x) for x in d["spacing"]),
            diameter_mm=float(d["diameter_mm"]),
        )


def run(model_name, data_dir, limit=None, samples_path=None, out_path=None,
        resume=True, flush_every=100):
    data_dir = Path(data_dir)
    cache_dir = data_dir / "cache"
    samples_path = Path(samples_path or (data_dir / "samples_lndb.csv"))
    out_path = Path(out_path or (data_dir / "results" / "raw_results_external.csv"))
    if not samples_path.exists():
        raise FileNotFoundError(f"找不到 {samples_path}；先运行 prepare_lndb_external.py")
    samples = pd.read_csv(samples_path, encoding="utf-8-sig")
    samples = samples[samples["status"].astype(str) == "ok"].reset_index(drop=True) \
        if "status" in samples.columns else samples
    if limit:
        samples = samples.head(limit)
    adapter = build_adapter(model_name)

    done = set()
    if resume and out_path.exists():
        old = pd.read_csv(out_path, encoding="utf-8-sig")
        if "key" in old.columns and "model" in old.columns:
            done = set(old.loc[old["model"] == model_name, "key"].astype(str))

    rows = []
    n_flushed = 0
    t0 = time.time()

    def flush():
        nonlocal n_flushed
        if not rows:
            return
        new = pd.DataFrame(rows)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and resume:
            old = pd.read_csv(out_path, encoding="utf-8-sig")
            keep = old[old["model"].astype(str) != str(model_name)] if "model" in old.columns else old.iloc[0:0]
            merged = pd.concat([keep, new], ignore_index=True)
        else:
            merged = new
        tmp = out_path.with_name(out_path.name + ".tmp")
        merged.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, out_path)
        n_flushed = len(rows)

    total = len(samples) * len(C.PROMPTS)
    cnt = 0
    for _, row in samples.iterrows():
        cache = load_external_cache(str(row["case_id"]), cache_dir)
        imgs, gts, spacing = cache["images"], cache["masks"], cache["spacing"]
        spacing_xy = (float(spacing[2]), float(spacing[1]))
        d_ref_mm = M.max_caliper_diameter(gts, spacing_xy)

        for pr in C.PROMPTS:
            key = f"{row['case_id']}||{pr['id']}"
            cnt += 1
            if key in done:
                continue
            preds, statuses, n_cand = [], [], 0
            for si in range(imgs.shape[0]):
                pred, status, nc = adapter.predict(imgs[si], pr["text"])
                preds.append(pred)
                statuses.append(status)
                n_cand = max(n_cand, nc)
            preds = np.stack(preds)
            errs = [s for s in statuses if str(s).startswith("error:")]
            status_case = errs[0] if errs else ("empty" if not preds.any() else "ok")
            d_best = max(M.dice(preds[i], gts[i]) for i in range(len(preds)))
            det_flags = [M.detected(preds[i], gts[i], C.DETECTION_IOU_THRESHOLD)[0] for i in range(len(preds))]
            rows.append(dict(
                key=key, case_id=row["case_id"], seriesuid=row.get("seriesuid", row["case_id"]),
                diameter_mm=float(cache["diameter_mm"]), d_ref_mm=d_ref_mm,
                d_pred_mm=M.max_caliper_diameter(preds, spacing_xy),
                prompt_id=pr["id"], prompt_text=pr["text"], group=pr["group"], lang=pr["lang"],
                pair=pr["pair"], model=model_name, dice=M.dice(preds, gts),
                hd95=M.hd95(preds, gts, spacing=spacing), dice_best_slice=d_best,
                detected=int(any(det_flags)), n_slices=len(preds), n_candidates=n_cand,
                status=status_case,
            ))
        if len(rows) - n_flushed >= flush_every:
            flush()
            print(f"[info] {cnt}/{total} 例×提示词，已写入 {len(rows)} 条", flush=True)

    flush()
    print(f"[done] {model_name} (external): {len(rows)} 条 -> {out_path}（用时 {time.time()-t0:.0f}s）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="mock / sam3 / medsam3 / joey_medsam3")
    ap.add_argument("--data-dir", required=True, help="prepare_lndb_external.py 的 --out-dir")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--samples", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()
    run(a.model, a.data_dir, limit=a.limit, samples_path=a.samples, out_path=a.out,
        resume=not a.no_resume)


if __name__ == "__main__":
    main()
