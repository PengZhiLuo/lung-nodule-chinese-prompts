"""
推理主脚本：病例 × 提示词 矩阵，输出长表结果（可断点续跑）。

用法：
    python run_inference.py --limit 3          # 快测：只跑 3 例
    python run_inference.py --model sam3       # 正式跑 SAM3 原生
    python run_inference.py --model medsam3 --checkpoint /path/to/ckpt.pt

输出：
    results/raw_results.csv   每行 = (病例, 提示词) 一条
    results/slice_results.csv 每行 = (病例, 切片, 提示词) 一条（细节，可选）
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


def load_samples():
    p = C.RESULTS_DIR / "samples_100.csv"
    if not p.exists():
        raise FileNotFoundError("先运行 python prepare_data.py 生成 samples_100.csv")
    return pd.read_csv(p, encoding="utf-8-sig")


def load_cache(case_id):
    """优先读 LIDC 官方轮廓真值缓存（cache/slices_gt），没有再退回球形 GT（cache/slices）。"""
    p = C.GT_CACHE_DIR / f"{case_id}.npz"
    if not p.exists():
        p = C.CACHE_DIR / f"{case_id}.npz"
    d = np.load(p)
    return dict(
        images=d["images"], masks=d["masks"].astype(bool),
        spacing=tuple(float(x) for x in d["spacing"]),
        diameter_mm=float(d["diameter_mm"]),
    )


def result_key(row, prompt_id):
    return f"{row['case_id']}||{prompt_id}"


def run(model_name=None, limit=None, checkpoint=None, save_slices=True, resume=True):
    import config as C
    name = model_name or C.MODEL
    adapter = build_adapter(name)
    samples = load_samples()
    if limit:
        samples = samples.head(limit)

    out_csv = C.RESULTS_DIR / "raw_results.csv"
    slice_csv = C.RESULTS_DIR / "slice_results.csv"
    done = set()
    if resume and out_csv.exists():
        old = pd.read_csv(out_csv, encoding="utf-8-sig")
        if "key" in old.columns and "model" in old.columns:
            done = set(old.loc[old.model == name, "key"].astype(str))

    case_rows, slice_rows = [], []
    t0 = time.time()
    total = len(samples) * len(C.PROMPTS)
    cnt = 0
    FLUSH_EVERY = 100      # 每新增 100 条病例级结果（= 5 例 × 20 词）落盘一次
    n_flushed = 0

    def flush_progress():
        """把已完成的病例级/切片级行合入既有 CSV（临时文件 + 原子替换）。
        原实现只在全部样本跑完才写盘：长任务（单模型 1–4 小时）中途被打断/抢占
        会整段进度清零。改为阶段性落盘后，重跑同一命令即可断点续跑（2026-12-20）。"""
        nonlocal n_flushed
        if not case_rows:
            return
        new_case = pd.DataFrame(case_rows)
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        if out_csv.exists() and resume:
            old = pd.read_csv(out_csv, encoding="utf-8-sig")
            if ("model" in old.columns and "key" in old.columns
                    and "key" in new_case.columns):
                is_other = old["model"].astype(str) != str(name)
                new_keys = set(new_case["key"].astype(str))
                keep_old = old[is_other | ~old["key"].astype(str).isin(new_keys)]
            elif "model" in old.columns:
                keep_old = old[old["model"].astype(str) != str(name)]
            else:
                keep_old = old
            merged_now = pd.concat([keep_old, new_case], ignore_index=True)
        else:
            merged_now = new_case
        tmp = out_csv.with_name(out_csv.name + ".tmp")
        merged_now.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, out_csv)

        if save_slices and slice_rows:
            new_slice = pd.DataFrame(slice_rows)
            if slice_csv.exists() and resume:
                old_s = pd.read_csv(slice_csv, encoding="utf-8-sig")
                if ("model" in old_s.columns and "case_id" in old_s.columns
                        and "case_id" in new_slice.columns):
                    same = old_s["model"].astype(str) == str(name)
                    new_cases = set(new_slice["case_id"].astype(str))
                    keep_s = old_s[~same | ~old_s["case_id"].astype(str).isin(new_cases)]
                elif "model" in old_s.columns:
                    keep_s = old_s[old_s["model"].astype(str) != str(name)]
                else:
                    keep_s = old_s
                merged_s = pd.concat([keep_s, new_slice], ignore_index=True)
            else:
                merged_s = new_slice
            tmp_s = slice_csv.with_name(slice_csv.name + ".tmp")
            merged_s.to_csv(tmp_s, index=False, encoding="utf-8-sig")
            os.replace(tmp_s, slice_csv)
        n_flushed = len(case_rows)

    for _, row in samples.iterrows():
        cache = load_cache(str(row.case_id))
        imgs, gts = cache["images"], cache["masks"]
        spacing = cache["spacing"]                        # (sz, sy, sx)
        spacing_xy = (float(spacing[2]), float(spacing[1]))  # (sx, sy)
        d_ref_mm = M.max_caliper_diameter(gts, spacing_xy)   # 真值最大轴位直径（临床后果指标用）

        # 逐提示词：先收集 5 张切片的 pred，再算病例级指标
        for pr in C.PROMPTS:
            key = result_key(row, pr["id"])
            cnt += 1
            if key in done:
                continue

            preds = []
            statuses = []
            n_cand = 0
            for si in range(imgs.shape[0]):
                pred, status, nc = adapter.predict(imgs[si], pr["text"])
                preds.append(pred)
                statuses.append(status)
                n_cand = max(n_cand, nc)

                det_s, iou_s = M.detected(pred, gts[si], C.DETECTION_IOU_THRESHOLD)
                if save_slices:
                    slice_rows.append(dict(
                        case_id=row.case_id, slice_idx=si,
                        prompt_id=pr["id"], prompt_text=pr["text"],
                        group=pr["group"], lang=pr["lang"], model=name,
                        dice=M.dice(pred, gts[si]),
                        hd95=M.hd95(pred, gts[si], spacing=spacing),
                        iou=iou_s, detected=det_s, status=status,
                    ))

            preds = np.stack(preds)  # (n,H,W) bool
            # 病例级：volume Dice/HD95 + best-slice Dice + 任一切片检出
            d_vol = M.dice(preds, gts)
            h_vol = M.hd95(preds, gts, spacing=spacing)
            d_best = max(M.dice(preds[i], gts[i]) for i in range(len(preds)))
            det_flags = [M.detected(preds[i], gts[i], C.DETECTION_IOU_THRESHOLD)[0]
                         for i in range(len(preds))]
            det_case = int(any(det_flags))
            errs = [s for s in statuses if str(s).startswith("error:")]
            status_case = errs[0] if errs else ("empty" if not preds.any() else "ok")
            d_pred_mm = M.max_caliper_diameter(preds, spacing_xy)

            case_rows.append(dict(
                key=key, case_id=row.case_id,
                seriesuid=row.get("seriesuid", row.case_id),
                diameter_mm=cache["diameter_mm"],
                d_ref_mm=d_ref_mm, d_pred_mm=d_pred_mm,
                prompt_id=pr["id"], prompt_text=pr["text"],
                group=pr["group"], lang=pr["lang"], pair=pr["pair"],
                model=name, dice=d_vol, hd95=h_vol, dice_best_slice=d_best,
                detected=det_case, n_slices=len(preds),
                n_candidates=n_cand, status=status_case,
            ))

        if len(samples) <= 20 or len(case_rows) // 20 != (len(case_rows) - len(C.PROMPTS)) // 20:
            print(f"[info] {cnt}/{total} 例×提示词 完成，用时 {time.time()-t0:.0f}s", flush=True)
        if len(case_rows) - n_flushed >= FLUSH_EVERY:
            flush_progress()
            print(f"[info] 已落盘 {len(case_rows)} 条病例级结果（断点已保存）", flush=True)

    # 收尾：写回剩余（合并已有）
    flush_progress()
    n_new = len(case_rows)
    print(f"[done] {name}: {n_new} 条病例级结果 -> {out_csv}")
    print(f"        用时 {time.time()-t0:.0f}s")
    return pd.DataFrame(case_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="mock / sam3 / medsam3（默认读 config.MODEL）")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 例（快测）")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-slices", action="store_true")
    args = ap.parse_args()

    run(model_name=args.model, limit=args.limit, checkpoint=args.checkpoint,
        save_slices=not args.no_slices, resume=not args.no_resume)


if __name__ == "__main__":
    main()
