"""
框提示对照（oracle box）：把真值 mask 的 bbox 当提示，测"定位已经给出"时的分割上限。

回答审稿人必问的那句话：
  "文本提示差，是因为模型没找到结节，还是找到了但勾不准？"
  —— 框提示给到位置后 Dice 若是 0.85，说明瓶颈是"找不到"（定位/语言）；若仍只有 0.5，是"轮廓本身难"。

用法：
  python run_box_prompt.py --model sam3 --limit 5              # 先试 5 例
  python run_box_prompt.py --model sam3                        # 纯框提示（默认）
  python run_box_prompt.py --model sam3 --with-text "肺结节"     # 文本 + 框
输出：
  results/box_results.csv   每病例一行（model / condition / dice / hd95 / status）
"""
import argparse

import numpy as np
import pandas as pd

import config as C
import metrics as M
from adapters import build_adapter
from run_inference import load_cache, load_samples


def bbox_from_mask(m):
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def run(model_name=None, with_text=None, limit=None):
    name = model_name or C.MODEL
    adapter = build_adapter(name)
    if not getattr(adapter, "supports_box", False):
        raise SystemExit(f"{name} 不支持框提示（只有 sam3 / medsam3 / mock 支持；joey_medsam3 跳过）")

    samples = load_samples()
    if limit:
        samples = samples.head(limit)
    cond = ("box+text:" + with_text) if with_text else "box_only"

    rows = []
    for _, row in samples.iterrows():
        cache = load_cache(str(row.case_id))
        imgs, gts, spacing = cache["images"], cache["masks"], cache["spacing"]
        dices, hds, statuses, n_cand, n_used = [], [], [], 0, 0
        preds = np.zeros(gts.shape, dtype=bool)

        for si in range(imgs.shape[0]):
            bb = bbox_from_mask(gts[si])
            if bb is None:
                continue
            pred, status, nc = adapter.predict_box(imgs[si], bb, prompt_text=with_text)
            preds[si] = pred
            statuses.append(status)
            n_cand = max(n_cand, nc)
            n_used += 1
            dices.append(M.dice(pred, gts[si]))
            hds.append(M.hd95(pred, gts[si], spacing=spacing))

        errs = [s for s in statuses if str(s).startswith("error:")]
        rows.append(dict(
            model=name, condition=cond, case_id=row.case_id,
            seriesuid=row.get("seriesuid", row.case_id),
            diameter_mm=float(row.diameter_mm), n_slices_used=n_used,
            dice_mean_slice=float(np.mean(dices)) if dices else float("nan"),
            dice_vol=M.dice(preds, gts),
            hd95_vol=M.hd95(preds, gts, spacing=spacing),
            detected=int(max(dices) >= C.DETECTION_IOU_THRESHOLD) if dices else 0,
            n_candidates=n_cand,
            status=errs[0] if errs else ("empty" if not preds.any() else "ok"),
        ))

    out = pd.DataFrame(rows)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = C.RESULTS_DIR / "box_results.csv"
    if out_csv.exists():
        old = pd.read_csv(out_csv, encoding="utf-8-sig")
        old = old[~((old.model == name) & (old.condition == cond))]
        out = pd.concat([old, out], ignore_index=True)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")

    ok = out[(out.model == name) & (out.condition == cond) & (out.status == "ok")]
    print(f"[done] {name} [{cond}] {len(rows)} 例 -> {out_csv}")
    if len(ok):
        print(f"        dice_mean_slice={ok.dice_mean_slice.mean():.3f}  "
              f"detected={ok.detected.mean() * 100:.1f}%")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="sam3 / medsam3 / mock")
    ap.add_argument("--with-text", default=None, help="文本+框：给定一个提示词（如 肺结节）")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(model_name=a.model, with_text=a.with_text, limit=a.limit)
