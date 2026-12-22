"""诊断可视化：某模型 × 某病例 × 若干提示词，逐切片打印 pred/GT 面积与 Dice，
并输出一张叠加图（红=GT 轮廓，绿=预测轮廓）。

用法：
    python diag_visual.py --model medsam3 --case-index 0
    python diag_visual.py --model medsam3 --case-index 0 --prompts E2,C2,E4,C5
输出：
    终端逐提示词摘要 + results/diag_{model}_case{idx}.png（可下载查看）
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

import config as C
import metrics as M
from adapters import build_adapter
from run_inference import load_cache, load_samples

PROMPT_MAP = {p["id"]: p["text"] for p in C.PROMPTS}


def contour(mask):
    m = mask.astype(bool)
    if not m.any():
        return np.zeros_like(m)
    er = ndimage.binary_erosion(m, iterations=1)
    return m & ~er


def overlay(rgb, gt, pred):
    if rgb.ndim == 2:                      # CT 切片缓存是灰度 (H,W)
        rgb = np.stack([rgb] * 3, axis=-1)
    im = rgb.copy()
    # 红：GT 轮廓；绿：预测轮廓；重合处偏黄（顺序：先红后绿）
    g = contour(gt)
    p = contour(pred)
    im[g] = [255, 60, 60]
    im[p] = [0, 255, 80]
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medsam3")
    ap.add_argument("--case-index", type=int, default=0)
    ap.add_argument("--prompts", default="E1,E2,E4,C1,C2,C6,C7,M1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    adapter = build_adapter(args.model)
    samples = load_samples()
    row = samples.iloc[args.case_index]
    cache = load_cache(str(row.case_id))
    imgs = cache["images"]
    gts = cache["masks"].astype(bool)
    n, h, w = imgs.shape
    print(f"[diag] model={args.model} case_id={row.case_id} slices={n} shape={h}x{w} "
          f"gt_area_per_slice={[int(g.sum()) for g in gts]}")

    pids = [x.strip() for x in args.prompts.split(",") if x.strip()]
    panels = []
    for pid in pids:
        text = PROMPT_MAP.get(pid, pid)
        dices, areas, gt_areas, best = [], [], [], None
        statuses = set()
        for si in range(n):
            pred, status, nc = adapter.predict(imgs[si], text)
            statuses.add(status)
            pb = np.asarray(pred, dtype=bool)
            d = M.dice(pb, gts[si])
            dices.append(d)
            areas.append(int(pb.sum()))
            gt_areas.append(int(gts[si].sum()))
            if best is None or d > best[0]:
                best = (d, si, pb)
        pa = areas[int(np.argmax(dices))] if dices else 0
        print(f"[diag] {pid} '{text}': dice={[round(float(x), 3) for x in dices]} "
              f"pred_area={areas} gt_area={gt_areas} status={sorted(statuses)}")
        # 拼图：最接近 GT 的切片（若无分割取中间层）
        si = best[1]
        ov = overlay(imgs[si], gts[si], best[2])
        panels.append((pid, si, ov))

    # 横向拼成 4 列网格，每格放大 2 倍
    cols = min(4, len(panels))
    rows = (len(panels) + cols - 1) // cols
    scale = 2
    cell_w, cell_h = w * scale, h * scale
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (pid, si, ov) in enumerate(panels):
        r, c = divmod(idx, cols)
        pim = Image.fromarray(ov).resize((cell_w, cell_h), Image.NEAREST)
        canvas.paste(pim, (c * cell_w, r * cell_h))
        draw.text((c * cell_w + 6, r * cell_h + 6), f"{pid} z={si}", fill=(255, 255, 0))
    out = Path(args.out) if args.out else (C.RESULTS_DIR / f"diag_{args.model}_case{args.case_index}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"[diag] saved -> {out}")


if __name__ == "__main__":
    main()
