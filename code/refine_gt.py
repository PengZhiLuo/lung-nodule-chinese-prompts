"""
精标子集 vs 参考真值的一致性分析（3D Slicer 手勾 vs LIDC 共识 / 球形 GT）。

用途（2026-12-18 更新：主分析 GT 已改为 LIDC 官方轮廓，本步降为可选加分）：
  - 默认 --gt auto：优先对比 LIDC 共识轮廓（cache/slices_gt）；没有则退回球形 GT。
  - 做的是「人工精标 vs 参考真值」的读者一致性（Dice/ICC），不是必须步骤。

你只需要做两件事：
  1) 在 3D Slicer 里把精标 mask 导出成 NRRD/NIfTI，放到 data/manual_seg/
  2) 文件名用 case_id 命名，如 <case_id>.nrrd（或 .nii.gz）

然后跑：
  python refine_gt.py                    # 计算一致性，出表
  python refine_gt.py --selfcheck        # 合成数据自检，不需要真实文件

输出：results/refine_consistency.csv  和控制台摘要
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import metrics as M


def case_ids_with_manual():
    d = C.DATA_DIR.parent / "manual_seg"
    if not d.exists():
        return d, []
    ids = []
    for p in sorted(d.iterdir()):
        stem = p.name
        for suf in (".nrrd", ".nii.gz", ".nii", ".npy"):
            if stem.endswith(suf):
                ids.append(stem[: -len(suf)])
                break
    return d, ids


def load_manual_mask(path, reference_shape, center_slice):
    """
    读取精标 mask，并裁到与球形 GT 对应的中心层±SLICE_CONTEXT 共 5 张切片。

    约定：精标必须在**同一份 LUNA16 .mhd（未重采样）**上勾画并导出 nrrd/nii，
    这样体数据形状和轴序与缓存一致：SimpleITK GetArrayFromImage 得到 (z, y, x)，
    与 prepare_data 缓存的 masks (5, H, W) 轴序相同，无需转置。
    """
    import SimpleITK as sitk
    ext = path.name.lower()
    if ext.endswith(".npy"):
        vol = np.load(path)
    else:
        img = sitk.ReadImage(str(path))
        vol = sitk.GetArrayFromImage(img) > 0        # (z, y, x)，与 CT 同轴序
    vol = vol.astype(bool)

    _, H, W = reference_shape
    out = np.zeros((C.SLICE_CONTEXT * 2 + 1, H, W), dtype=bool)
    z0 = int(round(center_slice)) - C.SLICE_CONTEXT
    for out_i in range(C.SLICE_CONTEXT * 2 + 1):
        z = z0 + out_i
        if 0 <= z < vol.shape[0]:
            slab = vol[z]
            if slab.shape != (H, W):
                slab = _center_crop_or_pad(slab, H, W)
            out[out_i] = slab
    return out


def _center_crop_or_pad(slab, H, W):
    """尺寸不符时：居中裁剪（过大）或居中补零（过小）。理想情况不会触发。"""
    sh, sw = slab.shape
    out = np.zeros((H, W), dtype=bool)
    y0 = max(0, (sh - H) // 2)
    x0 = max(0, (sw - W) // 2)
    h = min(H, sh)
    w = min(W, sw)
    out[:h, :w] = slab[y0:y0 + h, x0:x0 + w]
    return out


def _sample_center_slices():
    """从 results/samples_100.csv 读 case_id -> 结节中心层 center_slice。"""
    p = C.RESULTS_DIR / "samples_100.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    if "center_slice" not in df.columns:
        return {}
    return {str(r.case_id): int(r.center_slice) for r in df.itertuples()}


def gt_from_cache(case_id, source="auto"):
    """读取对比用参考 mask。source: auto（有 LIDC 共识真值就用它，否则球形）/ lidc / sphere。"""
    if source in ("auto", "lidc"):
        p = C.GT_CACHE_DIR / f"{case_id}.npz"
        if p.exists():
            with np.load(p) as d:
                return d["masks"].astype(bool), tuple(float(x) for x in d["spacing"]), float(d["diameter_mm"]), "lidc"
        if source == "lidc":
            raise FileNotFoundError(f"LIDC GT 不存在：{p}（先跑 lidc_gt.py）")
    p = C.CACHE_DIR / f"{case_id}.npz"
    with np.load(p) as d:
        return d["masks"].astype(bool), tuple(float(x) for x in d["spacing"]), float(d["diameter_mm"]), "sphere"


def icc(a, b):
    """ICC(2,1) 双向随机效应、绝对一致 —— 用两组病例级 Dice 的一致性。"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = len(a)
    if n < 2:
        return float("nan")
    mean_j = (a + b) / 2
    grand = mean_j.mean()
    ms_between = 2 * np.sum((mean_j - grand) ** 2) / (n - 1)
    ms_within = np.sum((a - b) ** 2) / n
    ms_error = np.sum(((a - grand) + (b - grand)) ** 2) / (n - 1) / 2
    denom = ms_between + ms_within + 2 * ms_error
    if denom == 0:
        return float("nan")
    return float((ms_between - ms_error) / denom)


def analyze_selfcheck():
    """合成数据：球形 GT = 一个球，精标 = 球加噪声，验证脚本逻辑。"""
    rng = np.random.default_rng(0)
    rows = []
    dices_sphere_vs_sphere, dices_sphere_vs_refined = [], []
    for i in range(6):
        vol = np.zeros((5, 64, 64), bool)
        yy, xx = np.mgrid[0:64, 0:64]
        r = 6 + i
        for z in range(5):
            vol[z] = (xx - 32) ** 2 + (yy - 32) ** 2 <= r ** 2
        sphere = vol.copy()
        refined = vol.copy()
        # 模拟人工精标：删几个像素 + 加几个像素
        refined &= rng.random(refined.shape) > 0.02
        refined |= rng.random(refined.shape) < 0.002
        d_same = M.dice(sphere, sphere)
        d_ref = M.dice(sphere, refined)
        dices_sphere_vs_sphere.append(d_same)
        dices_sphere_vs_refined.append(d_ref)
        rows.append(dict(case_id=f"syn{i}", diameter_mm=r * 2,
                         dice_vs_manual=d_ref, hd95_vs_manual=M.hd95(sphere, refined, spacing=(0.7, 0.7, 2.5)),
                         vol_sphere=int(sphere.sum()), vol_manual=int(refined.sum())))
    df = pd.DataFrame(rows)
    print("[selfcheck] 合成精标一致性样例：")
    print(df[["case_id", "dice_vs_manual", "vol_sphere", "vol_manual"]].to_string(index=False))
    print(f"[selfcheck] 平均 Dice(球 vs 人工)= {df.dice_vs_manual.mean():.3f}")
    print("[PASS] refine_gt 自检通过（逻辑可运行）")
    return df


def analyze_real(gt_source="auto"):
    d, ids = case_ids_with_manual()
    if not ids:
        print("[warn] data/manual_seg/ 里没有 mask 文件。先导出精标 mask。")
        return None
    centers = _sample_center_slices()
    if not centers:
        print("[warn] 找不到 results/samples_100.csv（或缺少 center_slice 列）。"
              "先跑 prepare_data.py 生成抽样表，否则无法定位结节所在层。")
        return None
    rows = []
    ref_label = None
    for cid in ids:
        try:
            ref, spacing, diam, kind = gt_from_cache(cid, source=gt_source)
        except FileNotFoundError as e:
            print(f"[skip] {cid}: {e}")
            continue
        ref_label = "LIDC 共识轮廓（放射科医师）" if kind == "lidc" else "球形近似 GT"
        if cid not in centers:
            print(f"[skip] {cid}: samples_100.csv 里没有这个 case_id（文件名要和它一致）")
            continue
        center_slice = centers[cid]
        path = next(p for p in d.iterdir() if p.name.startswith(cid + "."))
        manual = load_manual_mask(path, ref.shape, center_slice)
        rows.append(dict(case_id=cid, diameter_mm=diam, ref=kind,
                         dice_vs_manual=M.dice(ref, manual),
                         hd95_vs_manual=M.hd95(ref, manual, spacing=spacing),
                         vol_ref=int(ref.sum()), vol_manual=int(manual.sum())))
    if not rows:
        print("[warn] 没有可比对的病例。")
        return None
    df = pd.DataFrame(rows)
    out = C.RESULTS_DIR / "refine_consistency.csv"
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[done] {len(df)} 例一致性结果（参考 = {ref_label}）-> {out}")
    print(f"       平均 Dice = {df.dice_vs_manual.mean():.3f} ± {df.dice_vs_manual.std():.3f}")
    print(f"       体积 ICC(2,1) = {icc(df.vol_ref.values, df.vol_manual.values):.3f}")
    print(f"[hint] 写进论文：'人工精标与{ref_label}平均 Dice {df.dice_vs_manual.mean():.2f}，"
          f"ICC {icc(df.vol_ref.values, df.vol_manual.values):.2f}。'")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--gt", choices=["auto", "lidc", "sphere"], default="auto",
                    help="对比参考：auto=有 LIDC 共识就用它，否则球形（默认）；lidc；sphere")
    args = ap.parse_args()
    if args.selfcheck:
        analyze_selfcheck()
    else:
        analyze_real(gt_source=args.gt)


if __name__ == "__main__":
    main()
