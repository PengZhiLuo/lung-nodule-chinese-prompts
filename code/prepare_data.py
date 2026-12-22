"""
数据准备：固定 100 例抽样 + 球形 GT 生成 + 切片缓存。

用法：
    python prepare_data.py --synthetic   # 生成合成数据用于自检（不需要 LUNA16）
    python prepare_data.py               # 用真实 LUNA16（需先放好 annotations.csv 和 *.mhd）

LUNA16 annotations.csv 格式：
    seriesuid,coordX,coordY,coordZ,diameter_mm
坐标为世界坐标 (x,y,z)，单位 mm。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C


# ────────────────────────────────────────────────────────────────
# 真实数据路径
# ────────────────────────────────────────────────────────────────
def find_mhd(seriesuid, data_dir=None):
    """在 data_dir 下按 seriesuid 找 .mhd 文件。"""
    data_dir = Path(data_dir or C.DATA_DIR)
    hits = list(data_dir.rglob(f"{seriesuid}.mhd"))
    return hits[0] if hits else None


def load_annotations(csv_path=None):
    p = Path(csv_path or C.ANNOT_CSV)
    if not p.exists():
        raise FileNotFoundError(
            f"找不到标注文件 {p}\n"
            f"请把 LUNA16 的 annotations.csv 放到 {C.DATA_DIR}\n"
            f"或先用 python prepare_data.py --synthetic 做自检。"
        )
    df = pd.read_csv(p)
    need = {"seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"annotations.csv 缺少列: {missing}")
    return df


def local_mhd_map(data_dir=None):
    """扫描本地已下载的 *.mhd，返回 {seriesuid: path}（避免逐例 rglob 慢搜）。"""
    data_dir = Path(data_dir or C.DATA_DIR)
    mp = {}
    if data_dir.exists():
        for p in data_dir.rglob("*.mhd"):
            mp[p.stem] = p
    return mp


def sample_cases(df, n=None, seed=None, available=None):
    """固定种子抽 N 个 seriesuid，每个 seriesuid 取直径最大的结节。

    available: 可选 set。只从这些 seriesuid 中抽（通常是本地已下载 *.mhd 的病例）。
    只下载了部分 subset 时务必传它，否则抽到的 100 例里大多数找不到图像会被跳过。
    """
    n, seed = n or C.N_CASES, seed if seed is not None else C.SEED
    # 每个系列取最大结节
    idx = df.groupby("seriesuid")["diameter_mm"].idxmax()
    one_per_series = df.loc[idx].reset_index(drop=True)
    uids = one_per_series["seriesuid"].dropna().unique()
    if available is not None:
        uids = sorted(set(uids) & set(available))
    else:
        uids = sorted(uids)
    if len(uids) == 0:
        raise RuntimeError(
            "本地没有任何已下载的 LUNA16 病例（data/luna16/ 下找不到 *.mhd）。\n"
            "请确认：subset*.zip 已解压、且解压后的 .mhd 与 .raw 文件在 data/luna16/ 里。"
        )
    uids = np.array(uids)
    if len(uids) < n:
        print(f"[warn] 本地可用病例 {len(uids)} 例 < N_CASES={n}，将全部使用。")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(uids, size=min(n, len(uids)), replace=False)
    sampled = one_per_series[one_per_series["seriesuid"].isin(chosen)].copy()
    sampled = sampled.sort_values("seriesuid").reset_index(drop=True)
    return sampled


def ct_window(arr_hu, center=None, width=None):
    """肺窗转 uint8（0-255），用于喂给在自然图像上预训练的 SAM3。"""
    center = center if center is not None else C.WINDOW_CENTER
    width = width if width is not None else C.WINDOW_WIDTH
    lo, hi = center - width / 2.0, center + width / 2.0
    out = (np.clip(arr_hu, lo, hi) - lo) / (hi - lo) * 255.0
    return out.astype(np.uint8)


def sphere_gt(shape_zyx, center_voxel_xyz, diameter_mm, spacing_zyx):
    """
    生成椭球（球形近似）GT mask。
    shape_zyx: (D,H,W)
    center_voxel_xyz: 结节中心的体素索引 (i,j,k) 对应 (x,y,z)
    diameter_mm: 结节直径
    spacing_zyx: (sz,sy,sx) 每体素物理尺寸 mm
    """
    D, H, W = shape_zyx
    i, j, k = center_voxel_xyz
    sz, sy, sx = spacing_zyx
    r = diameter_mm / 2.0
    rz, ry, rx = r / sz, r / sy, r / sx
    zz, yy, xx = np.ogrid[:D, :H, :W]
    mask = ((zz - k) / max(rz, 1e-6)) ** 2 + \
           ((yy - j) / max(ry, 1e-6)) ** 2 + \
           ((xx - i) / max(rx, 1e-6)) ** 2 <= 1.0
    return mask.astype(np.uint8)


def build_cache_from_luna(n=None):
    """从真实 LUNA16 构造样本缓存。"""
    import SimpleITK as sitk

    df = load_annotations()
    mhd_map = local_mhd_map()
    n_all = df["seriesuid"].nunique()
    print(f"[info] annotations 共 {n_all} 个 seriesuid；本地已下载 {len(mhd_map)} 例 *.mhd")
    sampled = sample_cases(df, n=n, available=set(mhd_map))
    print(f"[info] 从本地可用病例中按 seed={C.SEED} 抽中 {len(sampled)} 例")
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    meta_rows = []
    n_ok = 0
    for _, row in sampled.iterrows():
        uid = row["seriesuid"]
        mhd = mhd_map.get(uid)
        if mhd is None:
            print(f"[skip] 找不到 image: {uid}")
            continue
        img = sitk.ReadImage(str(mhd))
        arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z,Y,X), HU
        spacing = img.GetSpacing()                            # (sx,sy,sz)
        spacing_zyx = (spacing[2], spacing[1], spacing[0])
        world_pt = (float(row.coordX), float(row.coordY), float(row.coordZ))
        vox = img.TransformPhysicalPointToIndex(world_pt)     # (i,j,k)
        d_mm = float(row.diameter_mm)

        gt_vol = sphere_gt(arr.shape, vox, d_mm, spacing_zyx)
        k = vox[2]
        lo = max(0, k - C.SLICE_CONTEXT)
        hi = min(arr.shape[0], k + C.SLICE_CONTEXT + 1)
        slices_u8 = ct_window(arr[lo:hi])
        masks = gt_vol[lo:hi]

        uid_safe = str(uid).replace("/", "_").replace("\\", "_")
        out = C.CACHE_DIR / f"{uid_safe}.npz"
        np.savez_compressed(
            out,
            images=slices_u8,          # (n,H,W) uint8
            masks=masks,               # (n,H,W) uint8
            spacing=np.array(spacing_zyx, dtype=np.float32),
            center_local=k - lo,
            diameter_mm=d_mm,
            seriesuid=uid,
        )
        meta_rows.append(dict(
            case_id=uid_safe, seriesuid=uid, diameter_mm=d_mm,
            center_world_x=world_pt[0], center_world_y=world_pt[1],
            center_world_z=world_pt[2], center_slice=k,
            n_slices=hi - lo, mhd=str(mhd), cache=str(out),
        ))
        n_ok += 1
        if n_ok % 20 == 0:
            print(f"[info] 已缓存 {n_ok} 例")

    meta = pd.DataFrame(meta_rows)
    out_csv = C.RESULTS_DIR / "samples_100.csv"
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[done] 缓存 {n_ok} 例 -> {out_csv}")
    return meta


# ────────────────────────────────────────────────────────────────
# 合成数据（自检用，不依赖 LUNA16）
# ────────────────────────────────────────────────────────────────
def build_cache_synthetic(n_cases=None, seed=None):
    n_cases, seed = n_cases or 12, seed if seed is not None else C.SEED
    rng = np.random.default_rng(seed)
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_rows = []
    H = W = 128
    for ix in range(n_cases):
        D = 24
        vol = rng.normal(-800, 120, (D, H, W)).astype(np.float32)  # 肺野背景
        k = int(rng.integers(8, D - 8))
        d_mm = float(rng.uniform(4, 20))
        r = d_mm / 2.0 / 0.7  # spacing 近似 0.7mm
        yy, xx = np.ogrid[:H, :W]
        cy, cx = int(rng.integers(40, 88)), int(rng.integers(40, 88))
        disk = ((yy - cy) / max(r, 2)) ** 2 + ((xx - cx) / max(r, 2)) ** 2 <= 1
        gt_vol = np.zeros((D, H, W), dtype=np.uint8)
        for dz in range(-1, 2):
            gt_vol[k + dz][disk] = 1
            vol[k + dz][disk] += 300  # 结节比背景亮

        lo, hi = max(0, k - C.SLICE_CONTEXT), min(D, k + C.SLICE_CONTEXT + 1)
        case_id = f"SYN_{ix:03d}"
        out = C.CACHE_DIR / f"{case_id}.npz"
        np.savez_compressed(
            out,
            images=ct_window(vol[lo:hi]), masks=gt_vol[lo:hi],
            spacing=np.array([1.0, 0.7, 0.7], dtype=np.float32),
            center_local=k - lo, diameter_mm=d_mm, seriesuid=case_id,
        )
        meta_rows.append(dict(
            case_id=case_id, seriesuid=case_id, diameter_mm=d_mm,
            center_world_x=cx * 0.7, center_world_y=cy * 0.7,
            center_world_z=k * 1.0, center_slice=k,
            n_slices=hi - lo, mhd="(synthetic)", cache=str(out),
        ))
    meta = pd.DataFrame(meta_rows)
    out_csv = C.RESULTS_DIR / "samples_100.csv"
    meta.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[done] 合成 {n_cases} 例 -> {out_csv}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="生成合成数据用于自检")
    ap.add_argument("--n", type=int, default=None, help="病例数（合成模式默认12，真实默认100）")
    args = ap.parse_args()

    if args.synthetic:
        build_cache_synthetic(args.n or 12)
    else:
        build_cache_from_luna()
