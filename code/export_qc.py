"""
把 LIDC 真值 mask 导出成可在 3D Slicer 里叠加查看的 .nii.gz，用于「视觉质控」。

为什么需要它：lidc_gt.py 的结果存在 cache/slices_gt/*.npz（程序用），
3D Slicer 打不开 npz。本脚本把那 5 层 mask 放回完整的 CT 体数据坐标系，
存成 .nii.gz（几何信息直接抄同例 .mhd），在 Slicer 里叠加到 CT 上就不会错位。

用法（在 sam3_eval 目录下）：
    python export_qc.py                  # 导出 samples_100.csv 前 15 例（够质控）
    python export_qc.py --limit 30       # 想多看点就 30
    python export_qc.py --mode union     # 导出「任一读者勾到」的并集（默认 consensus 共识）
    python export_qc.py --selfcheck      # 合成数据自检，不碰真实数据

前置：已跑 prepare_data.py 和 lidc_gt.py（cache/slices_gt/ 里有 npz）。
输出：results/qc_masks/<case_id>_gt.nii.gz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

_MODE_KEY = {"consensus": "masks", "union": "masks_union", "inter": "masks_inter"}


def _load_gt(gt_npz, mode):
    with np.load(gt_npz) as d:
        key = _MODE_KEY[mode]
        if key not in d.files:
            raise KeyError(f"{gt_npz} 里没有 {key}；请用当前版 lidc_gt.py 重跑")
        return d[key].astype(np.uint8), int(d["center_local"])


def export_case(case_id, mhd_path, gt_npz, out_dir, mode="consensus"):
    """导出单例 QC mask，返回 (输出路径, mask 体素数)。"""
    import SimpleITK as sitk

    img = sitk.ReadImage(str(mhd_path))
    W, H, Z = img.GetSize()
    masks, center_local = _load_gt(gt_npz, mode)
    n = masks.shape[0]
    if masks.shape[1:] != (H, W):
        raise ValueError(f"{case_id}: mask 尺寸 {masks.shape[1:]} 与 CT {(H, W)} 不一致")

    vol = np.zeros((Z, H, W), dtype=np.uint8)      # SimpleITK 数组轴序 (z, y, x)
    lo = center_local - n // 2
    for i in range(n):
        z = lo + i
        if 0 <= z < Z:
            vol[z] = masks[i]

    out = sitk.GetImageFromArray(vol)
    out.CopyInformation(img)                        # origin / spacing / direction 与 CT 完全一致
    out = sitk.Cast(out, sitk.sitkUInt8)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{case_id}_gt.nii.gz"
    sitk.WriteImage(out, str(out_path))
    return out_path, int(vol.sum())


def run(limit=15, mode="consensus"):
    samples_p = C.RESULTS_DIR / "samples_100.csv"
    if not samples_p.exists():
        raise FileNotFoundError("找不到 results/samples_100.csv，先跑 prepare_data.py")
    samples = pd.read_csv(samples_p, encoding="utf-8-sig")
    if limit:
        samples = samples.head(int(limit))

    import prepare_data as P
    out_dir = C.RESULTS_DIR / "qc_masks"
    done, skipped = [], []
    for _, row in samples.iterrows():
        cid = str(row["case_id"])
        gt_npz = C.GT_CACHE_DIR / f"{cid}.npz"
        if not gt_npz.exists():
            skipped.append((cid, "no_gt"))
            continue
        mhd = Path(str(row.get("mhd", ""))) if "mhd" in samples.columns else Path("")
        if not str(mhd) or not mhd.exists():
            found = P.find_mhd(str(row.get("seriesuid", cid))) if "seriesuid" in samples.columns else None
            mhd = Path(found) if found else Path("")
        if not str(mhd) or not mhd.exists():
            skipped.append((cid, "no_mhd"))
            continue
        try:
            p, nvox = export_case(cid, mhd, gt_npz, out_dir, mode=mode)
            done.append((cid, p.name, nvox))
        except Exception as e:  # noqa: BLE001
            skipped.append((cid, f"error:{type(e).__name__}:{str(e)[:60]}"))

    print(f"[done] 导出 {len(done)} 例 QC mask -> {out_dir}")
    for cid, name, nvox in done[:5]:
        print(f"       {name}  (mask 体素 {nvox})")
    if len(done) > 5:
        print(f"       ... 其余 {len(done) - 5} 例略")
    if skipped:
        print(f"[warn] 跳过 {len(skipped)} 例：{skipped[:5]}")
    return done, skipped


def selfcheck():
    """合成 mhd + 合成 gt npz，验证导出后位置/几何正确。"""
    import tempfile

    import SimpleITK as sitk

    rng = np.random.default_rng(0)
    W, H, Z = 40, 36, 20
    arr = (rng.random((Z, H, W)) * 1000).astype(np.float32)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((0.7, 0.7, 2.5))
    img.SetOrigin((-14.0, -12.0, -25.0))

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        mhd = td / "caseX.mhd"
        sitk.WriteImage(img, str(mhd))

        masks = np.zeros((5, H, W), dtype=np.uint8)
        for i in range(5):
            yy, xx = np.mgrid[0:H, 0:W]
            masks[i] = ((xx - 20) ** 2 + (yy - 18) ** 2 <= 16).astype(np.uint8)
        center_local = 2                       # 5 层应落在 z = 0..4（lo = 2 - 2 = 0）
        gt = td / "caseX.npz"
        np.savez_compressed(gt, masks=masks, masks_union=masks, masks_inter=masks,
                            center_local=center_local)

        out_path, nvox = export_case("caseX", mhd, gt, td / "qc", mode="consensus")
        back = sitk.ReadImage(str(out_path))
        assert back.GetSize() == (W, H, Z), back.GetSize()
        assert np.allclose(back.GetSpacing(), (0.7, 0.7, 2.5)), back.GetSpacing()
        assert np.allclose(back.GetOrigin(), (-14.0, -12.0, -25.0)), back.GetOrigin()
        vol = sitk.GetArrayFromImage(back)
        assert vol.sum() == nvox == masks.sum()
        assert np.array_equal(vol[0:5], masks) and vol[5:].sum() == 0
        print(f"[selfcheck] 输出 {out_path.name}: size={back.GetSize()} 体素={nvox} 层位=z0..z4")
        print("[PASS] export_qc 自检通过")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--mode", choices=list(_MODE_KEY), default="consensus")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
    else:
        run(limit=a.limit, mode=a.mode)
