"""
LNDb 外部验证数据准备：把 LNDb（Zenodo 8348419 v4）转成与主实验同结构的 5 层切片缓存。

输入（自己下载解压后的目录，例如 lndb/）：
  lndb/**/LNDb-XXXX.mhd (+ .raw)              CT 图像（data*.rar / testdata*.rar 解压）
  lndb/**/LNDb-XXXX_radR.mhd (+ .raw)         每位放射科医师的结节 mask（masks.rar 解压；
                                              像素值 = FindingID，不是 0/1）
  lndb/testNodules.csv / trainNodules.csv     标注表（RadID, FindingID, x, y, z, Nodule, Volume, Text）
  可选：lndb/testCTs.csv 等列出要做的 CT

输出（默认 ./external/lndb/）：
  cache/{case_id}.npz     images(5,H,W) uint8 肺窗 + masks/masks_union/masks_inter/votes 等
  samples_lndb.csv        每例一行（case_id, seriesuid, diameter_mm, n_slices, n_readers, ...）

用法：
  python prepare_lndb_external.py --lndb-dir /root/lndb --csv testNodules.csv
  python prepare_lndb_external.py --lndb-dir /root/lndb --csv testNodules.csv,trainNodules.csv \
      --min-readers 1 --out-dir external/lndb_all
  python prepare_lndb_external.py --lndb-dir ./lndb_fake --csv testNodules.csv --out-dir ./out   # 小数据试跑

说明：
  · 参考标准规则与主实验一致：voxel 被 ≥2 位读者勾到为 consensus；union = ≥1；inter = 全部读者。
    若某扫描只有 1 位读者（LNDb 训练集允许），consensus 退化为该读者本人（n_readers=1）。
  · 每例只取一个结节（默认取 reader 数达标、由读者 mask 体积最大的簇），与主实验"每例最大结节"一致。
  · 默认 --min-readers 2：只用 ≥2 位读者共同标注的结节 → 对应 LNDb 58 例官方 test set 的多读者条件；
    做全 294 例次要分析时可设 --min-readers 1。
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

WINDOW_CENTER = -600
WINDOW_WIDTH = 1500
SLICE_CONTEXT = 2


def ct_window(arr_hu, center=WINDOW_CENTER, width=WINDOW_WIDTH):
    lo, hi = center - width / 2.0, center + width / 2.0
    out = (np.clip(arr_hu, lo, hi) - lo) / (hi - lo) * 255.0
    return out.astype(np.uint8)


def _col(df, *cands):
    lower = {str(c).strip().lower(): c for c in df.columns}
    for n in cands:
        if n.lower() in lower:
            return lower[n.lower()]
    raise ValueError(f"标注表缺列 {cands}；实际列: {list(df.columns)}")


def _norm_num(v):
    m = re.search(r"(\d+)", str(v))
    return int(m.group(1)) if m else None


def masks_from_votes(votes, n_readers, vote=2):
    need = min(int(vote), int(n_readers)) if n_readers >= 2 else 1
    consensus = votes >= need
    union = votes >= 1
    inter = votes >= int(n_readers) if n_readers > 0 else votes >= 1
    return consensus, union, inter


def interreader_dice(reader_masks):
    def dice(a, b):
        den = a.sum() + b.sum()
        return 1.0 if den == 0 else float(2 * (a & b).sum() / den)
    k = len(reader_masks)
    if k < 2:
        return float("nan")
    ds = [dice(reader_masks[i], reader_masks[j]) for i in range(k) for j in range(i + 1, k)]
    return float(np.mean(ds))


def scan_files(root):
    ct_map, mask_map = {}, {}
    for p in Path(root).rglob("*.mhd"):
        m = re.search(r"LNDb[-_]?(\d+)[_-]rad(\d+)", p.stem, re.I)
        if m:
            mask_map[(int(m.group(1)), int(m.group(2)))] = p
            continue
        m = re.search(r"LNDb[-_]?(\d+)", p.stem, re.I)
        if m:
            ct_map[int(m.group(1))] = p
    return ct_map, mask_map


def load_annotations(csv_paths):
    dfs = []
    for cp in csv_paths:
        d = pd.read_csv(cp, encoding="utf-8-sig")
        c_case = _col(d, "LNDbID", "LNDb", "CT")
        c_rad = _col(d, "RadID", "reader", "radiologist")
        c_fid = _col(d, "FindingID", "finding", "noduleid")
        c_x, c_y, c_z = _col(d, "x", "coordX"), _col(d, "y", "coordY"), _col(d, "z", "coordZ")
        c_nod = _col(d, "Nodule", "is_nodule")
        c_vol = _col(d, "Volume", "volume_mm3")
        try:
            c_txt = _col(d, "Text", "Texture", "text")
        except ValueError:
            c_txt = None
        d = d.rename(columns={c_case: "LNDbID", c_rad: "RadID", c_fid: "FindingID",
                              c_x: "x", c_y: "y", c_z: "z", c_nod: "Nodule", c_vol: "Volume",
                              **({c_txt: "Text"} if c_txt else {})})
        if "Text" not in d.columns:
            d["Text"] = np.nan
        d["case_num"] = d["LNDbID"].map(_norm_num)
        dfs.append(d[["case_num", "RadID", "FindingID", "x", "y", "z", "Nodule", "Volume", "Text", "LNDbID"]])
    out = pd.concat(dfs, ignore_index=True)
    out = out[out["case_num"].notna()].copy()
    out["case_num"] = out["case_num"].astype(int)
    return out


def _cluster_nodules(instances):
    """把不同读者的结节实例按物理距离贪心聚簇（每个读者每簇最多 1 个）。"""
    clusters = []
    for nod in sorted(instances, key=lambda d: -d["volume"]):
        c = np.asarray(nod["center"], dtype=float)
        best = None
        for cl in clusters:
            if nod["rad"] in cl["rads"]:
                continue
            tol = max(6.0, 0.6 * max(nod["diameter"], cl["diameter"]))
            dist = float(np.linalg.norm(c - cl["center"]))
            if dist <= tol and (best is None or dist < best[0]):
                best = (dist, cl)
        if best is None:
            clusters.append(dict(members=[nod], rads={nod["rad"]}, center=c.copy(),
                                 diameter=float(nod["diameter"])))
        else:
            cl = best[1]
            cl["members"].append(nod)
            cl["rads"].add(nod["rad"])
            cl["center"] = np.mean([m["center"] for m in cl["members"]], axis=0)
            cl["diameter"] = float(np.mean([m["diameter"] for m in cl["members"]]))
    return clusters


def process_case(cid, rows, ct_path, mask_paths, out_dir, min_readers=2):
    row0 = rows.iloc[0]
    ctx = sitk.ImageFileReader()
    ctx.SetFileName(str(ct_path))
    ctx.ReadImageInformation()
    ct_spacing = tuple(float(v) for v in ctx.GetSpacing())        # (sx,sy,sz)
    ct_size = tuple(int(v) for v in ctx.GetSize())                 # (W,H,D)
    W, H, D = ct_size

    mask_arrays = {}
    for rad in sorted(rows["RadID"].dropna().unique()):
        mp = mask_paths.get((cid, int(rad)))
        if mp is None:
            continue
        mimg = sitk.ReadImage(str(mp))
        marr = sitk.GetArrayFromImage(mimg)                        # (Z,H,W)
        if marr.shape != (D, H, W):
            return dict(status=f"mask_shape_mismatch:rad{int(rad)}:{marr.shape}vs{(D,H,W)}")
        mask_arrays[int(rad)] = marr

    if not mask_arrays:
        return dict(status="no_mask_file")

    vox_mm3 = float(ct_spacing[0] * ct_spacing[1] * ct_spacing[2])
    instances = []
    for rad, marr in mask_arrays.items():
        rr = rows[rows["RadID"].astype(float) == float(rad)]
        for fid, g in rr.groupby(rr["FindingID"].map(lambda v: int(float(v)))):
            if int(float(g["Nodule"].iloc[0])) != 1:
                continue
            lab = (marr == int(fid))
            vox = int(lab.sum())
            if vox <= 0:
                continue
            vol = vox * vox_mm3
            instances.append(dict(
                rad=int(rad), finding=int(fid),
                center=np.array([float(g["x"].iloc[0]), float(g["y"].iloc[0]), float(g["z"].iloc[0])]),
                voxels=vox, volume=vol, diameter=float((6.0 * vol / np.pi) ** (1.0 / 3.0)),
                texture=g["Text"].iloc[0] if "Text" in g.columns else np.nan,
            ))
    if not instances:
        return dict(status="no_nodule_mask_voxels")

    clusters = _cluster_nodules(instances)
    n_multi = sum(1 for c in clusters if len(c["rads"]) >= 2)
    eligible = [c for c in clusters if len(c["rads"]) >= min_readers]
    if not eligible:
        return dict(status=f"no_cluster_with_ge{min_readers}_readers(n_clusters={len(clusters)})", n_multi=n_multi)
    chosen = max(eligible, key=lambda c: sum(m["volume"] for m in c["members"]))

    # 中心世界坐标 → CT 体素索引（SimpleITK 返回 (col=x, row=y, slice=z)）
    ct_img = sitk.ReadImage(str(ct_path))
    arr = sitk.GetArrayFromImage(ct_img)                           # (Z,H,W) HU
    if arr.shape != (D, H, W):
        return dict(status=f"ct_shape_mismatch:{arr.shape}")
    cx, cy, cz = [float(v) for v in chosen["center"]]
    ix, iy, iz = [int(round(float(v))) for v in ct_img.TransformPhysicalPointToIndex((cx, cy, cz))]
    iz = int(np.clip(iz, 0, D - 1))

    lo = max(0, iz - SLICE_CONTEXT)
    hi = min(D, iz + SLICE_CONTEXT + 1)
    n_slices = hi - lo
    center_local = iz - lo

    votes = np.zeros((n_slices, H, W), dtype=np.uint8)
    reader_masks = []
    tex = []
    for mem in chosen["members"]:
        lab = (mask_arrays[mem["rad"]][lo:hi] == int(mem["finding"]))
        reader_masks.append(lab)
        votes += lab.astype(np.uint8)
        try:
            t = float(mem["texture"])
            if t >= 1:
                tex.append(int(round(t)))
        except (TypeError, ValueError):
            pass
    n_readers = len(reader_masks)
    consensus, union, inter = masks_from_votes(votes, n_readers, vote=2)
    if not consensus.any():
        return dict(status="empty_consensus_mask")

    vol_cons = float(consensus.sum()) * vox_mm3
    diameter_mm = float((6.0 * vol_cons / np.pi) ** (1.0 / 3.0))
    tex_mode = int(pd.Series(tex).mode().iloc[0]) if tex else -1

    case_id = Path(ct_path).stem
    cache_dir = Path(out_dir) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{case_id}.npz"
    np.savez_compressed(
        cache_path,
        images=ct_window(arr[lo:hi]),
        masks=consensus.astype(np.uint8),
        masks_union=union.astype(np.uint8),
        masks_inter=inter.astype(np.uint8),
        votes=votes,
        spacing=np.array([ct_spacing[2], ct_spacing[1], ct_spacing[0]], dtype=np.float32),  # (sz,sy,sx)
        center_local=np.int16(center_local),
        diameter_mm=np.float32(diameter_mm),
        seriesuid=case_id,
        case_id=case_id,
        n_readers=np.int16(n_readers),
        interreader_dice=np.float32(interreader_dice(reader_masks)),
        texture_mode=np.int16(tex_mode),
    )
    return dict(
        status="ok", case_id=case_id, seriesuid=case_id, diameter_mm=round(diameter_mm, 2),
        n_slices=n_slices, center_slice=iz, center_local=center_local, n_readers=n_readers,
        interreader_dice=round(interreader_dice(reader_masks), 4), texture_mode=tex_mode,
        n_clusters=len(clusters), n_multi_reader_clusters=n_multi,
        mhd=str(ct_path), cache=str(cache_path),
    )


def run(lndb_dir, csv_paths, out_dir, min_readers=2, max_cases=None, only_ids=None):
    lndb_dir = Path(lndb_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ct_map, mask_map = scan_files(lndb_dir)
    print(f"[info] 扫描到 CT {len(ct_map)} 例；mask 文件 {len(mask_map)} 个；标注表 {len(csv_paths)} 个")
    ann = load_annotations(csv_paths)
    print(f"[info] 标注表共 {len(ann)} 行，涉及 CT {ann.case_num.nunique()} 例；"
          f"Nodule=1 行 {int((ann.Nodule.astype(float)==1).sum())}")
    if only_ids:
        ann = ann[ann["case_num"].isin(only_ids)]
    case_ids = sorted(ann["case_num"].unique())
    rows_out = []
    for cid in case_ids:
        if max_cases and len(rows_out) >= max_cases:
            break
        sub = ann[ann["case_num"] == cid]
        ct_path = ct_map.get(cid)
        if ct_path is None:
            rows_out.append(dict(status="no_ct_file", raw_id=cid))
            print(f"[skip] CT {cid:04d}: 找不到 LNDb 图像 (.mhd)")
            continue
        try:
            r = process_case(cid, sub, ct_path, mask_map, out_dir, min_readers=min_readers)
        except Exception as e:  # noqa: BLE001
            r = dict(status=f"error:{type(e).__name__}:{str(e)[:100]}")
        r["raw_id"] = cid
        rows_out.append(r)
        print(f"[{r['status']}] LNDb-{cid:04d} " + (
            f"readers={r.get('n_readers')} dice={r.get('diameter_mm')}mm slices={r.get('n_slices')}"
            if r["status"] == "ok" else ""))

    out = pd.DataFrame(rows_out)
    csv_out = out_dir / "samples_lndb.csv"
    out.to_csv(csv_out, index=False, encoding="utf-8-sig")
    ok = out[out.status == "ok"] if "status" in out.columns else out.iloc[0:0]
    print(f"[done] 成功 {len(ok)}/{len(out)} 例 -> {csv_out}")
    if len(ok):
        print(f"        读者数中位={ok.n_readers.median():.0f}；读者间 Dice 均值={pd.to_numeric(ok.interreader_dice, errors='coerce').mean():.3f}；"
              f"直径中位={ok.diameter_mm.median():.1f} mm")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lndb-dir", required=True)
    ap.add_argument("--csv", default=None, help="标注 CSV（可逗号分隔多个）；默认自动找 testNodules.csv")
    ap.add_argument("--out-dir", default="external/lndb")
    ap.add_argument("--min-readers", type=int, default=2)
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--ids", default=None, help="只做这些 LNDb 编号，逗号分隔，如 1,2,3")
    a = ap.parse_args()
    lndb_dir = Path(a.lndb_dir)
    if a.csv:
        csvs = [Path(x.strip()) for x in a.csv.split(",") if x.strip()]
        csvs = [p if p.is_absolute() else lndb_dir / p for p in csvs]
    else:
        cand = [lndb_dir / "testNodules.csv", lndb_dir / "trainNodules.csv"]
        csvs = [p for p in cand if p.exists()][:1]
        if not csvs:
            raise SystemExit("找不到 testNodules.csv/trainNodules.csv，请用 --csv 指定")
    only = [int(x) for x in a.ids.split(",")] if a.ids else None
    run(lndb_dir, csvs, a.out_dir, min_readers=a.min_readers, max_cases=a.max_cases, only_ids=only)


if __name__ == "__main__":
    main()
