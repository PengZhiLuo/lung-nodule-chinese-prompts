"""
把 LIDC-IDRI 放射科医师 XML 轮廓 变成 与 LUNA16 切片缓存对齐的 真值 mask。
（替代 prepare_data.py 里的球形近似 —— 写入 cache/slices_gt/，不改动原缓存）

数据准备（一次性）：
  1) TCIA 上的 LIDC-XML-only.zip（8.6 MB）解压到 data/lidc_xml/   （里面是 1018 个 xml）
  2) data/luna16/ 下已有 annotations.csv 和 subset 的 *.mhd / *.raw
  3) 已经跑过 prepare_data.py（生成 cache/slices/*.npz 与 results/samples_100.csv）
  4) pip install pillow scipy（本机 venv 已有）

用法：
  python lidc_gt.py --selfcheck     # 合成 XML 自检，不需要真实数据
  python lidc_gt.py                 # 处理 samples_100.csv 的全部病例
  python lidc_gt.py --limit 5       # 先试 5 例
  python lidc_gt.py --vote 3        # 改共识规则（默认 >=2 位读者）

输出：
  cache/slices_gt/{case_id}.npz     与 cache/slices 同结构；masks 换成 LIDC 共识真值
                                    （另有 masks_union / masks_inter / votes / texture_mode）
  results/lidc_gt_manifest.csv      每例：读者数、读者间 Dice、纹理评分、匹配距离、状态

坐标要点：LUNA16 的 .mhd 未重采样（保留原始 spacing，如 0.66x0.66x0.625），
XML 的 xCoord/yCoord 是 DICOM 像素列/行，按 imageZposition 对齐 z 后可直接套用。
"""
import argparse
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import metrics as M


# ────────────────────────────────────────────────────────────────
# XML 解析
# ────────────────────────────────────────────────────────────────
def _local(tag):
    return tag.split("}")[-1]


def build_xml_index(xml_dir):
    """扫描 XML 目录，返回 {series_uid: path}。用正则在文件头里找 SeriesInstanceUid，很快。"""
    idx = {}
    xml_dir = Path(xml_dir)
    if not xml_dir.exists():
        return idx
    for p in sorted(xml_dir.rglob("*.xml")):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        m = re.search(r"<(?:\w+:)?SeriesInstanceUid>\s*([^<\s]+)", txt)
        if m:
            idx[m.group(1)] = p
    return idx


def parse_xml(path):
    """返回 (series_uid, [session, ...])。
    session = dict(radiologist_id, nodules=[dict(nodule_id, texture, rois=[dict(z, inclusion, pts)])])
    """
    root = ET.parse(str(path)).getroot()
    series_uid = None
    sessions = []
    for el in root.iter():
        lt = _local(el.tag)
        if lt == "SeriesInstanceUid" and series_uid is None and el.text and el.text.strip():
            series_uid = el.text.strip()
        elif lt == "readingSession":
            sessions.append(_parse_session(el))
    return series_uid, sessions


def _parse_session(node):
    out = dict(radiologist_id=None, nodules=[])
    for ch in node:
        lt = _local(ch.tag)
        if lt == "servicingRadiologistID" and ch.text:
            out["radiologist_id"] = ch.text.strip()
    for nd in node:
        if _local(nd.tag) not in ("unblindedReadNodule", "blindedReadNodule"):
            continue
        nod = dict(nodule_id=None, texture=None, rois=[])
        for ch in nd:
            lt = _local(ch.tag)
            if lt == "noduleID" and ch.text:
                nod["nodule_id"] = ch.text.strip()
            elif lt == "characteristics":
                for cc in ch:
                    if _local(cc.tag) == "texture" and cc.text:
                        try:
                            nod["texture"] = int(float(cc.text))
                        except ValueError:
                            pass
            elif lt == "roi":
                roi = _parse_roi(ch)
                if roi is not None:
                    nod["rois"].append(roi)
        if nod["rois"]:
            out["nodules"].append(nod)
    return out


def _parse_roi(node):
    z, inclusion, pts = None, True, []
    for ch in node:
        lt = _local(ch.tag)
        if lt == "imageZposition" and ch.text:
            try:
                z = float(ch.text)
            except ValueError:
                pass
        elif lt == "inclusion" and ch.text:
            inclusion = ch.text.strip().upper() == "TRUE"
        elif lt == "edgeMap":
            x = y = None
            for e in ch:
                le = _local(e.tag)
                if le == "xCoord" and e.text:
                    x = float(e.text)
                elif le == "yCoord" and e.text:
                    y = float(e.text)
            if x is not None and y is not None:
                pts.append((x, y))
    if z is None or len(pts) < 3:
        return None
    return dict(z=z, inclusion=inclusion, pts=pts)


# ────────────────────────────────────────────────────────────────
# 轮廓 → mask、匹配
# ────────────────────────────────────────────────────────────────
def _rasterize(pts, H, W):
    """像素多边形填充（带填洞）。pts 为 (x=列, y=行)。"""
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_fill_holes

    img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(img).polygon([(float(x), float(y)) for x, y in pts], fill=1)
    m = np.asarray(img, dtype=bool)
    if m.any():
        m = binary_fill_holes(m)
    return m


def _nodule_centroid(nod):
    xs, ys, zs = [], [], []
    for roi in nod["rois"]:
        for x, y in roi["pts"]:
            xs.append(x)
            ys.append(y)
        zs.append(roi["z"])
    return float(np.mean(xs)), float(np.mean(ys)), float(np.mean(zs))


def _match_nodule(session, cx, cy, cz, spacing_xyz):
    """在一位读者的所有结节里找离 (cx,cy,cz) 最近的一个（物理距离 mm）。"""
    sx, sy, sz = spacing_xyz
    best = None
    for nod in session["nodules"]:
        nx, ny, nz = _nodule_centroid(nod)
        d = float(np.sqrt(((nx - cx) * sx) ** 2 + ((ny - cy) * sy) ** 2 + ((nz - cz) * sz) ** 2))
        if best is None or d < best[0]:
            best = (d, nod)
    return best


def build_gt(sessions, center_px, slice_zs, spacing_xyz, H, W, diameter_mm, tol_mm=None):
    """对 5 张切片构建各位读者的 mask。

    返回 dict(votes, reader_masks, textures, dists)
      votes      (n,H,W) uint8  被几位读者勾到的计数（仅含匹配上的读者）
      textures   [int|None]     每位匹配上读者的 texture 评分（1=磨玻璃 3=混合 5=实性）
      dists      [float]        每位读者结节质心与 LUNA16 标注中心的距离 (mm)
    """
    tol_mm = tol_mm if tol_mm is not None else max(6.0, 0.6 * diameter_mm)
    sx, sy, sz = spacing_xyz
    tol_z = 0.5 * sz + 0.05
    n = len(slice_zs)
    votes = np.zeros((n, H, W), dtype=np.uint8)
    reader_masks, textures, dists = [], [], []

    for s in sessions:
        b = _match_nodule(s, center_px[0], center_px[1], float(np.mean(slice_zs)), spacing_xyz)
        if b is None:
            continue
        d, nod = b
        if d > tol_mm:
            continue
        rd = np.zeros((n, H, W), dtype=bool)
        for i, z in enumerate(slice_zs):
            for roi in nod["rois"]:
                if roi["inclusion"] and abs(roi["z"] - z) <= tol_z:
                    rd[i] |= _rasterize(roi["pts"], H, W)
        if not rd.any():
            continue
        reader_masks.append(rd)
        votes += rd.astype(np.uint8)
        textures.append(nod["texture"])
        dists.append(d)

    return dict(votes=votes, reader_masks=reader_masks, textures=textures, dists=dists)


def masks_from_votes(votes, n_readers, vote=2):
    """共识/并集/交集 mask。默认：至少 vote(=2) 位读者勾到。"""
    if n_readers <= 0:
        z = np.zeros(votes.shape, dtype=bool)
        return z, z, z
    need = min(int(vote), int(n_readers)) if n_readers >= 2 else 1
    consensus = votes >= need
    union = votes >= 1
    inter = votes >= int(n_readers)
    return consensus, union, inter


def interreader_dice(reader_masks):
    """读者两两 Dice 的均值（n_readers<2 返回 nan）。"""
    k = len(reader_masks)
    if k < 2:
        return float("nan")
    ds = []
    for i in range(k):
        for j in range(i + 1, k):
            ds.append(M.dice(reader_masks[i], reader_masks[j]))
    return float(np.mean(ds))


# ────────────────────────────────────────────────────────────────
# 几何（只读 header，不读像素）
# ────────────────────────────────────────────────────────────────
def _read_header(mhd_path):
    import SimpleITK as sitk

    r = sitk.ImageFileReader()
    r.SetFileName(str(mhd_path))
    r.ReadImageInformation()
    size = tuple(int(v) for v in r.GetSize())          # (W,H,D)
    spacing = tuple(float(v) for v in r.GetSpacing())  # (sx,sy,sz)
    origin = tuple(float(v) for v in r.GetOrigin())
    try:
        direction = np.array(r.GetDirection(), dtype=float).reshape(3, 3)
    except Exception:
        direction = np.eye(3)
    return r, size, spacing, origin, direction


def _slice_z(header, origin, spacing, idx):
    r = header
    try:
        return float(r.TransformIndexToPhysicalPoint((0, 0, int(idx)))[2])
    except Exception:
        return float(origin[2] + idx * spacing[2])


def _world_to_index(header, origin, spacing, direction, world):
    try:
        return [int(round(v)) for v in header.TransformPhysicalPointToIndex(tuple(float(x) for x in world))]
    except Exception:
        pass
    diff = np.asarray(world, dtype=float) - np.asarray(origin, dtype=float)
    vec = np.linalg.solve(direction, diff)
    idx = vec / np.asarray(spacing, dtype=float)
    return [int(round(v)) for v in idx]


# ────────────────────────────────────────────────────────────────
# 单病例处理
# ────────────────────────────────────────────────────────────────
def process_case(case_id, seriesuid, mhd_path, xml_path, cache_path, center_slice, diameter_mm,
                 center_world_xyz=None, vote=2):
    with np.load(cache_path) as _cache:
        base = {k: _cache[k] for k in _cache.files}
    n_slices, H, W = base["masks"].shape
    center_local = int(base["center_local"])
    lo = int(center_slice) - center_local

    header, size, spacing, origin, direction = _read_header(mhd_path)
    if size[0] != W or size[1] != H:
        return dict(status=f"shape_mismatch:{size[0]}x{size[1]}vs{W}x{H}")

    _, sessions = parse_xml(xml_path)
    slice_zs = [_slice_z(header, origin, spacing, lo + i) for i in range(n_slices)]

    # LUNA16 结节中心（世界坐标，来自 samples_100.csv）→ 像素 (列 x, 行 y)
    if center_world_xyz is not None:
        ix, iy, _ = _world_to_index(header, origin, spacing, direction, center_world_xyz)
        cx_px, cy_px = float(ix), float(iy)
    else:
        cx_px, cy_px = W / 2.0, H / 2.0

    spacing_xyz = spacing
    out = build_gt(sessions, (cx_px, cy_px), slice_zs, spacing_xyz, H, W, diameter_mm)
    n_readers = len(out["reader_masks"])
    consensus, union, inter = masks_from_votes(out["votes"], n_readers, vote=vote)
    ird = interreader_dice(out["reader_masks"])
    tex = [t for t in out["textures"] if t is not None]
    tex_mode = int(pd.Series(tex).mode().iloc[0]) if tex else -1

    base["masks"] = consensus.astype(np.uint8)
    base["masks_union"] = union.astype(np.uint8)
    base["masks_inter"] = inter.astype(np.uint8)
    base["votes"] = out["votes"]
    base["texture_mode"] = np.int16(tex_mode)
    base["n_readers"] = np.int16(n_readers)
    base["interreader_dice"] = np.float32(ird)

    out_npz = Path(C.GT_CACHE_DIR) / f"{case_id}.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **base)

    return dict(
        status="ok", n_readers=n_readers, interreader_dice=ird,
        texture_votes=";".join("" if t is None else str(t) for t in out["textures"]),
        texture_mode=tex_mode,
        gt_voxels=int(consensus.sum()), union_voxels=int(union.sum()),
        mean_match_dist_mm=float(np.mean(out["dists"])) if out["dists"] else float("nan"),
    )


# ────────────────────────────────────────────────────────────────
# 批量
# ────────────────────────────────────────────────────────────────
def run(limit=None, xml_dir=None, vote=2):
    import prepare_data as P

    xml_dir = Path(xml_dir or C.LIDC_XML_DIR)
    samples = pd.read_csv(C.RESULTS_DIR / "samples_100.csv")
    if limit:
        samples = samples.head(limit)
    idx = build_xml_index(xml_dir)
    print(f"[info] XML 索引 {len(idx)} 个 series；待处理 {len(samples)} 例")
    if not idx:
        print(f"[warn] {xml_dir} 里没找到 XML。请把 LIDC-XML-only.zip 解压到这里。")

    rows = []
    for _, row in samples.iterrows():
        cid = str(row.case_id)
        uid = str(row.seriesuid)
        cache_p = C.CACHE_DIR / f"{cid}.npz"
        if not cache_p.exists():
            rows.append(dict(case_id=cid, seriesuid=uid, status="no_cache"))
            continue
        xmlp = idx.get(uid)
        if xmlp is None:
            rows.append(dict(case_id=cid, seriesuid=uid, status="no_xml"))
            continue
        mhd = Path(str(row.get("mhd", "")))
        if not mhd.exists():
            mhd = P.find_mhd(uid) or Path("")
        if not str(mhd) or not mhd.exists():
            rows.append(dict(case_id=cid, seriesuid=uid, status="no_mhd"))
            continue
        try:
            cw = None
            if {"center_world_x", "center_world_y", "center_world_z"} <= set(samples.columns):
                cw = (float(row.center_world_x), float(row.center_world_y), float(row.center_world_z))
            r = process_case(cid, uid, mhd, xmlp, cache_p,
                             int(row.center_slice), float(row.diameter_mm),
                             center_world_xyz=cw, vote=vote)
        except Exception as e:  # noqa: BLE001
            r = dict(status=f"error:{type(e).__name__}:{str(e)[:80]}")
        r.update(case_id=cid, seriesuid=uid, diameter_mm=float(row.diameter_mm))
        rows.append(r)

    man = pd.DataFrame(rows)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = C.RESULTS_DIR / "lidc_gt_manifest.csv"
    man.to_csv(out_csv, index=False, encoding="utf-8-sig")
    ok = man[man.status == "ok"] if "status" in man.columns else man.iloc[0:0]
    print(f"[done] {len(ok)}/{len(man)} 例生成 LIDC 真值 -> {out_csv}")
    if len(ok):
        print(f"        读者数中位 = {ok.n_readers.median():.0f}；"
              f"读者间 Dice 均值 = {pd.to_numeric(ok.interreader_dice, errors='coerce').mean():.3f}；"
              f"纹理可判读 = {(ok.texture_mode >= 1).mean()*100:.1f}%")
    return man


# ────────────────────────────────────────────────────────────────
# 自检（合成 mhd + XML）
# ────────────────────────────────────────────────────────────────
def selfcheck():
    import SimpleITK as sitk

    print("[selfcheck] 构造合成 mhd + LIDC XML …")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        D, H, W = 12, 64, 64
        vol = np.zeros((D, H, W), dtype=np.int16)
        img = sitk.GetImageFromArray(vol)
        img.SetSpacing((0.7, 0.7, 1.0))
        img.SetOrigin((-10.0, -12.0, -50.0))
        mhd = td / "SYN001.mhd"
        sitk.WriteImage(img, str(mhd))

        k, cx, cy = 6, 30, 32
        world = img.TransformIndexToPhysicalPoint((cx, cy, k))  # (x,y,z) mm

        # 两个读者，各自画一个半径不同的圆（质心相同）
        def circle(r, n=24):
            return [(cx + r * np.cos(2 * np.pi * t / n), cy + r * np.sin(2 * np.pi * t / n)) for t in range(n)]

        rois_xml = []
        for rad, r in (("1", 6.0), ("2", 5.0)):
            roi_str = []
            for j in (k - 1, k, k + 1):
                z = img.TransformIndexToPhysicalPoint((0, 0, j))[2]
                pts = "".join(
                    f"<edgeMap><xCoord>{x:.2f}</xCoord><yCoord>{y:.2f}</yCoord></edgeMap>" for x, y in circle(r)
                )
                roi_str.append(
                    f"<roi><imageZposition>{z:.3f}</imageZposition><inclusion>TRUE</inclusion>{pts}</roi>"
                )
            rois_xml.append(
                f"<readingSession><servicingRadiologistID>{rad}</servicingRadiologistID>"
                f"<unblindedReadNodule><noduleID>Nodule_01</noduleID>"
                f"<characteristics><texture>3</texture></characteristics>"
                f"{''.join(roi_str)}</unblindedReadNodule></readingSession>"
            )
        xml = (
            f"<LidcReadMessage><ResponseHeader><SeriesInstanceUid>SYN001</SeriesInstanceUid></ResponseHeader>"
            f"{''.join(rois_xml)}</LidcReadMessage>"
        )
        xmlp = td / "SYN001.xml"
        xmlp.write_text(xml, encoding="utf-8")

        # 假缓存
        cache_p = td / "SYN001.npz"
        np.savez_compressed(
            cache_p, images=np.zeros((5, H, W), np.uint8), masks=np.zeros((5, H, W), np.uint8),
            spacing=np.array([1.0, 0.7, 0.7], np.float32), center_local=2,
            diameter_mm=8.0, seriesuid="SYN001",
        )

        idx = build_xml_index(td)
        assert "SYN001" in idx, "XML 索引失败"
        su, sessions = parse_xml(xmlp)
        assert su == "SYN001" and len(sessions) == 2, f"XML 解析异常: {su}, {len(sessions)}"
        assert sessions[0]["nodules"][0]["texture"] == 3

        header, size, spacing, origin, direction = _read_header(mhd)
        assert size == (W, H, D), size
        # 几何反算：世界坐标 → 体素
        ix = _world_to_index(header, origin, spacing, direction, world)
        assert tuple(ix) == (cx, cy, k), f"world->index 错: {ix}"
        zs = [_slice_z(header, origin, spacing, k + i - 2) for i in range(5)]
        assert abs(zs[2] - world[2]) < 1e-3, (zs, world)

        # 按真实路径跑一遍（用 process_case）
        import config as C2
        orig_gt = C2.GT_CACHE_DIR
        try:
            C2.GT_CACHE_DIR = td / "out"
            r = process_case("SYN001", "SYN001", mhd, xmlp, cache_p, center_slice=k,
                             diameter_mm=8.0,
                             center_world_xyz=(float(world[0]), float(world[1]), float(world[2])))
            assert r["status"] == "ok", r
            assert r["n_readers"] == 2, r
            with np.load(td / "out" / "SYN001.npz") as dd:
                m = dd["masks"]
            assert m.shape == (5, H, W)
            assert m[2].any(), "中心层 mask 为空"
            assert m[0].sum() == 0 and m[4].sum() == 0, "越界层不该有 mask"
            # 面积应接近 π r² (r≈5)
            area = int(m[2].sum())
            assert 50 < area < 100, f"中心层面积异常 {area}"
            assert 0.7 < r["interreader_dice"] < 1.0, r
            assert r["texture_mode"] == 3
            print(f"[ok] 中心层面积={area}px，读者间 Dice={r['interreader_dice']:.3f}，"
                  f"纹理={r['texture_mode']}，匹配距离={r['mean_match_dist_mm']:.2f}mm")
        finally:
            C2.GT_CACHE_DIR = orig_gt

    print("[PASS] lidc_gt selfcheck 通过")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--vote", type=int, default=2, help="共识所需最少读者数（默认 2）")
    ap.add_argument("--xml-dir", default=None)
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
    else:
        run(limit=a.limit, xml_dir=a.xml_dir, vote=a.vote)
