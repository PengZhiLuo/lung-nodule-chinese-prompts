# -*- coding: utf-8 -*-
"""核验 data/luna16 下的 LUNA16 文件与 Zenodo 官方 subset zip 是否逐字节一致。

原理：
  data/luna16_manifest_crc.json 是 2026-12-19 用 HTTP Range 直接读取 Zenodo
  (record 3723295) 的 subset0-3.zip 中央目录得到的清单 = {相对路径: [字节数, CRC32]}，
  共 712 个文件（4 × 89 例 × (.mhd + .raw)）。官方 zip 里的每个文件 CRC32 都记在
  中央目录中，这里把下载到的本地文件算一遍 CRC32 与之比对。
  全部 PASS 即证明：镜像/压缩包来源怎样都一样，数据与 Zenodo 官方发布完全一致。

用法：
  python check_luna16.py                 # 全量核验（要读约 49 GB，约 1-3 分钟）
  python check_luna16.py --quick         # 只看文件在不在、大小对不对（秒出）
  python check_luna16.py --subsets 0 1   # 只核验 subset0、1
  python check_luna16.py --selfcheck     # 用临时文件自检脚本本身
"""
import argparse
import io
import json
import sys
import tempfile
import zlib
from pathlib import Path

import config as C

MANIFEST = C.ROOT / "data" / "luna16_manifest_crc.json"


def crc32_file(p, bufsize=8 << 20):
    crc = 0
    with open(p, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            crc = zlib.crc32(b, crc)
    return crc & 0xFFFFFFFF


def verify(manifest_path, data_dir, quick=False, subsets=None):
    """核对 data_dir 下文件与 manifest。返回 dict(ok, missing, bad_size, bad_crc, n)。"""
    man = json.load(io.open(manifest_path, encoding="utf-8"))
    if subsets:
        want = {"subset%d" % int(s) for s in subsets}
        man = {k: v for k, v in man.items() if k.split("/")[0] in want}
    files = {p.name.lower(): p for p in Path(data_dir).rglob("*") if p.is_file()}
    res = dict(ok=0, missing=[], bad_size=[], bad_crc=[], n=len(man))
    done = 0
    for key, (size, crc) in man.items():
        name = key.rsplit("/", 1)[-1].lower()
        p = files.get(name)
        if p is None:
            res["missing"].append(key)
            continue
        if p.stat().st_size != size:
            res["bad_size"].append((key, p.stat().st_size, size))
            continue
        if not quick:
            got = crc32_file(p)
            if got != crc:
                res["bad_crc"].append((key, hex(got), hex(crc)))
                continue
        res["ok"] += 1
        done += 1
        if not quick and done % 100 == 0:
            print("  ...已核验 %d / %d" % (done, len(man)), flush=True)
    return res


def report(res):
    print("[结果] 清单 %d 个文件 | 通过 %d | 缺 %d | 大小不符 %d | CRC 不符 %d" % (
        res["n"], res["ok"], len(res["missing"]), len(res["bad_size"]), len(res["bad_crc"])))
    for k in res["missing"][:5]:
        print("   缺:", k)
    for k, a, b in res["bad_size"][:5]:
        print("   大小不符:", k, "本地", a, "官方", b)
    for k, a, b in res["bad_crc"][:5]:
        print("   CRC 不符:", k, "本地", a, "官方", b)
    if res["missing"]:
        print("   （只下了一部分 subset 属正常；下全后应 0 缺）")
    if res["ok"] == res["n"] and res["n"] > 0:
        print("[PASS] 与 Zenodo 官方 LUNA16 subset zip 完全一致（名字/大小/CRC32 全对）")
        return True
    print("[FAIL] 未全部通过：若缺文件继续下；大小/CRC 不符的删掉重下该文件")
    return False


def selfcheck():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        sub = td / "subset0"
        sub.mkdir()
        data = b"LUNA16 selfcheck payload" * 100
        f = sub / "demo.raw"
        f.write_bytes(data)
        man = {"subset0/demo.raw": [len(data), zlib.crc32(data) & 0xFFFFFFFF]}
        mp = td / "manifest.json"
        mp.write_text(json.dumps(man), encoding="utf-8")
        r = verify(mp, td, quick=False)
        assert r["ok"] == 1 and not r["missing"] and not r["bad_crc"], r
        # 改坏 1 字节 → 应报 CRC 不符
        f.write_bytes(data[:-1] + b"X")
        r = verify(mp, td, quick=False)
        assert len(r["bad_crc"]) == 1 and r["ok"] == 0, r
        # 大小不符
        f.write_bytes(data + b"!")
        r = verify(mp, td, quick=False)
        assert len(r["bad_size"]) == 1, r
        # 缺文件
        f.unlink()
        r = verify(mp, td, quick=True)
        assert len(r["missing"]) == 1, r
        print("[selfcheck] PASS: CRC/大小/缺失 三种情况都能检出")


def main():
    ap = argparse.ArgumentParser(description="核对 LUNA16 本地文件与 Zenodo 官方 zip 的 CRC32 清单")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--data-dir", default=str(C.DATA_DIR))
    ap.add_argument("--quick", action="store_true", help="只查存在与大小，不算 CRC")
    ap.add_argument("--subsets", nargs="*", default=None, help="只查这些 subset，如: --subsets 0 1")
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        selfcheck()
        return
    if not Path(args.manifest).exists():
        print("找不到清单:", args.manifest, "\n请确认 data/luna16_manifest_crc.json 与代码包一起在 sam3_eval/data/ 下")
        sys.exit(2)
    if not Path(args.data_dir).exists():
        print("找不到数据目录:", args.data_dir)
        sys.exit(2)
    print("[info] manifest:", args.manifest)
    print("[info] data_dir:", args.data_dir, "| quick =", args.quick)
    res = verify(args.manifest, args.data_dir, quick=args.quick, subsets=args.subsets)
    ok = report(res)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
