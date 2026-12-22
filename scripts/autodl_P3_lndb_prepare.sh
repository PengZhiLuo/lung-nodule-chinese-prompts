#!/usr/bin/env bash
# =====================================================================
# P3 前置（纯 CPU；建议 AutoDL「无卡模式」，约 1–4 小时，< 0.5 元）
# LNDb 官方 58 例 test set：下载 → 解压 → 转成主实验同构缓存
# 用法: bash autodl_P3_lndb_prepare.sh [download|extract|prepare|all] [代码目录]
# 产出: ~/lndb/raw/*、~/lndb/extract/*、{代码目录}/external/lndb/{cache,samples_lndb.csv}
# =====================================================================
set -uo pipefail

STEP="${1:-all}"
WORKDIR="${2:-$HOME/sam3_eval}"
if [ -z "${LNDB_ROOT:-}" ]; then
  if [ -d /root/autodl-tmp ] && [ -w /root/autodl-tmp ]; then LNDB_ROOT=/root/autodl-tmp/lndb; else LNDB_ROOT="$HOME/lndb"; fi
fi
RAW="$LNDB_ROOT/raw"
EXT="$LNDB_ROOT/extract"
BASE="https://zenodo.org/records/8348419/files"
PY="${PYTHON:-python}"
mkdir -p "$RAW" "$EXT"

do_download() {
  cd "$RAW" || exit 1
  for f in testNodules.csv testCTs.csv masks.rar testdata0.rar testdata1.rar; do
    echo "== $(date '+%F %T') 下载 $f"
    curl -L -C - --retry 8 --retry-delay 5 -A "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36" -H "Accept: */*" -H "Accept-Language: en-US,en;q=0.9" -H "Referer: https://zenodo.org/records/8348419" -o "$f" "$BASE/$f?download=1"
  done
  echo "== 下载结束 $(date '+%F %T')；文件与 md5："
  ls -lh
  md5sum testNodules.csv testCTs.csv masks.rar testdata0.rar testdata1.rar
  cat <<'EOF'
--- 对照《06_外部验证_LNDb_教程.md》§3.1 md5 表（不一致 = 下载损坏/被拦截，删掉该文件重下）---
6ccbee337c7adcaedf07ef6e1d996e1a  testNodules.csv
0228791d6c4eeb5fe251c0783b5897dd  testCTs.csv
858fe9380cc5c665f610a21fd04cf34e  masks.rar
3e4a412121ea921bff6d0314e7db6078   testdata0.rar
19e7719407e9f56caab9333a0405ab1c  testdata1.rar
EOF
}

do_extract() {
  cd "$LNDB_ROOT" || exit 1
  if command -v unrar >/dev/null 2>&1; then EXT_BIN="unrar"; else EXT_BIN="7z"; fi
  command -v "$EXT_BIN" >/dev/null 2>&1 || { echo "[FATAL] 没有 unrar 也没有 7z：apt-get update && apt-get install -y p7zip-full unrar"; exit 1; }
  for a in masks testdata0 testdata1; do
    [ -f "raw/$a.rar" ] || { echo "[FATAL] 缺 raw/$a.rar（先 download）"; exit 1; }
    echo "== $(date '+%F %T') 解压 $a.rar（$EXT_BIN）"
    if [ "$EXT_BIN" = "unrar" ]; then
      unrar x -o+ "raw/$a.rar" "$EXT/" > "extract_$a.log" 2>&1 || 7z x -y -o"$EXT" "raw/$a.rar" >> "extract_$a.log" 2>&1
    else
      7z x -y -o"$EXT" "raw/$a.rar" > "extract_$a.log" 2>&1
    fi
    echo "[extract] $a rc=$? $(date '+%T')"
  done
  echo "CT .mhd 总数: $(find "$EXT" -iname '*.mhd' | wc -l)"
  echo "读者 mask (_rad) .mhd: $(find "$EXT" -iname '*_rad*.mhd' | wc -l)"
  echo "若 mask 数为 0 或 CT < 58：把上面两行 + tail -20 extract_masks.log 发我"
}

do_prepare() {
  cd "$WORKDIR" || { echo "[FATAL] 找不到代码目录 $WORKDIR"; exit 1; }
  [ -f prepare_lndb_external.py ] || { echo "[FATAL] 缺 prepare_lndb_external.py，请上传"; exit 1; }
  [ -f "$RAW/testNodules.csv" ] || { echo "[FATAL] 缺 $RAW/testNodules.csv（先 download）"; exit 1; }
  mkdir -p external/lndb
  echo "== $(date '+%T') 试转 2 例"
  $PY prepare_lndb_external.py --lndb-dir "$EXT" --csv "$RAW/testNodules.csv" --out-dir external/lndb --min-readers 2 --max-cases 2 || { echo "[FATAL] 试转失败，把上面报错发我"; exit 1; }
  echo "== $(date '+%T') 全量转换（58 例；约 10–20 分钟）"
  $PY prepare_lndb_external.py --lndb-dir "$EXT" --csv "$RAW/testNodules.csv" --out-dir external/lndb --min-readers 2 || { echo "[FATAL] 转换失败，把上面报错发我"; exit 1; }
  $PY - <<'PY'
import pandas as pd
s = pd.read_csv("external/lndb/samples_lndb.csv", encoding="utf-8-sig")
print("[final] status 分布:")
print(s["status"].astype(str).value_counts().to_string())
ok = s[s["status"].astype(str) == "ok"]
nr = ok["n_readers"].value_counts().sort_index().to_dict() if "n_readers" in ok else "NA"
ir = pd.to_numeric(ok["interreader_dice"], errors="coerce").mean() if "interreader_dice" in ok else float("nan")
print(f"[final] ok={len(ok)} 例；n_readers={nr}；interreader_dice_mean={ir:.3f}")
print("[final] ok >= 50 即可进入 P3 推理；ok < 50 把非 ok 的前 10 行发我")
PY
}

case "$STEP" in
  download) do_download ;;
  extract)  do_extract ;;
  prepare)  do_prepare ;;
  all)      do_download; do_extract; do_prepare ;;
  *) echo "用法: bash $0 [download|extract|prepare|all] [代码目录]"; exit 1 ;;
esac
