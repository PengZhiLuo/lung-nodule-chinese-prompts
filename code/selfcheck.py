"""
全流程自检：用合成数据跑通 prepare -> inference -> aggregate，验证代码无语法/逻辑错误。
不需要 GPU、不需要 LUNA16、不需要下载模型权重。

    python selfcheck.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import metrics as M


def check_metrics():
    a = np.zeros((10, 10, 10), bool); a[4:6, 4:6, 4:6] = True
    b = a.copy()
    assert abs(M.dice(a, b) - 1.0) < 1e-9
    assert abs(M.iou(a, b) - 1.0) < 1e-9
    assert M.hd95(a, b) == 0.0
    c = np.zeros_like(a); c[8:, 8:] = True
    assert M.dice(a, c) == 0.0
    det, iouv = M.detected(a, c)
    assert det == 0
    det, _ = M.detected(a, a)
    assert det == 1
    # 最大轴位卡尺直径：10 像素圆（间距 0.7）≈ 直径 6.3 mm；空 mask = 0
    yy, xx = np.mgrid[0:32, 0:32]
    disk = ((xx - 16) ** 2 + (yy - 16) ** 2 <= 25).astype(bool)
    d_mm = M.max_caliper_diameter(np.stack([disk] * 5), spacing_xy=(0.7, 0.7))
    assert 6.0 <= d_mm <= 7.5, d_mm
    assert M.max_caliper_diameter(np.zeros((5, 32, 32), bool), (0.7, 0.7)) == 0.0
    print(f"[ok] metrics: dice/iou/hd95/detected + 最大直径({d_mm:.1f} mm) 通过")


def check_pipeline():
    import prepare_data as P
    import run_inference as R
    import aggregate as A

    # 1) 合成数据
    P.build_cache_synthetic(n_cases=6)
    samples = pd.read_csv(C.RESULTS_DIR / "samples_100.csv", encoding="utf-8-sig")
    assert len(samples) == 6

    # 2) 清掉旧的自检结果，避免干扰
    for f in ("raw_results.csv", "slice_results.csv"):
        p = C.RESULTS_DIR / f
        if p.exists():
            p.unlink()

    # 3) mock 推理（config.MODEL 会被 --model 覆盖，这里强制 mock）
    R.run(model_name="mock", limit=6, save_slices=True, resume=False)

    raw = pd.read_csv(C.RESULTS_DIR / "raw_results.csv", encoding="utf-8-sig")
    expected = 6 * len(C.PROMPTS)
    assert len(raw) == expected, f"期望 {expected} 行，得到 {len(raw)} 行"

    # 4) 汇总
    t1, t2, t3 = A.aggregate("mock")
    assert len(t1) == len(C.PROMPTS), "table1 应有 20 行"
    assert len(t2) >= 1, "table2 应至少有 1 组中英配对"
    assert t1.dice_mean.notna().all(), "table1 有 NaN dice"

    # 4b) 临床后果端点：raw 应有 d_pred_mm/d_ref_mm，且 clinical_consequences.csv 每提示词一行
    assert {"d_pred_mm", "d_ref_mm"} <= set(raw.columns), "raw_results 缺直径列"
    cc = pd.read_csv(C.RESULTS_DIR / "clinical_consequences.csv", encoding="utf-8-sig")
    assert len(cc) == len(C.PROMPTS), f"clinical_consequences 应 {len(C.PROMPTS)} 行，得 {len(cc)}"
    for col in ("gt25_rate", "band_change_rate", "shift2mm_rate"):
        assert cc[col].between(0, 1).all(), f"{col} 不在 [0,1]"

    # 5) 验证"势差"：mock 里 tumor/肿瘤 应低于 nodule/结节
    sub = raw[raw.prompt_id.isin(["E1", "C5"])]
    means = sub.groupby("prompt_id").dice.mean()
    assert means.get("C5", 0) < means.get("E1", 1), "mock 势差未体现（肿瘤应低于结节）"
    print("[ok] pipeline: prepare -> mock infer -> aggregate 通过")
    print(f"       table1={len(t1)} 行, table2={len(t2)} 组, table3={len(t3)} 行")


def main():
    check_metrics()
    check_pipeline()
    print("\n[PASS] 全流程自检通过，代码可运行。")
    print("[next] 换真实数据：把 LUNA16 的 *.mhd 和 annotations.csv 放到 data/luna16/")
    print("       python prepare_data.py && python run_inference.py --model sam3 --limit 5")


if __name__ == "__main__":
    main()
