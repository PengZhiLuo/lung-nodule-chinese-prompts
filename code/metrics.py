"""
分割评测指标：Dice / IoU / HD95 / 检出率。
纯 numpy + scipy 实现，不依赖任何模型。
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


def _as_bool(a):
    return np.asarray(a).astype(bool)


def dice(a, b):
    a, b = _as_bool(a), _as_bool(b)
    denom = a.sum() + b.sum()
    if denom == 0:
        return 1.0          # 两者皆空：约定为 1（讨论里要说明这个约定）
    return float(2 * (a & b).sum() / denom)


def iou(a, b):
    a, b = _as_bool(a), _as_bool(b)
    inter = (a & b).sum()
    union = (a | b).sum()
    return float(inter / union) if union else 1.0


def _boundary(mask):
    """提取二值 mask 的表面体素（各向同性邻域腐蚀后取差集）。自动适配 2D/3D。"""
    from scipy.ndimage import binary_erosion, generate_binary_structure
    m = _as_bool(mask)
    if not m.any():
        return m
    struct = generate_binary_structure(m.ndim, 1)  # 2D->十字, 3D->6邻域
    inner = binary_erosion(m, structure=struct)
    return m & ~inner


def hd95(a, b, spacing=(1.0, 1.0, 1.0), percentile=95):
    """
    95% Hausdorff 距离（mm）。
    spacing 为数组轴 (z, y, x) 的物理间距，单位 mm。
    任一方为空返回 nan（检出率另算）。
    """
    a, b = _as_bool(a), _as_bool(b)
    if not a.any() or not b.any():
        return float("nan")

    # spacing 按 (z,y,x) 给定；2D 切片时取最后两个轴 (y,x)
    sp = tuple(spacing[-a.ndim:])

    ba, bb = _boundary(a), _boundary(b)
    if not ba.any() or not bb.any():
        # 极小 mask 腐蚀后可能为空，退化为全体素
        ba, bb = a, b

    # distance_transform_edt: 每个背景体素到最近前景的距离
    dt_to_b = distance_transform_edt(~bb, sampling=sp)
    dt_to_a = distance_transform_edt(~ba, sampling=sp)
    dists = np.concatenate([dt_to_b[ba], dt_to_a[bb]])
    return float(np.percentile(dists, percentile))


def max_caliper_diameter(masks, spacing_xy=(1.0, 1.0)):
    """
    最大轴位卡尺直径（mm）：5 层切片里，各层取凸包顶点两两距离的最大值，再取各层最大。
    用途：把预测 mask / 真值 mask 换算成「直径」，映射到 Lung-RADS v2026 实性结节尺寸带。
    masks: (n,H,W) 或 (H,W) bool；spacing_xy=(sx, sy)，单位 mm。
    空 mask 返回 0.0（= 没测到）。单像素/极薄 mask 的最短边间距兜底。
    说明：体素中心间的凸包距离比真实外缘直径小约 1 个体素（≈0.7 mm），论文里如实说明是替代直径。
    """
    m = _as_bool(masks)
    if m.ndim == 2:
        m = m[None]
    if not m.any():
        return 0.0
    sx, sy = float(spacing_xy[0]), float(spacing_xy[1])
    from scipy.spatial import ConvexHull

    best = 0.0
    for sl in m:
        ys, xs = np.nonzero(sl)
        if len(xs) < 2:
            continue
        pts = np.column_stack([xs * sx, ys * sy]).astype(float)
        try:
            hull = pts[ConvexHull(pts).vertices]
        except Exception:
            hull = pts
        if len(hull) < 2:
            continue
        d = float(np.sqrt(((hull[:, None, :] - hull[None, :, :]) ** 2).sum(-1)).max())
        best = max(best, d)
    if best == 0.0:
        best = float(min(sx, sy))
    return best


def detected(pred, gt, iou_threshold=0.10):
    """
    检出判定：pred 非空 且 与 GT 的 IoU >= 阈值。
    返回 (detected:int, iou_value:float)
    """
    pred, gt = _as_bool(pred), _as_bool(gt)
    if not pred.any():
        return 0, 0.0
    v = iou(pred, gt)
    return (1 if v >= iou_threshold else 0), v


def best_mask(masks, scores=None):
    """
    模型可能返回多个候选 mask。取分数最高的一个（无分数则取面积最大的）。
    masks: (N,H,W) ndarray 或 list of 2D ndarray
    """
    if masks is None or len(masks) == 0:
        return np.zeros((1, 1), dtype=bool)
    if isinstance(masks, list):
        masks = np.stack([np.asarray(m) for m in masks])
    masks = np.asarray(masks)
    if masks.ndim == 2:
        return _as_bool(masks)
    if scores is not None:
        idx = int(np.argmax(np.asarray(scores)))
    else:
        idx = int(np.argmax(masks.sum(axis=(1, 2))))
    return _as_bool(masks[idx])
