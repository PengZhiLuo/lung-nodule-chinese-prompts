"""
全局配置 —— 换实验只改这个文件，其他脚本不用动。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "luna16"
ANNOT_CSV = DATA_DIR / "annotations.csv"
CACHE_DIR = ROOT / "cache" / "slices"
GT_CACHE_DIR = ROOT / "cache" / "slices_gt"     # LIDC 官方轮廓真值（lidc_gt.py 生成）
LIDC_XML_DIR = ROOT / "data" / "lidc_xml"       # LIDC-XML-only.zip 解压到这儿
RESULTS_DIR = ROOT / "results"
WEIGHTS_DIR = ROOT / "weights"

# ── 实验可复现参数 ──────────────────────────────────────────────
SEED = 42                       # 固定随机种子，写进方法学
N_CASES = 300                   # 抽样病例数（300 见《六问定案》；上限用全部合格例）
SLICE_CONTEXT = 2               # 中心层 ±2 层 => 每结节 5 张切片
DETECTION_IOU_THRESHOLD = 0.10  # 检出判定：IoU >= 0.10 且 pred 非空

# ── 图像预处理 ──────────────────────────────────────────────────
WINDOW_CENTER = -600            # 肺窗
WINDOW_WIDTH = 1500
RESIZE_TO = None                # None = 保持原尺寸（推荐，HD95 才有物理意义）

# ── 模型 ────────────────────────────────────────────────────────
# "mock"         = 合成数据自检，不下载权重
# "sam3"         = SAM3 原生（facebookresearch/sam3）
# "medsam3"      = Medical SAM3（AIM-Research-Lab/Medical-SAM3）
# "joey_medsam3" = MedSAM3-v1（Joey-S-Liu/MedSAM3，SAM3+LoRA）
MODEL = "sam3"
CHECKPOINT = None               # 通用兜底（一般不用填；下面两个专属项优先）
# ── 权重路径（2026-12-18 晚增：国内网络路线）─────────────────────────
# huggingface.co 国内直连会超时 → 权重推荐从国内可达的镜像下到下面的默认位置，
# 适配器检测到文件存在会自动本地加载，不再访问 Hugging Face，也不需要 HF 账号/审批：
#   sam3     ← ModelScope `facebook/sam3` 的 sam3.pt（约 3.45 GB）
#              modelscope download --model facebook/sam3 sam3.pt --local_dir weights/sam3
#   medsam3  ← hf-mirror 的 `ChongCong/Medical-SAM3` 的 checkpoint_2D.pt（约 10 GB）
#              HF_ENDPOINT=https://hf-mirror.com hf download ChongCong/Medical-SAM3 checkpoint_2D.pt --local-dir weights/medsam3
SAM3_CHECKPOINT = None          # 例：ROOT / "weights" / "sam3" / "sam3.pt"（放默认位置时不用填）
MEDSAM3_CHECKPOINT = None       # 例：ROOT / "weights" / "medsam3" / "checkpoint_2D.pt"
DEVICE = "cuda"

# ── 省 GPU 时间：图像编码缓存 ───────────────────────────────────
# 同一张切片要跑 20 个提示词；未开缓存时每个提示词都会重做一次图像编码（20 倍开销）。
# 已核实 Sam3Processor.set_text_prompt 会覆盖上一次文本提示（源码："will erase the
# previous text prompt if any"），Medical-SAM3 的 predict_text 内部还会先
# reset_all_prompts，因此复用同一份图像 state 是安全的。
CACHE_IMAGE_STATE = True        # 建议保持 True（省 60–80% GPU 时间）
IMAGE_STATE_CACHE_SIZE = 6      # 每例 5 张切片，缓存 6 个 state 足够跨提示词复用

# Medical SAM3 仓库路径（用 --model medsam3 时必需，指向 clone 下来的 Medical-SAM3 目录）
MEDSAM3_REPO = None             # 例："C:/work/Medical-SAM3" 或 "/root/Medical-SAM3"

# ── 20 个提示词（开题前锁定，不许事后改）────────────────────────
# pair: 对应的英文提示词 id（用于 table2 中英配对），None 表示无直接配对
PROMPTS = [
    # A 组：英文原子词（锚点，复现 Xu 等势差）
    dict(id="E1",  group="A_en_atomic",   lang="en",  text="nodule",                      pair="C1"),
    dict(id="E2",  group="A_en_atomic",   lang="en",  text="lung nodule",                 pair="C2"),
    dict(id="E3",  group="A_en_atomic",   lang="en",  text="pulmonary nodule",            pair="C3"),
    dict(id="E4",  group="A_en_atomic",   lang="en",  text="lesion",                      pair="C4"),
    dict(id="E5",  group="A_en_atomic",   lang="en",  text="tumor",                       pair="C5"),
    # B 组：中文原子词（基础跨语言对齐）
    dict(id="C1",  group="B_zh_atomic",   lang="zh",  text="结节",                        pair="E1"),
    dict(id="C2",  group="B_zh_atomic",   lang="zh",  text="肺结节",                      pair="E2"),
    dict(id="C3",  group="B_zh_atomic",   lang="zh",  text="肺部结节",                    pair="E3"),
    dict(id="C4",  group="B_zh_atomic",   lang="zh",  text="病灶",                        pair="E4"),
    dict(id="C5",  group="B_zh_atomic",   lang="zh",  text="肿瘤",                        pair="E5"),
    # C 组：中文属性词（attribute-rich，作者自列 future work）
    dict(id="C6",  group="C_zh_attribute",lang="zh",  text="磨玻璃结节",                  pair=None),
    dict(id="C7",  group="C_zh_attribute",lang="zh",  text="带毛刺的肺结节",              pair=None),
    dict(id="C8",  group="C_zh_attribute",lang="zh",  text="胸膜下结节",                  pair=None),
    dict(id="C9",  group="C_zh_attribute",lang="zh",  text="实性肺结节",                  pair=None),
    dict(id="C10", group="C_zh_attribute",lang="zh",  text="右肺上叶结节",                pair=None),
    # D 组：中英混合 / 完整临床句（真实输入习惯）
    dict(id="M1",  group="D_mixed",       lang="mix", text="肺结节 nodule",               pair="E2"),
    dict(id="M2",  group="D_mixed",       lang="mix", text="ground-glass nodule 磨玻璃结节", pair=None),
    dict(id="M3",  group="D_mixed",       lang="zh",  text="右肺上叶磨玻璃结节",          pair=None),
    dict(id="M4",  group="D_mixed",       lang="zh",  text="直径大于5mm的肺结节",         pair=None),
    dict(id="M5",  group="D_mixed",       lang="zh",  text="肺内小结节伴毛刺",            pair=None),
]

assert len(PROMPTS) == 20, "提示词必须是 20 个"
assert len({p["id"] for p in PROMPTS}) == 20, "提示词 id 不能重复"
