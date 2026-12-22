# SAM3 中文提示 × 肺结节分割评测代码

配套课题：**中文临床术语提示对文本驱动基础模型胸部 CT 肺结节分割的影响**。

这套代码把 20 个提示词 × 病例矩阵跑完，一键产出 Dice / HD95 / 检出率结果表和论文用图。
已用合成数据通过全流程自检（`python selfcheck.py`）。

---

## 一、目录结构

```
sam3_eval/
├── config.py            # 所有配置 + 20 个提示词（换实验只改这里）
├── prompts 在 config.py
├── metrics.py           # Dice / IoU / HD95 / 检出率
├── prepare_data.py      # 300 例固定抽样 + 球形 GT 生成 + 切片缓存
├── adapters.py          # 模型接口（sam3 / medsam3 / mock）
├── run_inference.py     # 推理主脚本（可断点续跑）
├── lidc_gt.py           # LIDC-IDRI XML 官方轮廓 → 5 层共识真值（主分析 GT）
├── aggregate.py         # 汇总 table1/2/3 + 配对检验 + 临床后果（clinical_consequences.csv）
├── run_box_prompt.py    # oracle 框提示对照（性能上限）
├── export_qc.py         # 把 LIDC 真值导出成 .nii.gz，供 3D Slicer 视觉质控
├── check_luna16.py      # 核对 data/luna16 与 Zenodo 官方 zip 的 CRC32 清单（712 文件，--quick 只查大小）
├── selfcheck.py         # 合成数据全流程自检
├── requirements.txt
├── data/
│   ├── luna16/          # ← 放 LUNA16 的 *.mhd/*.raw 和 annotations.csv
│   ├── luna16_manifest_crc.json  # Zenodo 3723295 subset0-3.zip 官方 CRC32 清单（check_luna16.py 用）
│   └── synthetic/       # 自检生成
├── cache/slices/        # 预处理缓存（.npz）
├── weights/             # ← 放本地 checkpoint（可选）
└── results/             # 所有结果 CSV 输出在这里
```

---

## 二、环境安装

SAM3 要求 **Python 3.12+ / PyTorch 2.7+ / CUDA 12.6+**。请新建一个独立环境：

```bash
conda create -n sam3eval python=3.12 -y
conda activate sam3eval
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 安装 SAM3（二选一）
# A. 原生 SAM3：
git clone https://github.com/facebookresearch/sam3.git
cd sam3 && pip install -e . && cd ..

# B. Medical SAM3（自带 sam3/ 模块，若要用它）：
# git clone https://github.com/AIM-Research-Lab/Medical-SAM3.git
# cd Medical-SAM3 && pip install -e .
```

> **权重下载（2026-12-18 更新：国内网络路线）**：`huggingface.co` 国内直连会超时，**不需要 HF 账号、不用申请**：
> - SAM3：`pip install -U modelscope && modelscope download --model facebook/sam3 sam3.pt --local_dir weights/sam3`（ModelScope 官方镜像，≈3.45 GB）
> - Medical SAM3：`HF_ENDPOINT=https://hf-mirror.com hf download ChongCong/Medical-SAM3 checkpoint_2D.pt --local-dir weights/medsam3`（≈10 GB）
> - MedSAM3-v1 LoRA：`HF_ENDPOINT=https://hf-mirror.com hf download lal-Joey/MedSAM3_v1 --local-dir <LoRA 目录>`（`best_lora_weights.pt`）
>
> 适配器会自动使用 `weights/sam3/sam3.pt` 与 `weights/medsam3/checkpoint_2D.pt`（也可在 `config.py` 设 `SAM3_CHECKPOINT` / `MEDSAM3_CHECKPOINT`，或命令行 `--checkpoint`）；传了本地路径就不会再访问 Hugging Face。

---

## 三、两步自检（不依赖 GPU 和真实数据）

```bash
python selfcheck.py
```

看到 `[PASS] 全流程自检通过` 就说明代码本身没问题。
自检用的是 `mock` 模型（合成假 mask），只验证流程，不代表真实性能。
自检后 `results/` 里会留下演示结果，**跑真实数据前先删掉**：

```bash
rm -f results/raw_results.csv results/table1_main.csv results/table2_pairs.csv results/table3_stratified.csv
```

---

## 四、真实数据流程

### 第 1 步：放数据

把 LUNA16 下载的文件放到 `data/luna16/`：
- `annotations.csv`（必须有）
- 各 subset 解压后的 `*.mhd` + `*.raw`

> **只下载了部分 subset 也能跑**：`prepare_data.py` 会自动只从本地已存在 `.mhd` 的病例里
> 按固定种子抽 `N_CASES=300` 例，**只从有结节标注且本地已下载的病例里抽**（300 例需 subset0–4：445 例扫描中 311 例在 annotations.csv 有结节标注；subset0–3 只有 249 例）。
> 若本地可用病例少于 `N_CASES`，会打印 `[warn]` 并全部使用（此时把 `N_CASES` 改成实际数量）。
> 只下 subset0–3 → 可抽 249 例，把 `N_CASES` 改成 249；只下 subset0 → 67 例。
> 数据来自 Zenodo：Part 1/2 `records/3723295`（annotations.csv、subset0–6），Part 2/2 `records/4121926`（subset7–9）。

### 第 2 步：预处理（抽样 + GT + 切块）

```bash
python prepare_data.py
```

做三件事：
1. 用固定种子 `SEED=42` 从本地可用 seriesuid 抽 300 例，每例取最大结节
2. 按 `diameter_mm` 生成球形近似 GT mask
3. 取结节中心层 ±2 共 5 张切片，肺窗转 uint8，缓存到 `cache/slices/`

输出 `results/samples_100.csv`（方法学里报告这个抽样表）。

### 第 3 步：先跑 5 例试水

```bash
python run_inference.py --model sam3 --limit 5
```

确认能出 `results/raw_results.csv`、没有大面积 `error:*` 后，再跑全量。

### 第 4 步：全量推理

```bash
python run_inference.py --model sam3
```

300 例 × 20 提示词 × 5 切片 = 30000 次调用。**已开图像编码缓存**（`config.py` 的 `CACHE_IMAGE_STATE = True`）：同一张切片只做一次图像编码、20 个提示词复用 state，图像编码从 30000 次降到 1500 次，GPU 时间省 60–80%（不要关）。脚本支持**断点续跑**：
中途停了再执行一次，会跳过已完成的 (病例, 提示词)。

### 第 5 步：汇总出表

```bash
python aggregate.py --model sam3
```

产出：
- `results/table1_main.csv` —— 20 个提示词的 Dice / HD95 / 检出率（论文主表）
- `results/table2_pairs.csv` —— 5 组中英配对 + Wilcoxon + BH-FDR 校正
- `results/table3_stratified.csv` —— 按结节大小分层

---

## 五、换 Medical SAM3

只需要两处改动：

```bash
# 权重放到 weights/medsam3/checkpoint_2D.pt 会自动加载；也可显式指定：
python run_inference.py --model medsam3 --checkpoint weights/medsam3/checkpoint_2D.pt
python aggregate.py --model medsam3
```

两个模型结果都在 `raw_results.csv` 里，用 `model` 列区分，`aggregate.py --model xxx` 分别出表。

---

## 五之二、第三个模型：MedSAM3-v1 与 Medical SAM3 的用法

> 2026-12-18 更正：经复核 arXiv 2511.19046，**MedSAM3-v1 是开放词汇模型**（open-vocabulary text descriptions），
> 不是闭集概念模型。它和 SAM3 / Medical SAM3 一样接受任意自由文本提示，**三个模型可放进同一套中英提示词对比**。

### MedSAM3-v1（Joey-S-Liu/MedSAM3）——`--model joey_medsam3`

- 官方入口：`python3 infer_sam.py --config configs/full_lora_config.yaml --image X --prompt "..." --threshold 0.5 --nms-iou 0.5 --output Y`。
- 使用前置：
  1. `git clone https://github.com/Joey-S-Liu/MedSAM3.git && cd MedSAM3 && pip install -e .`
  2. 配好 `configs/full_lora_config.yaml` 的 `output_dir`（指向 LoRA 权重目录；权重来自 hf-mirror 的 `lal-Joey/MedSAM3_v1`，公开可下、不需要 HF 账号）
  3. 在 `adapters.py` 的 `JoeyMedSam3Adapter.REPO_DIR` 填仓库根目录，`PYTHON` 填那个环境的 python
- **注意**：适配器当前是「存 png → 调 infer_sam.py → 读回可视化 png」，而 `infer_sam.py --output` 给的是**可视化图**（叠加原图），二值化未必准。真跑前建议改为直接 `from infer_sam import SAM3LoRAInference` 取原始 mask，或告诉我来改。

### Medical SAM3（AIM-Research-Lab/Medical-SAM3）——`--model medsam3`

- 适配器改用该仓库 `inference/sam3_inference.py` 的 `SAM3Model` 类：`encode_image(rgb)` → `predict_text(state, prompt)`，返回已 argmax 的 uint8 mask（无检测返回 None）。
- 使用前置：`git clone https://github.com/AIM-Research-Lab/Medical-SAM3.git`，在 `config.py` 设 `MEDSAM3_REPO = "<仓库根目录>"`；权重推荐 `weights/medsam3/checkpoint_2D.pt`（来自 hf-mirror 的 `ChongCong/Medical-SAM3`）自动加载（不传则退回 HF 默认 SAM3）。

### 建议的跑法

三模型依次运行（同一个 `raw_results.csv` 用 `model` 列区分）：

```bash
python run_inference.py --model sam3
python run_inference.py --model medsam3      # 需先设 MEDSAM3_REPO
python run_inference.py --model joey_medsam3 # 需先设 JoeyMedSam3Adapter.REPO_DIR
python aggregate.py --model sam3
python aggregate.py --model medsam3
python aggregate.py --model joey_medsam3
```

三个模型出完表后，按 `prompt_text` 横向拼成论文 **Table 3**（三模型对比），并计算三者 prompt 排序的 Spearman ρ 写进结果 3.4/讨论 4.6。

---

## 六、参数在哪改（都在 config.py）

| 参数 | 含义 | 建议 |
|---|---|---|
| `SEED` | 抽样种子 | 42，方法学报告 |
| `N_CASES` | 病例数 | 300 |
| `SLICE_CONTEXT` | 中心层±N | 2（5 层） |
| `DETECTION_IOU_THRESHOLD` | 检出判定 IoU | 0.10 |
| `WINDOW_CENTER/WIDTH` | 肺窗 | -600 / 1500 |
| `PROMPTS` | 20 个提示词 | 开题锁定，别后改 |

---

## 七、两个必须写进方法学的细节

1. **GT 是球形近似**：由 `diameter_mm` 生成椭球，不是逐像素勾画。
   加强方案：另勾 20–30 例手工 mask 做 ICC 一致性验证。
2. **Dice 空mask约定**：pred 与 GT 皆空记 Dice=1；一方空记 0。
   在方法学里写明，否则审稿人会问。

另外，中文提示若触发模型报错，会被记为 `status="error:..."`，
不参与均值但单独统计错误率（`table1_main.csv` 的 `n_error` 列）——
**"中文导致多少例失败"正是本文的一个结果**，别当成 bug 删掉。

---

## 七之二、临床后果端点（自动出表，无需额外命令）

新版 `run_inference.py` 会在 `raw_results.csv` 里多写两列：`d_ref_mm`（真值最大轴位直径）与 `d_pred_mm`（预测最大轴位直径）。
`aggregate.py` 随后自动输出 `results/clinical_consequences.csv`（每个提示词一行）：
- `gt25_rate`：相对直径误差 > 25% 的病例比例（空预测计为超限）
- `band_change_rate`：预测与真值的 **Lung-RADS v2026 实性结节尺寸带**（<6 / 6–<8 / 8–<15 / ≥15 mm）不同的比例
- `shift2mm_rate`：|直径差| ≥ 2 mm 的比例（v2026「12 个月平均径增长 ≥2 mm」阈值）
- `band_change_rate_solid` / `n_solid`：仅实性结节（texture_mode=5，读自 `results/lidc_gt_manifest.csv`）

> 旧版 `raw_results.csv` 没有这两列时，脚本只打印 warn 并跳过，不会报错；重跑推理即可补齐。

---

## 七之三、3D Slicer 视觉质控（LIDC 真值出来后做，约 40 分钟）

```bash
python export_qc.py --limit 15          # 导出前 15 例 -> results/qc_masks/<case_id>_gt.nii.gz
python export_qc.py --limit 15 --mode union   # 想看「任一读者」的并集就加 --mode union
python export_qc.py --selfcheck         # 合成数据自检（已通过）
```

把 `*.mhd` 与 `<case_id>_gt.nii.gz` 一起拖进 3D Slicer（mask 用 Add Volume → 类型选 Label Map），
看彩色轮廓是否贴合结节。详细步骤见 `04_3D Slicer质控指南.md`。

---

## 八、精标子集一致性分析（可选的加分项，无需 GPU）

> 2026-12-18 更新：主分析 GT 已改为 **LIDC 官方轮廓**，「手勾补软肋」降为可选。
> `refine_gt.py` 默认 `--gt auto`：若 `cache/slices_gt/` 有 LIDC 共识 mask 就与它比，否则与球形 GT 比。

以前球形近似 GT 是审稿人最可能质疑的点；现在若仍想加分，可补 20–30 例人工精标量化读者一致性：

1. 按项目根目录的 `04_3D Slicer质控指南.md` 手勾，导出 `.nrrd` 到 `data/manual_seg/`
   - **文件名必须是 `<case_id>.nrrd`**（case_id 来自 `results/samples_100.csv`，即 seriesuid）
   - **必须在同一份 LUNA16 `.mhd` 上勾画、导出，不要重采样**（体数据形状与轴序要和缓存一致）
2. `python refine_gt.py --selfcheck`（合成数据自检，已通过）
3. `python refine_gt.py` → 输出 `results/refine_consistency.csv` + 平均 Dice / 体积 ICC
4. 把 Dice/ICC 填进论文方法学："人工精标与 LIDC 共识轮廓平均 Dice = X, ICC = Y"（`--gt sphere` 可改回与球形 GT 比）

> 脚本依赖 `results/samples_100.csv` 里的 `center_slice` 来定位每个结节的中心层
> （中心层 ±2 共 5 层与缓存对齐）。找不到 samples 表会提示先跑 `prepare_data.py`。

依赖：SimpleITK（已装入 venv，2.5.8）。这一步纯 CPU，本机就能跑。
