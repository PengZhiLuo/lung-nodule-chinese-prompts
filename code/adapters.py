"""
模型适配器：把 SAM3 原生 / Medical SAM3 / Mock 统一成同一个 predict 接口。

关键设计：中文提示可能让文本编码器报错或返回空 mask —— 我们不吞掉这个现象，
而是把它作为一条结果记录（status="error" 或空 mask），因为"中文导致失败"
本身就是这篇文章的发现之一。
"""
import contextlib
import hashlib
import subprocess
import sys
import tempfile
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np

import config as C


def _to_rgb(image_uint8):
    """统一转成 (H,W,3) uint8。"""
    if image_uint8.ndim == 2:
        return np.stack([image_uint8] * 3, axis=-1).astype(np.uint8)
    return image_uint8.astype(np.uint8)


def _image_key(rgb):
    """按像素内容生成切片 key：同一切片跨 20 个提示词只编码一次图像。"""
    h = hashlib.blake2b(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(),
                        digest_size=16)
    return (int(rgb.shape[0]), int(rgb.shape[1]), h.hexdigest())


def _cache_enabled():
    return bool(getattr(C, "CACHE_IMAGE_STATE", True))


def _cache_size():
    return int(getattr(C, "IMAGE_STATE_CACHE_SIZE", 6))


def _resolve_ckpt(explicit, cfg_attr, relpath):
    """权重路径优先级：构造参数 > config 专属项 > config.CHECKPOINT > weights/<relpath>。

    都没有时返回 None：sam3 会回退到 Hugging Face 自动下载（国内网络请按 README
    把权重下到 weights/sam3/sam3.pt 等默认位置，避免访问 HF）。
    """
    if explicit:
        return str(explicit)
    v = getattr(C, cfg_attr, None)
    if v:
        return str(v)
    if getattr(C, "CHECKPOINT", None):
        return str(C.CHECKPOINT)
    p = Path(C.WEIGHTS_DIR) / relpath
    return str(p) if p.exists() else None


def _tensors_to_np(masks, scores=None):
    """把 processor 返回的 GPU torch 张量 / list / tuple 统一转成 numpy。

    masks: (N,H,W) 或 (N,1,H,W)（会自动去掉单通道维）；scores: 一维 float。
    """
    def cv(x):
        if hasattr(x, "detach"):
            return x.detach().float().cpu().numpy()
        if isinstance(x, (list, tuple)):
            return [cv(v) for v in x]
        return x

    m = cv(masks)
    if isinstance(m, (list, tuple)):
        m = np.stack([np.asarray(v) for v in m])
    else:
        m = np.asarray(m)
    if m.ndim == 4 and m.shape[1] == 1:
        m = m[:, 0]
    s = cv(scores) if scores is not None else None
    if s is not None:
        s = np.asarray(s, dtype=np.float32).ravel()
    return m, s


def _use_repo(repo, purge=("sam3",)):
    """让某仓库自带的 `sam3` 包优先：插到 sys.path 最前，并清掉已缓存的同名模块。

    背景（2026-12-20 实测）：本机装了 3 个仓库、各带一个同名 `sam3/` 包
    （/root/autodl-tmp/sam3、Medical-SAM3、MedSAM3），pip install -e 会把
    site-packages 里的 `sam3` 指到其中一个；原生 SAM3 适配器因此误加载了
    MedSAM3 的 sam3，报 FileNotFoundError: .../MedSAM3/assets/bpe_simple_vocab_16e6.txt.gz。
    每个模型各自跑一个进程，所以导入前强制切到对应仓库即可。
    """
    if repo:
        r = str(repo)
        sys.path[:] = [p for p in sys.path if p != r]
        sys.path.insert(0, r)
    for m in list(sys.modules):
        if any(m == p or m.startswith(p + ".") for p in purge):
            sys.modules.pop(m, None)


class BaseAdapter:
    name = "base"
    supports_box = False

    def predict(self, image_uint8, prompt_text):
        """
        输入: image_uint8 (H,W,3) uint8 或 (H,W) uint8; prompt_text str
        输出: (mask_bool_2d, status, n_candidates)
              status in {"ok", "empty", "error:<msg>"}
        """
        raise NotImplementedError

    def predict_box(self, image_uint8, box_xyxy, prompt_text=None):
        """框提示（像素坐标 x1,y1,x2,y2）。prompt_text=None 时为纯框提示（oracle box 上限）。

        输出同 predict：(mask_bool_2d, status, n_candidates)
        """
        raise NotImplementedError(f"{self.name} 不支持框提示")


class Sam3Adapter(BaseAdapter):
    """
    SAM3 原生 + Medical SAM3 共用：
    两者 API 一致（Medical SAM3 仓库自带 sam3/ 模块），仅 checkpoint 不同。
    """
    DEFAULT_REPO = "/root/autodl-tmp/sam3"

    def __init__(self, checkpoint=None, device=None, name="sam3", repo_dir=None):
        self.name = name
        self.checkpoint = _resolve_ckpt(checkpoint, "SAM3_CHECKPOINT", "sam3/sam3.pt")
        self.device = device or C.DEVICE
        self.repo_dir = Path(repo_dir or getattr(C, "SAM3_REPO", None) or self.DEFAULT_REPO)
        self.processor = None
        self._state_cache = OrderedDict()
        self._init_model()

    def _init_model(self):
        import inspect
        import torch
        from PIL import Image  # noqa: F401  确保依赖存在

        # 必须先把仓库根塞到 sys.path 最前并清掉已加载的 sam3，否则会拿到 MedSAM3 /
        # Medical-SAM3 里的同名 sam3 包（2026-12-20 实测踩过）。
        if self.repo_dir.exists():
            _use_repo(self.repo_dir, ("sam3",))
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        kwargs = {}
        if self.checkpoint:
            kwargs["checkpoint_path"] = self.checkpoint
        bpe = self.repo_dir / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        if bpe.exists() and "bpe_path" in inspect.signature(build_sam3_image_model).parameters:
            kwargs["bpe_path"] = str(bpe)
        model = build_sam3_image_model(**kwargs)
        model.to(self.device)
        model.eval()
        # 默认 confidence_threshold=0.5 是 COCO 自然图像的阈值，CT 上文本存在分数普遍偏低，
        # 会把全部候选过滤成空（2026-12-20 实测 5 例 97/100 条 empty）。这里设 0：保留全部
        # 候选，再由 best_mask 按分数选最佳，检出与否交给 IoU 指标判定。
        self.processor = Sam3Processor(model, confidence_threshold=0.0)

    @staticmethod
    def _np_masks(masks, scores):
        """Sam3Processor 返回的是 GPU 上的 torch 张量（masks 真实形状 (N,1,H,W) bool），
        也可能是 list/tuple；统一转成 numpy (N,H,W) 与一维 scores。"""
        def cv(x):
            if hasattr(x, "detach"):
                return x.detach().float().cpu().numpy()
            if isinstance(x, (list, tuple)):
                return [cv(v) for v in x]
            return x

        m = cv(masks)
        if isinstance(m, (list, tuple)):
            m = np.stack([np.asarray(v) for v in m])
        else:
            m = np.asarray(m)
        if m.ndim == 4 and m.shape[1] == 1:
            m = m[:, 0]
        s = cv(scores) if scores is not None else None
        if s is not None:
            s = np.asarray(s, dtype=np.float32).ravel()
        return m, s

    def _amp(self):
        """Ampere 及更新显卡支持 bf16：官方 SAM3 前向内部有 bf16 激活，必须整个前向包在
        autocast(bfloat16) 里，否则线性层报 "mat1 and mat2 must have the same dtype,
        but got BFloat16 and Float"（2026-12-20 实测）。不支持 bf16 的卡退化为 fp32。"""
        import torch
        try:
            ok = str(self.device).startswith("cuda") and torch.cuda.is_bf16_supported()
        except Exception:
            ok = False
        if ok:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _get_state(self, rgb):
        """取图像编码后的 state；同一切片命中缓存时不再重跑 backbone。"""
        from PIL import Image
        if not _cache_enabled():
            with self._amp():
                return self.processor.set_image(Image.fromarray(rgb, mode="RGB")), None
        key = _image_key(rgb)
        state = self._state_cache.get(key)
        if state is not None:
            self._state_cache.move_to_end(key)
            return state, key
        with self._amp():
            state = self.processor.set_image(Image.fromarray(rgb, mode="RGB"))
        self._state_cache[key] = state
        while len(self._state_cache) > _cache_size():
            self._state_cache.popitem(last=False)
        return state, key

    supports_box = True

    def predict(self, image_uint8, prompt_text):
        from PIL import Image
        rgb = _to_rgb(image_uint8)
        h, w = rgb.shape[:2]
        key = None
        try:
            state, key = self._get_state(rgb)
            with self._amp():
                out = self.processor.set_text_prompt(state=state, prompt=prompt_text)
            masks = out.get("masks")
            scores = out.get("scores")

            if masks is None or len(masks) == 0:
                return np.zeros((h, w), dtype=bool), "empty", 0

            masks, scores = self._np_masks(masks, scores)
            from metrics import best_mask
            m = best_mask(masks, scores)
            return m, "ok", len(masks)
        except Exception as e:  # 中文报错、词表越界等都记下来
            if key is not None:
                self._state_cache.pop(key, None)   # 出错的 state 不复用，下次重新编码
            msg = f"{type(e).__name__}: {str(e)[:120]}"
            return np.zeros((h, w), dtype=bool), f"error:{msg}", 0

    def predict_box(self, image_uint8, box_xyxy, prompt_text=None):
        """框提示。SAM3 的 add_geometric_prompt 要求 box=[cx,cy,w,h] 归一化到 [0,1]，label=True。

        已核实（2026-12-18）：Sam3Processor.add_geometric_prompt(box, label, state)。
        若给了 prompt_text，则先 set_text_prompt 再 add_geometric_prompt = 文本+框。
        注意：这里【不使用】图像 state 缓存 —— add_geometric_prompt 会往
        state["geometric_prompt"] 里追加框，复用旧 state 会把上一次的框带进来。
        """
        from PIL import Image
        try:
            rgb = _to_rgb(image_uint8)
            pil = Image.fromarray(rgb, mode="RGB")
            with self._amp():
                state = self.processor.set_image(pil)
                if prompt_text:
                    self.processor.set_text_prompt(state=state, prompt=str(prompt_text))

                h, w = rgb.shape[:2]
                x1, y1, x2, y2 = [float(v) for v in box_xyxy]
                x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
                box = [(x1 + x2) / 2.0 / w, (y1 + y2) / 2.0 / h,
                       max(x2 - x1, 1.0) / w, max(y2 - y1, 1.0) / h]
                out = self.processor.add_geometric_prompt(box=box, label=True, state=state)
            masks = out.get("masks")
            scores = out.get("scores")
            if masks is None or len(masks) == 0:
                return np.zeros((h, w), dtype=bool), "empty", 0
            masks, scores = self._np_masks(masks, scores)
            from metrics import best_mask
            m = best_mask(masks, scores)
            return m, "ok", len(masks)
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:120]}"
            h, w = image_uint8.shape[:2]
            return np.zeros((h, w), dtype=bool), f"error:{msg}", 0


class MedSam3Adapter(BaseAdapter):
    """
    Medical SAM3（AIM-Research-Lab/Medical-SAM3，arXiv:2601.10880）。

    真实接口（已核实，别再按 Sam3Processor 直接调）：
    - 仓库 inference/sam3_inference.py 里的 SAM3Model 类封装好了一切：
          m = SAM3Model(confidence_threshold=0.1, device="cuda", checkpoint_path=...)
          state = m.encode_image(rgb_uint8)          # (H,W,3) uint8 ndarray
          mask  = m.predict_text(state, prompt)      # 返回 (H,W) uint8 或 None
    - checkpoint 可选：不传则 load_from_HF=True 用默认 SAM3；
      传则按 Medical-SAM3 自定义 ckpt 格式加载（类内部会处理 'detector.' 前缀）。
    - 已实测其 predict_text 内部走 processor.set_text_prompt，返回的是已 argmax 的最佳 mask。
    """
    def __init__(self, checkpoint=None, device=None, repo_dir=None):
        self.name = "medsam3"
        self.checkpoint = _resolve_ckpt(checkpoint, "MEDSAM3_CHECKPOINT", "medsam3/checkpoint_2D.pt")
        self.device = device or C.DEVICE
        self.repo_dir = repo_dir or getattr(C, "MEDSAM3_REPO", None)
        self.model = None
        self._state_cache = OrderedDict()
        self._init_model()

    def _init_model(self):
        if self.repo_dir:
            r = Path(self.repo_dir)
            # 先切到 Medical-SAM3 自己的 sam3 包，再加 inference/（否则会读到别的仓库的 sam3）
            if r.exists():
                _use_repo(r, ("sam3",))
            if str(r / "inference") not in sys.path:
                sys.path.insert(0, str(r / "inference"))
        import sam3_inference
        # 上游 bug（AIM-Research-Lab/Medical-SAM3 main 的 inference/sam3_inference.py）：
        # load_model() 里用了未定义的全局 SAM3_ROOT 拼 bpe 路径
        # （SAM3_ROOT / "assets" / "bpe_simple_vocab_16e6.txt.gz"），原样跑必抛
        # NameError: name 'SAM3_ROOT' is not defined。该仓库的 assets/ 就在仓库根目录下，
        # 这里把 SAM3_ROOT 补成仓库根（本地 /root/autodl-tmp/Medical-SAM3）。
        if self.repo_dir and getattr(sam3_inference, "SAM3_ROOT", None) is None:
            sam3_inference.SAM3_ROOT = Path(self.repo_dir).resolve()
        SAM3Model = sam3_inference.SAM3Model
        # confidence_threshold=0.0：与 Sam3Adapter 同口径，保留全部候选、
        # 由适配器取最高分 mask，避免 CT 上分数低于阈值被整批过滤成空。
        kwargs = dict(confidence_threshold=0.0, device=self.device)
        if self.checkpoint:
            kwargs["checkpoint_path"] = str(self.checkpoint)
        self.model = SAM3Model(**kwargs)
        # 立即加载（10 GB ckpt，约 1–2 分钟），出错在启动时暴露而不是每例静默 error
        self.model.load_model()

    def _get_state(self, rgb):
        """取图像编码后的 state；同一切片命中缓存时不重跑 backbone。

        已核实 Medical-SAM3 源码：predict_text 每次先 reset_all_prompts(state)
        再 set_text_prompt，因此复用图像 state 不会残留上一个提示词。
        """
        if not _cache_enabled():
            return self.model.encode_image(rgb), None
        key = _image_key(rgb)
        state = self._state_cache.get(key)
        if state is not None:
            self._state_cache.move_to_end(key)
            return state, key
        state = self.model.encode_image(rgb)
        self._state_cache[key] = state
        while len(self._state_cache) > _cache_size():
            self._state_cache.popitem(last=False)
        return state, key

    def predict(self, image_uint8, prompt_text):
        rgb = _to_rgb(image_uint8)
        h, w = rgb.shape[:2]
        key = None
        try:
            state, key = self._get_state(rgb)
            pred = self.model.predict_text(state, str(prompt_text))
            if pred is None or not np.any(pred):
                return np.zeros((h, w), dtype=bool), "empty", 0
            m = np.squeeze(pred).astype(bool)
            if m.shape != (h, w):
                from PIL import Image
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h))) > 0
            return m, "ok", 1
        except Exception as e:
            if key is not None:
                self._state_cache.pop(key, None)   # 出错的 state 不复用
            msg = f"{type(e).__name__}: {str(e)[:120]}"
            return np.zeros((h, w), dtype=bool), f"error:{msg}", 0

    supports_box = True

    def predict_box(self, image_uint8, box_xyxy, prompt_text=None):
        """框提示。已核实（2026-12-18）Medical-SAM3/inference/sam3_inference.py：
        SAM3Model.predict_box(state, bbox=(xmin,ymin,xmax,ymax) 像素, img_size=(H,W))，
        bbox 是像素 xyxy；无文本。若要 文本+框，则走其 processor（set_text_prompt 后再
        add_geometric_prompt，盒子需转成归一化 cxcywh）—— 注意 predict_box 内部会
        reset_all_prompts，会把文本清掉，所以文本+框不能直接用 predict_box。
        """
        try:
            if image_uint8.ndim == 2:
                rgb = np.stack([image_uint8] * 3, axis=-1)
            else:
                rgb = image_uint8
            rgb = rgb.astype(np.uint8)
            h, w = rgb.shape[:2]
            state = self.model.encode_image(rgb)

            if not prompt_text:
                bbox = tuple(int(round(float(v))) for v in box_xyxy)
                pred = self.model.predict_box(state, bbox, (h, w))
                if pred is None:
                    return np.zeros((h, w), dtype=bool), "empty", 0
                m = np.squeeze(pred).astype(bool)
                if m.shape != (h, w):
                    from PIL import Image as _I
                    m = np.asarray(_I.fromarray(m.astype(np.uint8) * 255).resize((w, h))) > 0
                return m, "ok", 1

            # 文本 + 框
            self.model.processor.set_text_prompt(state=state, prompt=str(prompt_text))
            x1, y1, x2, y2 = [float(v) for v in box_xyxy]
            from sam3.model.box_ops import box_xywh_to_cxcywh
            from sam3.visualization_utils import normalize_bbox
            import torch
            bw, bh = x2 - x1, y2 - y1
            cxcywh = box_xywh_to_cxcywh(torch.tensor([x1, y1, bw, bh], dtype=torch.float32).view(1, 4))
            norm_box = normalize_bbox(cxcywh, w, h).flatten().tolist()
            out = self.model.processor.add_geometric_prompt(state=state, box=norm_box, label=True)
            masks, scores = out.get("masks"), out.get("scores")
            if masks is None or len(masks) == 0:
                return np.zeros((h, w), dtype=bool), "empty", 0
            masks, scores = _tensors_to_np(masks, scores)
            from metrics import best_mask
            m = np.squeeze(best_mask(masks, scores)).astype(bool)
            if m.shape != (h, w):
                from PIL import Image as _I
                m = np.asarray(_I.fromarray(m.astype(np.uint8) * 255).resize((w, h))) > 0
            return m, "ok", len(masks)
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:120]}"
            return np.zeros(image_uint8.shape[:2], dtype=bool), f"error:{msg}", 0


class JoeyMedSam3Adapter(BaseAdapter):
    """
    MedSAM3-v1（Joey-S-Liu / 港科大广州，arXiv:2511.19046）。

    已核实（2026-12-20 读 infer_sam.py 源码）：
    - 官方推理类 SAM3LoRAInference(config_path, weights_path, resolution=1008,
      detection_threshold=0.5, nms_iou_threshold=0.5)；
      predict(image_path, [prompt]) → {0: {'masks': bool [N,H,W], 'scores': [N], ...}}；
      内部是官方 build_sam3_image_model + apply_lora_to_model + load_lora_weights。
    - 原脚本写死 load_from_HF=True（会去 HF 下底模）且 bpe_path 用相对路径
      "sam3/assets/..."（依赖 cwd）；本适配器构造时临时 monkeypatch：
      固定 checkpoint_path=weights/sam3/sam3.pt、load_from_HF=False、bpe_path=None
      （交给已安装 sam3 包内的默认资源）。
    - 模型只初始化一次；每条提示词调一次 predict 取原始 bool mask（不再走可视化 png）。

    使用前置：仓库在 /root/autodl-tmp/MedSAM3，LoRA 权重在
    /root/autodl-tmp/MedSAM3_weights/best_lora_weights.pt，SAM3 底模在
    weights/sam3/sam3.pt。可用 config.JOEY_REPO / config.JOEY_WEIGHTS 覆盖默认位置。
    """
    name = "joey_medsam3"
    DEFAULT_REPO = "/root/autodl-tmp/MedSAM3"
    DEFAULT_WEIGHTS = "/root/autodl-tmp/MedSAM3_weights/best_lora_weights.pt"
    CONFIG = "configs/full_lora_config.yaml"
    RESOLUTION = 1008
    THRESHOLD = 0.0    # 官方默认 0.5；CT 低分候选会被全过滤成空，与 SAM3/MedSAM3 同口径保留全部
    NMS_IOU = 0.5

    def __init__(self, checkpoint=None, device=None):
        repo = Path(getattr(C, "JOEY_REPO", None) or self.DEFAULT_REPO)
        if not (repo / "infer_sam.py").exists():
            raise FileNotFoundError(
                f"找不到 {repo / 'infer_sam.py'}（Joey-S-Liu/MedSAM3 仓库）；"
                f"请确认已 clone 到 {repo}，或在 config.JOEY_REPO 里指定。"
            )
        self.repo = repo
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        w = checkpoint or getattr(C, "JOEY_WEIGHTS", None) or self.DEFAULT_WEIGHTS
        if not Path(w).exists():
            raise FileNotFoundError(f"找不到 LoRA 权重 {w}（或 config.JOEY_WEIGHTS）")
        self.weights = str(w)
        self.base_ckpt = _resolve_ckpt(None, "SAM3_CHECKPOINT", "sam3/sam3.pt")
        self._tmpdir = Path(tempfile.mkdtemp(prefix="joey_medsam3_"))
        self._img_path = self._tmpdir / "img.png"
        self._img_key = None
        self._init_model(device)

    def _init_model(self, device=None):
        _use_repo(self.repo, ("sam3",))      # 切到 MedSAM3 自带的 sam3 包
        import inspect
        import infer_sam  # 来自 MedSAM3 仓库根目录

        orig_build = infer_sam.build_sam3_image_model
        base_ckpt = self.base_ckpt
        # Joey 仓库里没有 assets/ 词表（默认路径 <repo>/assets/bpe_simple_vocab_16e6.txt.gz
        # 不存在，会 FileNotFoundError）。bpe 是 CLIP 通用词表，与权重无关，直接借用
        # 本地已存在的任一份：config.SAM3_BPE > 原生 sam3 仓库 > 本仓库 > 其他仓库。
        bpe = getattr(C, "SAM3_BPE", None)
        bpe = str(bpe) if bpe and Path(bpe).exists() else None
        if bpe is None:
            for cand in (
                self.repo / "assets" / "bpe_simple_vocab_16e6.txt.gz",
                self.repo / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz",
                Path("/root/autodl-tmp/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
                Path("/root/autodl-tmp/Medical-SAM3/assets/bpe_simple_vocab_16e6.txt.gz"),
                Path("/root/autodl-tmp/Medical-SAM3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
            ):
                if cand.exists():
                    bpe = str(cand)
                    break
        if bpe is None:
            raise FileNotFoundError(
                "找不到 bpe_simple_vocab_16e6.txt.gz（Joey 仓库未自带词表）；"
                "请确认 /root/autodl-tmp/sam3/sam3/assets/ 下存在，或在 config.SAM3_BPE 指定。"
            )
        has_bpe_param = "bpe_path" in inspect.signature(orig_build).parameters

        def _build_local(**kw):
            kw["load_from_HF"] = False
            if has_bpe_param:
                kw["bpe_path"] = bpe      # 显式绝对路径，绕开默认的 <repo>/assets 缺失
            if base_ckpt:
                kw["checkpoint_path"] = base_ckpt
            return orig_build(**kw)

        infer_sam.build_sam3_image_model = _build_local
        try:
            self.inferencer = infer_sam.SAM3LoRAInference(
                config_path=str(self.repo / self.CONFIG),
                weights_path=self.weights,
                resolution=self.RESOLUTION,
                detection_threshold=self.THRESHOLD,
                nms_iou_threshold=self.NMS_IOU,
                device=str(device or getattr(C, "DEVICE", "cuda")),
            )
        finally:
            infer_sam.build_sam3_image_model = orig_build

    def _image_path_for(self, rgb):
        """同一切片复用已存的临时 png。"""
        key = _image_key(rgb)
        if key != self._img_key:
            from PIL import Image
            Image.fromarray(rgb, mode="RGB").save(self._img_path)
            self._img_key = key
        return str(self._img_path)

    supports_box = False

    def predict(self, image_uint8, prompt_text):
        import contextlib
        import io
        h, w = image_uint8.shape[:2]
        try:
            rgb = _to_rgb(image_uint8)
            path = self._image_path_for(rgb)
            # 与 Sam3Adapter 同口径：包 bf16 autocast，避免 LoRA 层/底层权重 dtype 不一致
            import torch
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if torch.cuda.is_available() else contextlib.nullcontext()
            # 官方 infer_sam.predict 末尾直接 boxes.cpu().numpy() / scores.cpu().numpy()；
            # autocast 下它们是 bfloat16，numpy 不支持，抛 "Got unsupported ScalarType BFloat16"
            # （2026-12-20 实测 100/100 error）。调用期间临时把 Tensor.numpy 包一层：bf16/fp16 先
            # 转 float32 再转 numpy，返回后立即还原。
            orig_numpy = torch.Tensor.numpy

            def _numpy_bf16_ok(self, *a, **k):
                if self.dtype in (torch.bfloat16, torch.float16):
                    return orig_numpy(self.float(), *a, **k)
                return orig_numpy(self, *a, **k)

            torch.Tensor.numpy = _numpy_bf16_ok
            try:
                with contextlib.redirect_stdout(io.StringIO()), amp:   # 屏蔽官方脚本逐条 print
                    res = self.inferencer.predict(path, [str(prompt_text)])
            finally:
                torch.Tensor.numpy = orig_numpy
            r = res.get(0) or {}
            masks = r.get("masks")
            scores = r.get("scores")
            if masks is None or len(masks) == 0:
                return np.zeros((h, w), dtype=bool), "empty", 0
            masks = np.asarray(masks)
            if masks.ndim == 2:
                masks = masks[None]
            scores = np.asarray(scores) if scores is not None else None
            if scores is not None and len(scores) == len(masks):
                idx = int(np.argmax(scores))
            else:
                idx = 0
            m = masks[idx].astype(bool)
            if m.shape != (h, w):
                from PIL import Image
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h))) > 0
            return m, "ok", int(len(masks))
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:120]}"
            return np.zeros((h, w), dtype=bool), f"error:{msg}", 0


class MockAdapter(BaseAdapter):
    """
    自检用：不加载模型，返回带噪声的假 mask。
    - 英文词命中 "nodule/lesion" 或中文 "结节/病灶" => 高 IoU
    - "tumor/肿瘤" => 故意返回空（模拟 Xu 等 0% 的势差）
    - 其余 => 中等噪声 mask
    """
    name = "mock"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _gt_from_cache(image_uint8):
        # 自检时用一个阈值近似"病灶"：亮度显著高于肺野的区域
        return image_uint8 > np.percentile(image_uint8, 97)

    def predict(self, image_uint8, prompt_text):
        gt = self._gt_from_cache(image_uint8)
        h, w = gt.shape
        p = str(prompt_text).lower()
        zero_words = ("tumor", "肿瘤")
        if any(w in p for w in zero_words):
            return np.zeros((h, w), dtype=bool), "empty", 0
        if any(w in p for w in ("nodule", "lesion", "结节", "病灶")):
            shift = self.rng.integers(-2, 3, size=2)
            m = np.roll(gt, shift, axis=(0, 1))
            return m, "ok", 1
        noise = self.rng.random((h, w)) > 0.995
        return (gt & noise) | noise, "ok", 1

    supports_box = True

    def predict_box(self, image_uint8, box_xyxy, prompt_text=None):
        """自检用：框提示给一个高 IoU 的 mask（模拟"定位已给出"的上限）。"""
        h, w = image_uint8.shape[:2]
        gt = self._gt_from_cache(image_uint8)
        shift = self.rng.integers(-1, 2, size=2)
        return np.roll(gt, shift, axis=(0, 1)), "ok", 1


def build_adapter(name=None):
    name = (name or C.MODEL).lower()
    if name == "mock":
        return MockAdapter()
    if name == "sam3":
        return Sam3Adapter(name="sam3")
    if name == "medsam3":
        return MedSam3Adapter()
    if name in ("joey_medsam3", "medsam3_v1"):
        return JoeyMedSam3Adapter()
    raise ValueError(
        f"未知模型: {name}（可选 mock / sam3 / medsam3 / joey_medsam3）"
    )
