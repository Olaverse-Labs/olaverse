"""PurpleMIST: a System One decision model (Choice / Noul / Score) on a Qwen3.5-family backbone.

One forward pass per state. All questions about the state share the sequence:

    Decide using only the state.

    State:
    <state>

    Question 1 (choice): <instructions>
    Options:
    1. <key>: <description>          <- option position (last token of the line)
    2. ...
    Answer:                           <- answer position (last token)

Each option's logit is a scaled dot product between projections of the answer hidden state and the option
hidden state (a pointer head), so any number of options works and the score depends on the option text.
noul questions are asked as two options, "yes" and "no".

Vision (2.0): a state can include images (trained with one; several are placed one after another). Their tokens
sit right after "State:" and before any state text:

    State:
    <|vision_start|><|image_pad|> x N<|vision_end|>
    <state text, optional>

The backbone is then Qwen3.5's full multimodal model (vision encoder + text model); text-only checkpoints (1.0) load
and run exactly as before.

Block attention (2.0, `attention: "block"` in purplemist_config.json): the full-attention layers use a two-block mask.
The prefix (header, image, state) is causal and never sees the questions, so its encoding is the same whatever is
asked; every question token sees the whole prefix and the whole question block, so a question is read with its
options. The Gated DeltaNet layers stay causal. Training and inference must use the same attention.
"""
from __future__ import annotations

import base64
import io
import json
import math
import random
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

HEADER = "Decide using only the state.\n\nState:\n"
KIND_LABEL = {"choice": "choice", "noul": "yes/no", "score": "score, lowest level first"}
NOUL_OPTIONS = ["yes", "no"]
MAX_OPTION_TOKENS = 64
DEFAULTS = {"max_len": 2048, "proj_dim": 1024, "image_max_tokens": 1024, "image_min_tokens": 64}


# ---------------------------------------------------------------- formatting / tokenization

def _state_text(state) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


@dataclass
class Encoded:
    input_ids: list
    ans_pos: list = field(default_factory=list)      # per question: token index of "Answer:"
    opt_pos: list = field(default_factory=list)      # per option: token index of its line end
    opt_q: list = field(default_factory=list)        # per option: question index
    n_opts: list = field(default_factory=list)       # per question: number of options
    kept: list = field(default_factory=list)         # indices of questions that fitted
    prefix_len: int = 0                              # tokens before the first question (header, image, state)


def encode(tok, state, questions: list[dict], max_len: int = 2048, truncate: bool = True,
           image_tokens: int = 0, vision_ids: tuple | None = None) -> Encoded:
    """questions: [{"kind", "instructions", "options": [...], "option_desc": [...]}] (noul: options ignored).

    Questions are added in order until the budget runs out. truncate=True (training and default inference): the
    state is cut from the end, and long option lines are capped, to make room. truncate=False: nothing is shortened;
    questions that do not fit beside the whole state are left out of `kept` (the caller asks them in a later pass or
    declines them). Returns token ids and the positions the head reads.
    image_tokens > 0: an image of that many tokens goes before the state text (vision_ids = (start, pad, end) token
    ids); a list of counts puts several images there, in order. Images are never truncated.
    """
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    q_blocks = []
    for qi, q in enumerate(questions):
        kind = q["kind"]
        opts = NOUL_OPTIONS if kind == "noul" else list(q["options"])
        descs = [""] * 2 if kind == "noul" else list(q.get("option_desc") or [""] * len(opts))
        ids = enc(f"\n\nQuestion {qi + 1} ({KIND_LABEL[kind]}): {q['instructions']}\nOptions:")
        ends = []
        for j, (o, d) in enumerate(zip(opts, descs)):
            line = enc(f"\n{j + 1}. {o}" + (f": {d}" if d else ""))
            if truncate:
                line = line[:MAX_OPTION_TOKENS]
            ids += line
            ends.append(len(ids) - 1)
        ids += enc("\nAnswer:")
        q_blocks.append((qi, ids, ends, len(ids) - 1))
    head = enc(HEADER)
    for n_img in ([image_tokens] if isinstance(image_tokens, int) else image_tokens):   # one block per image, in order
        if n_img:
            vs, pad, ve = vision_ids
            head = head + [vs] + [pad] * n_img + [ve] + enc("\n")
    budget = max_len - len(head) - 8
    st = _state_text(state) if state not in (None, "") else ""
    full_state = enc(st) if st else []
    reserve = min(16, len(full_state)) if truncate else len(full_state)   # keep a little state; else all of it
    chosen, used = [], 0
    for b in q_blocks:
        if used + len(b[1]) > budget - reserve:
            break
        chosen.append(b); used += len(b[1])
    state_ids = full_state[: max(min(16, len(full_state)), budget - used)] if truncate else full_state
    out = Encoded(input_ids=head + state_ids, prefix_len=len(head) + len(state_ids))
    for qi, ids, ends, ans in chosen:
        off = len(out.input_ids)
        out.input_ids += ids
        out.ans_pos.append(off + ans)
        out.opt_pos += [off + e for e in ends]
        out.opt_q += [len(out.kept)] * len(ends)
        out.n_opts.append(len(ends))
        out.kept.append(qi)
    return out


def to_options_target(kind: str, target: list) -> list:
    """Unified target over the question's options (noul [p] -> [p, 1 - p])."""
    if kind == "noul":
        p = float(target[0])
        return [p, 1.0 - p]
    t = [max(0.0, float(x)) for x in target]
    s = sum(t)
    return [x / s for x in t] if s > 0 else [1.0 / len(t)] * len(t)


def as_question(kind: str, instructions: str, options=None, option_desc=None) -> dict:
    """Normalised question used for training, evaluation and inference alike. Score levels carry their level
    number in the description, so their order survives shuffling."""
    if kind == "noul":
        return {"kind": kind, "instructions": instructions, "options": list(NOUL_OPTIONS), "option_desc": ["", ""]}
    options = [str(o) for o in options]
    desc = [str(d) if d else "" for d in (option_desc if option_desc is not None else [""] * len(options))]
    if kind == "score":
        desc = [f"level {i}" + (f", {d}" if d and d != options[i] else "") for i, d in enumerate(desc)]
    return {"kind": kind, "instructions": instructions, "options": options, "option_desc": desc}


def shuffle_options(q: dict, target: list, rng: random.Random):
    """Permute choice/score options (and target) so position carries no signal."""
    if q["kind"] == "noul":
        return q, target
    perm = list(range(len(q["options"]))); rng.shuffle(perm)
    q2 = dict(q, options=[q["options"][i] for i in perm], option_desc=[q["option_desc"][i] for i in perm])
    return q2, [target[i] for i in perm]


def bucket_len(n: int, b: int = 128) -> int:
    """n rounded up to a multiple of b; above 4,096 tokens, to 1/16 of the next power of two (at most ~6% padding),
    so long sequences fall into a few dozen shapes instead of one per 128 tokens."""
    if n > 4096:
        b = max(b, (1 << (n - 1).bit_length()) // 16)
    return -(-n // b) * b


class ImageCodec:
    """Images -> (pixel_values, grid_thw, n_tokens) with Qwen3.5's image processor, capped at max_tokens tokens
    (each token covers 32 x 32 pixels after resizing)."""

    def __init__(self, processor, max_tokens: int = DEFAULTS["image_max_tokens"],
                 min_tokens: int = DEFAULTS["image_min_tokens"]):
        self.proc = processor.image_processor
        self.tok = processor.tokenizer
        self.unit = self.proc.patch_size * self.proc.merge_size              # 32 px per token side
        self.max_px, self.min_px = max_tokens * self.unit ** 2, min_tokens * self.unit ** 2
        self.vision_ids = tuple(self.tok.convert_tokens_to_ids(t) for t in
                                ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))

    @staticmethod
    def load(image):
        """A path, bytes, base64 string, data URL or PIL image -> RGB PIL image."""
        from PIL import Image
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, (bytes, bytearray)):
            return Image.open(io.BytesIO(image)).convert("RGB")
        if isinstance(image, str) and (image.startswith("data:") or len(image) > 512):
            return Image.open(io.BytesIO(base64.b64decode(image.split(",", 1)[-1]))).convert("RGB")
        return Image.open(image).convert("RGB")

    def n_tokens(self, image) -> int:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        w, h = self.load(image).size
        h2, w2 = smart_resize(h, w, factor=self.unit, min_pixels=self.min_px, max_pixels=self.max_px)
        return (h2 // self.unit) * (w2 // self.unit)

    def __call__(self, image):
        out = self.proc(images=[self.load(image)], return_tensors="pt",
                        size={"shortest_edge": self.min_px, "longest_edge": self.max_px})
        grid = out["image_grid_thw"]
        return out["pixel_values"], grid, int(grid.prod() // self.proc.merge_size ** 2)


def collate(batch: list[dict], pad_id: int, bucket: int = 0, n_rows: int = 0, images: ImageCodec | None = None,
            image_root: str = ""):
    """batch items: input_ids, ans_pos, opt_pos, opt_q, n_opts, (target). Right-padded.

    bucket > 0 pads the length up to a multiple of `bucket`, and n_rows adds filler rows, so batch shapes come
    from a small fixed set (kernels that compile per shape, like the Gated DeltaNet backward, compile once).
    Filler rows attend to a single pad token (never a fully masked row) and are never read by the head."""
    L = max(len(b["input_ids"]) for b in batch)
    if bucket:
        L = bucket_len(L, bucket)
    R = max(len(batch), n_rows)
    ids = torch.full((R, L), pad_id, dtype=torch.long)
    att = torch.zeros((R, L), dtype=torch.long)
    att[len(batch):, 0] = 1
    pre = torch.ones(R, dtype=torch.int32)              # filler rows: a single prefix token
    sl = torch.ones(R, dtype=torch.int32)
    ans, opt, opt_q, n_opts, tgt = [], [], [], [], []
    q_off = 0
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"]); att[i, :n] = 1
        sl[i] = n
        pre[i] = b.get("prefix_len") or n                # unknown boundary: all prefix = plain causal (1.0)
        ans += [(i, p) for p in b["ans_pos"]]
        opt += [(i, p) for p in b["opt_pos"]]
        opt_q += [q_off + q for q in b["opt_q"]]
        n_opts += list(b["n_opts"])
        if "target" in b:
            tgt += list(b["target"])
        q_off += len(b["ans_pos"])
    out = {"input_ids": ids, "attention_mask": att, "ans_pos": torch.tensor(ans, dtype=torch.long),
           "opt_pos": torch.tensor(opt, dtype=torch.long), "opt_q": torch.tensor(opt_q, dtype=torch.long),
           "n_opts": torch.tensor(n_opts, dtype=torch.long), "prefix_len": pre, "seq_len": sl}
    # images, in row order (the vision features fill the image tokens row by row)
    pix, grids = [], []
    for b in batch:
        if b.get("pixel_values") is not None:
            pix.append(torch.as_tensor(b["pixel_values"])); grids.append(torch.as_tensor(b["image_grid_thw"]).view(-1, 3))
        elif b.get("image"):
            if images is None:
                raise ValueError("batch has images but no ImageCodec was given")
            pv, grid, n = images(f"{image_root}/{b['image']}" if image_root else b["image"])
            if n != b.get("n_image_tokens", n):
                raise ValueError(f"image {b['image']}: {n} tokens, encoded with {b['n_image_tokens']}")
            pix.append(pv); grids.append(grid)
    if pix:
        img_id = images.vision_ids[1] if images is not None else batch[0]["image_token_id"]
        out["pixel_values"] = torch.cat(pix)
        out["image_grid_thw"] = torch.cat(grids)
        out["mm_token_type_ids"] = (ids == img_id).int()
    if tgt:
        out["target"] = torch.tensor(tgt, dtype=torch.float32)
    return out


def dense(values: torch.Tensor, opt_q: torch.Tensor, n_opts: torch.Tensor, fill: float):
    """Flat per-option values -> [n_questions, max_options] (padded with `fill`) and a validity mask."""
    Q, M = len(n_opts), int(n_opts.max())
    slot = torch.arange(len(opt_q), device=opt_q.device) - torch.repeat_interleave(
        torch.cumsum(n_opts, 0) - n_opts, n_opts)
    out = torch.full((Q, M), fill, dtype=values.dtype, device=values.device)
    out[opt_q, slot] = values
    mask = torch.zeros((Q, M), dtype=torch.bool, device=values.device)
    mask[opt_q, slot] = True
    return out, mask


# ---------------------------------------------------------------- block attention

BLOCK_ATTN = "purplemist_block"


def _varlen(q, k, v, cu_q, cu_k, max_q, max_k, causal: bool, scale: float):
    """Variable-length attention over packed sequences ([T, H, D], cumulative offsets). CUDA: PyTorch's varlen
    FlashAttention (memory linear in length). CPU: one SDPA call per sequence (tests)."""
    if q.is_cuda:
        from torch.nn.attention.varlen import varlen_attn
        return varlen_attn(q, k, v, cu_q, cu_k, max_q, max_k, scale=scale,
                           window_size=(-1, 0) if causal else (-1, -1), enable_gqa=k.shape[1] != q.shape[1])
    out = q.new_zeros(q.shape)
    for i in range(len(cu_q) - 1):
        a, b, c, d = int(cu_q[i]), int(cu_q[i + 1]), int(cu_k[i]), int(cu_k[i + 1])
        if b == a:
            continue
        o = F.scaled_dot_product_attention(q[a:b].transpose(0, 1), k[c:d].transpose(0, 1), v[c:d].transpose(0, 1),
                                           is_causal=causal, scale=scale, enable_gqa=k.shape[1] != q.shape[1])
        out[a:b] = o.transpose(0, 1)
    return out


def block_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0,
                    pm_prefix_len=None, pm_seq_len=None, **_):
    """Two-block attention for the full-attention layers. query [B, H, T, D], key/value [B, Hkv, T, D] (right-padded
    rows). Prefix tokens (< pm_prefix_len) attend causally within the prefix; question tokens (pm_prefix_len ..
    pm_seq_len) attend to the whole prefix and every question token, in both directions. Returns [B, T, H, D]."""
    B, H, T, D = query.shape
    dev = query.device
    if pm_prefix_len is None:                     # no boundary given: plain causal attention
        pm_prefix_len = torch.full((B,), T, dtype=torch.int32, device=dev)
    pre = pm_prefix_len.to(dev, torch.int32)
    sl = (pm_seq_len if pm_seq_len is not None else torch.full((B,), T)).to(dev, torch.int32)
    pre = torch.minimum(pre, sl)
    scale = scaling if scaling is not None else D ** -0.5
    q, k, v = (x.transpose(1, 2).reshape(B * T, x.shape[1], D) for x in (query, key, value))
    pos = torch.arange(T, device=dev)
    row = torch.arange(B, device=dev)[:, None] * T
    in_pre = pos[None] < pre[:, None]
    in_suf = (pos[None] >= pre[:, None]) & (pos[None] < sl[:, None])
    in_all = pos[None] < sl[:, None]
    i_pre, i_suf, i_all = (row + pos[None])[in_pre], (row + pos[None])[in_suf], (row + pos[None])[in_all]
    cu = lambda n: F.pad(torch.cumsum(n, 0, dtype=torch.int32), (1, 0))
    n_pre, n_suf, n_all = pre, sl - pre, sl
    out = q.new_zeros(q.shape)
    out[i_pre] = _varlen(q[i_pre], k[i_pre], v[i_pre], cu(n_pre), cu(n_pre), int(n_pre.max()), int(n_pre.max()),
                         True, scale)
    if int(n_suf.max()) > 0:
        out[i_suf] = _varlen(q[i_suf], k[i_all], v[i_all], cu(n_suf), cu(n_all), int(n_suf.max()), int(n_all.max()),
                             False, scale)
    return out.view(B, T, H, D), None


def block_mask_dense(prefix_len, seq_len, T: int) -> torch.Tensor:
    """The same mask as a dense boolean [B, 1, T, T] (True = may attend). Reference for tests; O(T^2) memory."""
    pos = torch.arange(T)
    i, j = pos[:, None], pos[None, :]
    m = []
    for p, n in zip(prefix_len.tolist(), seq_len.tolist()):
        p = min(p, n)
        q_suf, k_suf = i >= p, j >= p
        ok = (j < n) & ((~q_suf & ~k_suf & (j <= i)) | (q_suf & (i < n)))
        ok[n:, 0] = True                                  # padded queries: one key, never read
        m.append(ok)
    return torch.stack(m)[:, None]


def register_block_attention():
    from transformers import AttentionInterface
    AttentionInterface.register(BLOCK_ATTN, block_attention)


register_block_attention()


# ---------------------------------------------------------------- model

class PointerHead(nn.Module):
    def __init__(self, hidden: int, proj: int = 1024):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.q = nn.Linear(hidden, proj)
        self.k = nn.Linear(hidden, proj)
        self.scale = proj ** -0.5
        nn.init.normal_(self.q.weight, std=hidden ** -0.5); nn.init.zeros_(self.q.bias)
        nn.init.normal_(self.k.weight, std=hidden ** -0.5); nn.init.zeros_(self.k.bias)

    def forward(self, h_ans, h_opt, opt_q):
        qa = self.q(self.norm(h_ans))
        ko = self.k(self.norm(h_opt))
        return (qa[opt_q] * ko).sum(-1) * self.scale


class PurpleMIST(nn.Module):
    def __init__(self, backbone: nn.Module, hidden: int, proj: int = 1024, block: bool = False):
        super().__init__()
        self.backbone = backbone
        self.head = PointerHead(hidden, proj)
        self.block = block             # two-block attention: the boundaries go to every full-attention layer

    def forward(self, input_ids, attention_mask, ans_pos, opt_pos, opt_q, pixel_values=None, image_grid_thw=None,
                mm_token_type_ids=None, prefix_len=None, seq_len=None, **_):
        kw = {}
        if pixel_values is not None:   # vision backbone only
            kw = {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw, "mm_token_type_ids": mm_token_type_ids}
        if self.block:
            kw.update(pm_prefix_len=prefix_len, pm_seq_len=seq_len)
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kw).last_hidden_state
        h_ans = h[ans_pos[:, 0], ans_pos[:, 1]].float()
        h_opt = h[opt_pos[:, 0], opt_pos[:, 1]].float()
        return self.head(h_ans, h_opt, opt_q)          # one logit per option


def soft_ce(logits, target, opt_q, n_opts):
    """Mean over questions of -sum_i t_i log softmax(logits)_i within each question."""
    lg, mask = dense(logits, opt_q, n_opts, float("-inf"))
    tg, _ = dense(target, opt_q, n_opts, 0.0)
    logp = torch.log_softmax(lg, -1).masked_fill(~mask, 0.0)
    return -(tg * logp).sum(-1).mean()


def load_backbone(base: str, dtype=torch.bfloat16, device=None, attn: str | None = None, vision: bool = False,
                  block: bool = False):
    """Backbone from a Qwen3.5-family checkpoint, LM head dropped. vision=False: the text model only (1.0).
    vision=True: the full multimodal model (vision encoder + text model), which takes images.
    block=True: the text model's full-attention layers use block_attention (the vision encoder keeps `attn`/sdpa)."""
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoModel
    cfg = AutoConfig.from_pretrained(base)
    kw = {"dtype": dtype}
    if block:
        if getattr(cfg, "vision_config", None) is not None:
            kw["attn_implementation"] = {"text_config": BLOCK_ATTN, "vision_config": attn or "sdpa"}
        else:
            kw["attn_implementation"] = BLOCK_ATTN
    elif attn:
        kw["attn_implementation"] = attn
    if vision:
        if getattr(cfg, "vision_config", None) is None:
            raise ValueError(f"{base} has no vision encoder")
        backbone = AutoModel.from_pretrained(base, **kw)      # Qwen3_5Model: .visual + .language_model
        hidden = cfg.text_config.hidden_size
    elif getattr(cfg, "vision_config", None) is not None:
        full = AutoModelForImageTextToText.from_pretrained(base, **kw)
        backbone = full.model.language_model
        hidden = cfg.text_config.hidden_size
        del full
    else:
        backbone = AutoModel.from_pretrained(base, **kw)
        hidden = cfg.hidden_size
    if device is not None:
        backbone = backbone.to(device)
    return backbone, hidden


def load_trained(ckpt: str, dtype=torch.bfloat16, device=None):
    """Load a trained PurpleMIST checkpoint directory of any kind:
    "adapter" (LoRA on cfg["base_model"]), "full" (full fine-tune) or "merged" (LoRA folded into the weights)."""
    cfg = json.load(open(f"{ckpt}/purplemist_config.json"))
    vision = bool(cfg.get("vision", False))
    block = cfg.get("attention", "causal") == "block"
    if cfg.get("backbone", "adapter") == "adapter":
        from peft import PeftModel
        backbone, hidden = load_backbone(cfg["base_model"], dtype=dtype, vision=vision, block=block)
        backbone = PeftModel.from_pretrained(backbone, ckpt)
    else:
        backbone, hidden = load_backbone(ckpt, dtype=dtype, vision=vision, block=block)
    model = PurpleMIST(backbone, hidden, cfg["proj_dim"], block=block)
    model.head.load_state_dict(torch.load(f"{ckpt}/head.pt", map_location="cpu"))
    if device is not None:
        model.to(device)
    model.head.float()
    return model, cfg


# ---------------------------------------------------------------- inference

class Decider:
    """Load a trained PurpleMIST and answer typed questions.

    >>> d = Decider.from_pretrained("olaverse/PurpleMIST-1.0", device="cuda")
    >>> d.decide({"ticket": "I was charged twice, refund me"},
    ...          {"team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "payments", "tech": None}},
    ...           "refund": {"type": "noul", "instructions": "The customer asks for money back."}})
    """

    def __init__(self, model: PurpleMIST, tok, temps: dict, max_len: int, device, truncate: bool = True,
                 images: ImageCodec | None = None, image_temps: dict | None = None):
        self.model, self.tok, self.temps, self.max_len, self.device = model.eval(), tok, temps, max_len, device
        self.truncate, self.images, self.image_temps = truncate, images, image_temps or temps

    @classmethod
    def from_pretrained(cls, repo: str, device: str = "cuda", dtype=None, max_len: int | None = None,
                        truncate: bool | None = None, image_max_tokens: int | None = None):
        """dtype: None uses the precision the model was calibrated in (`inference_dtype` in its config, else bf16).
        max_len: tokens per pass (default: the training length in the config: 2,048 for 1.0, 98,304 for 2.0).
        truncate: False never shortens the state or option text; a request that cannot fit raises ValueError
        ("maximum context length ...") instead. None: the config's setting (1.0 truncates, 2.0 never does).
        image_max_tokens: per-image token cap (one token = 32 x 32 px); default: the training cap in the config."""
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        import os
        d = repo if os.path.isdir(repo) else snapshot_download(repo, ignore_patterns=["adapter/*", "eval/*"])
        if dtype is None:
            dtype = getattr(torch, json.load(open(f"{d}/purplemist_config.json")).get("inference_dtype", "bfloat16"))
        model, cfg = load_trained(d, dtype=dtype, device=device)
        tok = AutoTokenizer.from_pretrained(d)
        images = None
        if cfg.get("vision"):
            from transformers import AutoProcessor
            images = ImageCodec(AutoProcessor.from_pretrained(d),
                                image_max_tokens or cfg.get("image_max_tokens", DEFAULTS["image_max_tokens"]),
                                cfg.get("image_min_tokens", DEFAULTS["image_min_tokens"]))
        if truncate is None:
            truncate = cfg.get("truncate", True)
        return cls(model, tok, cfg.get("temperature", {}), max_len or cfg.get("max_len", 2048), device, truncate,
                   images, cfg.get("temperature_image"))

    @staticmethod
    def _questions(questions: dict):
        out = []
        for qid, q in questions.items():
            kind, crit = q["type"], q.get("criteria") or {}
            if isinstance(crit, dict):
                opts, desc = list(crit), [v or "" for v in crit.values()]
            else:
                opts, desc = [str(i) for i in range(len(crit))], [str(c) for c in crit]
            ins = q.get("instructions", "")
            ins = ins if isinstance(ins, str) else json.dumps(ins, ensure_ascii=False)
            out.append((qid, as_question(kind, ins, opts, desc)))
        return out

    @torch.no_grad()
    def decide(self, state, questions: dict, image=None) -> dict:
        """image: optional path, bytes, base64 / data URL or PIL image (vision models only), or a list of them for
        several images (placed in order). state may be "" then."""
        qs = self._questions(questions)
        result, pending = {}, list(range(len(qs)))
        img = None
        if isinstance(image, (list, tuple)) and not image:
            image = None
        if image is not None:
            if self.images is None:
                raise ValueError("this model does not take images")
            coded = [self.images(x) for x in (image if isinstance(image, (list, tuple)) else [image])]
            img = {"pixel_values": torch.cat([c[0] for c in coded]), "image_grid_thw": torch.cat([c[1] for c in coded])}
            n_img = [c[2] for c in coded]
        temps = self.image_temps if img is not None else self.temps
        while pending:
            e = encode(self.tok, state, [qs[i][1] for i in pending], self.max_len, self.truncate,
                       image_tokens=n_img if img else 0, vision_ids=self.images.vision_ids if img else None)
            if not e.kept:
                raise ValueError(f"maximum context length is {self.max_len} tokens: the state with question "
                                 f"{qs[pending[0]][0]!r} does not fit (raise max_len)")
            b = collate([{**e.__dict__, **(img or {})}], self.tok.pad_token_id or 0, images=self.images)
            b = {k: v.to(self.device) for k, v in b.items()}
            logits = self.model(**b)
            lg, mask = dense(logits.float(), b["opt_q"], b["n_opts"], float("-inf"))
            for row, k in enumerate(e.kept):
                qid, q = qs[pending[k]]
                n = int(mask[row].sum())
                p = torch.softmax(lg[row, :n] / temps.get(q["kind"], 1.0), -1).tolist()
                if q["kind"] == "noul":
                    result[qid] = {"type": "noul", "noul": p[0]}
                elif q["kind"] == "choice":
                    probs = dict(zip(q["options"], p))
                    result[qid] = {"type": "choice", "choice": max(probs, key=probs.get), "probabilities": probs}
                else:
                    result[qid] = {"type": "score", "score": sum(i * x for i, x in enumerate(p)),
                                   "probabilities": {str(i): x for i, x in enumerate(p)}}
            pending = [pending[i] for i in range(len(pending)) if i not in set(e.kept)]
        return result
