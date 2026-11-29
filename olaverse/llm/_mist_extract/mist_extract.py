"""MIST-Extract: generative information extraction on Qwen3.5 (text and images), with a confidence for every field.

    >>> x = Extractor.from_pretrained("olaverse/MIST-Extract-1.0", device="cuda")
    >>> x.extract(template={"total": "number", "date": "date", "items": [{"name": "verbatim-string"}]},
    ...           image="receipt.jpg")
    {"data": {"total": 5250, "date": "2024-03-15", "items": [...]},
     "confidence": {"total": 0.99, "date": 0.97, "items": [{"name": 0.93}, ...]}}

Prompt (ChatML, as Qwen's own chat format):

    <|im_start|>system
    You extract information from documents into JSON that matches the template.<|im_end|>
    <|im_start|>user
    # Template:
    {template}
    # Instructions:            (only if given)
    {instructions}
    # Document:
    <|vision_start|><|image_pad|><|vision_end|>     (only if there is an image)
    {text}<|im_end|>
    <|im_start|>assistant
    {output JSON}<|im_end|>

The training loss covers only the assistant answer. A field's confidence is the lowest probability among the tokens
that spell its value, mapped through the calibration fitted on held-out data (`calibration` in
mist_extract_config.json: p' = sigmoid(a * logit(p) + b)).
"""
from __future__ import annotations

import base64
import io
import json
import math

import torch
from transformers import LogitsProcessor, LogitsProcessorList

SYSTEM = "You extract information from documents into JSON that matches the template."
MAX_IMAGE_TOKENS = 1280
UNIT = 32          # Qwen3.5: 16-px patches merged 2x2 -> one token per 32 x 32 pixels


def load_image(image):
    from PIL import Image
    if image is None or image == "":
        return None
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    if isinstance(image, str) and (image.startswith("data:") or len(image) > 512):
        return Image.open(io.BytesIO(base64.b64decode(image.split(",", 1)[-1]))).convert("RGB")
    return Image.open(image).convert("RGB")


def fit_image(img, max_tokens: int = MAX_IMAGE_TOKENS):
    """Downscale so the image is at most max_tokens vision tokens (keeps aspect ratio)."""
    if img is None:
        return None
    w, h = img.size
    budget = max_tokens * UNIT * UNIT
    if w * h > budget:
        s = math.sqrt(budget / (w * h)) * 0.97
        img = img.resize((max(UNIT, int(w * s)), max(UNIT, int(h * s))))
    return img


def prompt_text(template, text: str = "", instructions: str = "", has_image: bool = False) -> str:
    t = template if isinstance(template, str) else json.dumps(template, ensure_ascii=False)
    parts = [f"# Template:\n{t}"]
    if instructions:
        parts.append(f"# Instructions:\n{instructions}")
    doc = ("<|vision_start|><|image_pad|><|vision_end|>\n" if has_image else "") + (text or "")
    parts.append(f"# Document:\n{doc}")
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n" + "\n".join(parts) +
            "<|im_end|>\n<|im_start|>assistant\n")


class Collator:
    """Rows {template, text, image (path relative to image_root), instructions, output} -> a padded training batch."""

    def __init__(self, processor, image_root: str = "", max_image_tokens: int = MAX_IMAGE_TOKENS):
        self.p, self.root, self.max_img = processor, image_root, max_image_tokens
        tok = processor.tokenizer
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
        self.marker = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        self.img_id = tok.convert_tokens_to_ids("<|image_pad|>")

    def encode(self, row: dict) -> dict:
        img = fit_image(load_image(f"{self.root}/{row['image']}" if row.get("image") and self.root else row.get("image")),
                        self.max_img)
        text = prompt_text(row["template"], row.get("text", ""), row.get("instructions", ""), img is not None) + \
            row["output"] + "<|im_end|>"
        enc = self.p(text=[text], images=[img] if img is not None else None, return_tensors="pt")
        ids = enc["input_ids"][0]
        labels = torch.full_like(ids, -100)
        m, L = self.marker, len(self.marker)
        start = max(i + L for i in range(len(ids) - L + 1) if ids[i:i + L].tolist() == m)
        labels[start:] = ids[start:]
        out = {"input_ids": ids, "labels": labels}
        if img is not None:
            out["pixel_values"], out["image_grid_thw"] = enc["pixel_values"], enc["image_grid_thw"]
        return out

    def __call__(self, rows: list[dict]) -> dict:
        items = [self.encode(r) for r in rows]
        L = max(len(x["input_ids"]) for x in items)
        ids = torch.full((len(items), L), self.pad, dtype=torch.long)
        lab = torch.full((len(items), L), -100, dtype=torch.long)
        att = torch.zeros((len(items), L), dtype=torch.long)
        for i, x in enumerate(items):
            n = len(x["input_ids"])
            ids[i, :n], lab[i, :n], att[i, :n] = x["input_ids"], x["labels"], 1
        batch = {"input_ids": ids, "attention_mask": att, "labels": lab,
                 "mm_token_type_ids": (ids == self.img_id).int()}
        pix = [x for x in items if "pixel_values" in x]
        if pix:
            batch["pixel_values"] = torch.cat([x["pixel_values"] for x in pix])
            batch["image_grid_thw"] = torch.cat([x["image_grid_thw"] for x in pix])
        return batch


# ---------------------------------------------------------------- per-field confidence

def leaf_spans(s: str):
    """(path, start, end) for every primitive value in the JSON text s (strings without their quotes)."""
    out, i, stack = [], 0, []          # stack of [container, key-or-index]

    def path():
        return tuple(k for _, k in stack)

    def ws(i):
        while i < len(s) and s[i] in " \t\r\n":
            i += 1
        return i

    def value(i):
        i = ws(i)
        if i >= len(s):
            return i
        c = s[i]
        if c == "{":
            i = ws(i + 1)
            stack.append(["o", None])
            if i < len(s) and s[i] == "}":
                stack.pop(); return i + 1
            while i < len(s):
                i = ws(i)
                j = i + 1
                while j < len(s) and s[j] != '"':
                    j += 2 if s[j] == "\\" else 1
                stack[-1][1] = json.loads(s[i:j + 1])
                i = ws(j + 1) + 1               # ':'
                i = ws(value(i))
                if i < len(s) and s[i] == ",":
                    i += 1; continue
                stack.pop(); return i + 1        # '}'
            return i
        if c == "[":
            i = ws(i + 1)
            stack.append(["a", 0])
            if i < len(s) and s[i] == "]":
                stack.pop(); return i + 1
            while i < len(s):
                i = ws(value(i))
                if i < len(s) and s[i] == ",":
                    stack[-1][1] += 1; i += 1; continue
                stack.pop(); return i + 1
            return i
        if c == '"':
            j = i + 1
            while j < len(s) and s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            out.append((path(), i + 1, j)); return j + 1
        j = i
        while j < len(s) and s[j] not in ",]}\n\r\t ":
            j += 1
        out.append((path(), i, j)); return j

    try:
        value(0)
    except Exception:
        pass
    return out


def set_path(tree, path, val):
    for k in path[:-1]:
        tree = tree[k]
    if path:
        tree[path[-1]] = val


def calibrated(p: float, cal: dict | None) -> float:
    if not cal:
        return p
    p = min(max(p, 1e-6), 1 - 1e-6)
    z = cal.get("a", 1.0) * math.log(p / (1 - p)) + cal.get("b", 0.0)
    return 1 / (1 + math.exp(-z))


def confidence_tree(data, text: str, token_ends: list[int], token_probs: list[float], cal: dict | None = None):
    """Same shape as data, with each leaf replaced by the lowest probability of the tokens spelling it (calibrated)."""
    conf = json.loads(json.dumps(data))
    for path, a, b in leaf_spans(text):
        ps = [p for e, p, s0 in zip(token_ends, token_probs, [0] + token_ends[:-1]) if s0 < max(b, a + 1) and e > a]
        try:
            set_path(conf, path, round(calibrated(min(ps), cal), 4) if ps else None)
        except (KeyError, IndexError, TypeError):
            pass
    return conf


class _ChosenLogProb(LogitsProcessor):
    """Greedy decoding picks the argmax, so its log-prob is the max of the log-softmax. Keeps one number per row
    per step instead of the full vocabulary (output_scores needs batch x steps x 248k floats)."""
    def __init__(self):
        self.steps = []

    def __call__(self, input_ids, scores):
        self.steps.append(torch.log_softmax(scores.float(), -1).max(-1).values.cpu())
        return scores


class Extractor:
    def __init__(self, model, processor, calibration: dict | None = None, max_image_tokens: int = MAX_IMAGE_TOKENS,
                 device="cuda"):
        self.model, self.p, self.cal, self.max_img, self.device = model.eval(), processor, calibration, max_image_tokens, device
        self.p.tokenizer.padding_side = "left"

    @classmethod
    def from_pretrained(cls, repo: str, device: str = "cuda", dtype=torch.bfloat16):
        import os
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor
        d = repo if os.path.isdir(repo) else snapshot_download(repo, ignore_patterns=["adapter/*", "eval/*"])
        cfg = json.load(open(f"{d}/mist_extract_config.json")) if os.path.exists(f"{d}/mist_extract_config.json") else {}
        model = AutoModelForImageTextToText.from_pretrained(d, dtype=dtype).to(device)
        return cls(model, AutoProcessor.from_pretrained(d), cfg.get("calibration"),
                   cfg.get("max_image_tokens", MAX_IMAGE_TOKENS), device)

    def extract(self, template, text: str = "", image=None, instructions: str = "", max_new_tokens: int = 4096) -> dict:
        return self.extract_batch([dict(template=template, text=text, image=image, instructions=instructions)],
                                  max_new_tokens)[0]

    @torch.no_grad()
    def extract_batch(self, docs: list[dict], max_new_tokens: int = 4096, raw_probs: bool = False) -> list[dict]:
        """docs: [{template, text?, image?, instructions?}]. One generate call for the batch (left padding)."""
        imgs = [fit_image(load_image(d.get("image")), self.max_img) for d in docs]
        texts = [prompt_text(d["template"], d.get("text", ""), d.get("instructions", ""), im is not None)
                 for d, im in zip(docs, imgs)]
        present = [im for im in imgs if im is not None]
        enc = self.p(text=texts, images=present or None, return_tensors="pt", padding=True).to(self.device)
        rec = _ChosenLogProb()
        tk = self.p.tokenizer
        ends = [tk.convert_tokens_to_ids("<|im_end|>"), tk.convert_tokens_to_ids("<|endoftext|>")]
        gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  eos_token_id=ends, pad_token_id=ends[1],
                                  logits_processor=LogitsProcessorList([rec]), return_dict_in_generate=True)
        tok = self.p.tokenizer
        stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id, tok.eos_token_id}
        start = enc["input_ids"].shape[1]
        logp = torch.stack(rec.steps, 1) if rec.steps else torch.zeros(len(docs), 0)     # [batch, steps]
        out = []
        for b in range(len(docs)):
            ids, probs = [], []
            for k, t in enumerate(gen.sequences[b, start:].tolist()):
                if t in stop:
                    break
                ids.append(t); probs.append(math.exp(logp[b, k].item()))
            text_out, ends = "", []
            for k in range(len(ids)):
                text_out = tok.decode(ids[:k + 1], skip_special_tokens=True)
                ends.append(len(text_out))
            try:
                data = json.loads(text_out)
            except ValueError:
                out.append({"data": None, "confidence": None, "raw": text_out, "error": "output is not valid JSON"})
                continue
            conf = confidence_tree(data, text_out, ends, probs, None if raw_probs else self.cal)
            out.append({"data": data, "confidence": conf})
        return out


# ---------------------------------------------------------------- scoring (same rules as the data checks)

import re as _re


def _norm(v):
    if isinstance(v, str):
        return _re.sub(r"\s+", " ", v).strip().lower()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _facts(t, x):
    if isinstance(t, dict) and isinstance(x, dict):
        return {k: _facts(sub, x.get(k)) for k, sub in t.items() if sub != "string"}
    return _norm(x)


def field_match(t, a, b) -> bool:
    """Is predicted value b right for template node t, given gold a? Facts exact; "string" by word overlap
    (Jaccard >= 0.5); lists as multisets of their fact fields; null and [] are the same."""
    if a in (None, []) or b in (None, []):
        return (a in (None, [])) == (b in (None, []))
    if isinstance(t, dict):
        return isinstance(a, dict) and isinstance(b, dict) and all(
            field_match(sub, a.get(k), b.get(k)) for k, sub in t.items() if sub != "string")
    if isinstance(t, list) and len(t) == 1 and not isinstance(t[0], list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            return False
        key = lambda x: json.dumps(_facts(t[0], x), sort_keys=True, ensure_ascii=False, default=str)
        return sorted(map(key, a)) == sorted(map(key, b))
    if isinstance(t, list):
        return sorted(map(str, a)) == sorted(map(str, b)) if isinstance(a, list) and isinstance(b, list) else a == b
    if t == "string":
        wa, wb = set(_re.findall(r"\w+", str(a).lower())), set(_re.findall(r"\w+", str(b).lower()))
        return bool(wa | wb) and len(wa & wb) / len(wa | wb) >= 0.5
    if t in ("number", "integer") and isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-6 * max(1, abs(a))
    return _norm(a) == _norm(b)


def min_conf(c):
    """Lowest leaf confidence in a confidence subtree (None if it has none)."""
    if isinstance(c, dict):
        vals = [min_conf(v) for v in c.values()]
    elif isinstance(c, list):
        vals = [min_conf(v) for v in c]
    else:
        return c
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None
