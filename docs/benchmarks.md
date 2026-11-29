# Benchmarks

All published numbers for Olaverse models in one place. If a figure isn't here, it hasn't been measured; we don't publish estimates. Model cards have the full tables.

---

## Language identification

### 5-language models (Yoruba, Igbo, Hausa, Pidgin, English)

| Model | Size | Speed / sentence | Macro F1 |
|---|---|---|---|
| `LIDLite5` | 1.1 MB | **0.014 ms** | 98.12% |
| `LIDNeural5` | 484 MB | 13.3 ms | **98.96%** |

### LIDNeural5 by language

| Language | Precision | Recall | F1-Score |
|---|---|---|---|
| Yoruba (`yor`) | 99.60% | 99.60% | 99.60% |
| Hausa (`hau`) | 99.60% | 99.20% | 99.40% |
| Igbo (`ibo`) | 98.79% | 98.20% | 98.50% |
| Nigerian Pidgin (`pcm`) | 99.20% | 98.80% | 99.00% |
| English (`eng`) | 97.63% | 99.00% | 98.31% |
| **Overall (Macro)** | | | **98.96%** |

### 25-language models

| Model | Type | Short-text accuracy | Notes |
|---|---|---|---|
| `LIDLite25` | fastText, CPU | 97.3% | Sub-millisecond, ~5-10 MB per checkpoint |
| `LIDNeural25` | XLM-RoBERTa-base | **98.2%** | Requires `transformers`/`torch` |

### 608-language models

Held-out test of 240,000 samples across 608 languages (accuracy), from the model cards. GlotLID v3 is the nearest comparable open model.

| Model | Type | Held-out accuracy | 1–5 words | Notes |
|---|---|---|---|---|
| `LIDLite608` | fastText, CPU, 37 MB | 0.858 | 0.672 | Apache-2.0 |
| `LIDNeural608` | mmBERT, 140M | **0.867** | 0.666 | Apache-2.0; best in traffic mode on short and everyday text (0.906 on 1–5 words, web-weighted) |
| GlotLID v3 | fastText, 1.7 GB | 0.783 | 0.486 | for reference |

Known weak spot of the 25-language models: Zulu and Xhosa on short text (F1 about 0.78 for that pair, against 0.98 or more for every other language), because the two share much of their vocabulary. Full per-language tables are on the model cards: [lid-lite-25](https://huggingface.co/olaverse/lid-lite-25) · [lid-neural-25.1](https://huggingface.co/olaverse/lid-neural-25.1) · [lid-neural-25.2](https://huggingface.co/olaverse/lid-neural-25.2).

---

## Diacritics

DER is the diacritic error rate over letters that can carry a mark (lower is better), on [diacbench](datasets.md). **Compliance** is the share of outputs that still match the input once marks are removed; below 1.0 means the model changed the text, not just its marks.

### Current models

1,000 sentences per language, all scored with the same code, from the [diacnet-2.0 model card](https://huggingface.co/olaverse/diacnet-2.0). diacnet outputs are aligned.

| Language | diacnet-2.0 | diacnet-mini-2.0 | diactag-2.0 | diacnet-1.1 |
|---|---|---|---|---|
| Yorùbá | **0.0698** | 0.0815 | 0.0787 | 0.1743 |
| Igbo | 0.0185 | 0.0202 | **0.0162** | 0.0219 |
| Hausa | **0.0041** | 0.0044 | 0.0044 | 0.0063 |
| Vietnamese | 0.0143 | 0.0207 | **0.0141** | 0.0316 |
| Polish | **0.0014** | 0.0024 | 0.0035 | 0.0055 |
| Turkish | **0.0030** | 0.0042 | 0.0035 | 0.0076 |
| Portuguese | **0.0021** | 0.0027 | 0.0032 | 0.0042 |
| Spanish | **0.0027** | 0.0031 | 0.0038 | 0.0064 |
| French | **0.0012** | 0.0013 | 0.0017 | 0.0028 |
| Italian | **0.0002** | 0.0003 | 0.0005 | 0.0006 |
| **Mean** | **0.0117** | 0.0141 | 0.0130 | 0.0261 |

diactag-2.0 has a compliance of 1.0000 by design. diacnet-2.0's raw (unaligned) output has a compliance of 0.93 to 1.00 on these ten languages, and as low as 0.73 on Arabic news text; alignment, which the library turns on by default, makes it 1.0.

**Arabic** (from the model cards):

| Test set | diactag-2.0 | diacnet-2.0 |
|---|---|---|
| Classical Arabic, full diacritics | 0.0587 (Fadel test split) | 0.0955 (diacbench) |
| Classical Arabic, no case endings | 0.0382 (Fadel) | 0.0715 (diacbench) |
| Modern Standard Arabic news (CATT benchmark, CATT's own scoring) | 13.27 | **8.46** (best of the systems the card compares) |

### Earlier models

As published with diactag-1.0. These were scored with an earlier version of the benchmark and scoring script, so they **can't be compared** with the table above (for example, diacnet-1.1's Yorùbá DER is 0.2006 here and 0.1743 above).

#### Yorùbá and Igbo models

| Model | Method | Reported accuracy | Size |
|---|---|---|---|
| `diacnet-yor-viterbi` | Viterbi n-gram | Good (fast baseline) | ~7 MB |
| `diacnet-yor` | BiLSTM | **93.35% character accuracy** | 2.4 MB |
| `diacnet-yor-x` | XLM-RoBERTa | **82.46% word accuracy** | 503 MB |
| `diacnet-ig` | KNN backoff | Good (fast baseline) | ~3 MB |

#### Multilingual models

| lang | `diactag-1.0` | `diacnet-1.1` | `diacnet-1.0` |
|---|---|---|---|
| ita | 0.0002 | **0.0002** | 0.0015 |
| fra | **0.0012** | 0.0053 | 0.0038 |
| tur | **0.0016** | 0.0068 | 0.0447 |
| por | **0.0019** | 0.0031 | 0.0072 |
| pol | **0.0022** | 0.0058 | 0.0357 |
| spa | **0.0022** | 0.0081 | 0.0084 |
| hau | **0.0041** | 0.0593 | 0.0383 |
| ibo | **0.0122** | 0.0508 | 0.0359 |
| vie | **0.0164** | 0.0460 | 0.1264 |
| yor | **0.0836** | 0.2006 | 0.1554 |
| **all** | **0.0132** | — | — |
| **compliance** | **1.0000** | ~0.947 on hau | — |

diactag-1.0 was best on 9 of 10 languages and tied on Italian. Its error splits into letter identity (shape DER, 0.0055 overall) and pitch or stress (tone DER, 0.0086).

**Against large general LLMs** (300 sentences per language): diactag-1.0 was best on 7 of 10, losing Vietnamese and Portuguese to Claude Sonnet 4.5. The LLM scores already discard any output that changed the text. Scored without that help, Claude's Hausa DER was 0.3509, worse than the 0.0236 you'd get by returning the input unchanged.

**Leaving uncertain characters alone** (diactag-1.0, `min_confidence=`):

| threshold | coverage | DER on committed characters |
|---|---|---|
| 0.00 | 100.0% | 0.0132 |
| 0.90 | 97.1% | 0.0039 |
| 0.99 | 91.9% | 0.0008 |

**Speed** on one CPU core: 105 characters/s with PyTorch (150 MB), 244 characters/s with int8 ONNX (38.3 MB), for about 0.03 points more DER. Compliance stays 1.0000.

Full per-language tables: [olaverse/diactag-1.0](https://huggingface.co/olaverse/diactag-1.0) ·
[olaverse/diacnet-1.1](https://huggingface.co/olaverse/diacnet-1.1) ·
[olaverse/diacnet-1.0](https://huggingface.co/olaverse/diacnet-1.0)

### Run the benchmark yourself

diacbench has about 1,000 test pairs per language, one config per language (`es fr ha ig it pl pt tr vi yo`):

```python
from olaverse import load_dataset
from olaverse.nlp import Diacritizer

bench = load_dataset("diacbench", "yo", split="test")   # olaverse[data]
d = Diacritizer(model="diacnet-yor-viterbi")

restored = d.restore(bench[0]["input"])
reference = bench[0]["reference"]
```

---

## Tokenizers

Fewer tokens than GPT-4's tokenizer (cl100k) on text in each language:

| Tokenizer | Language | Efficiency |
|---|---|---|
| `otk-bpe-50k-yo` | Yoruba | **63% fewer tokens** |
| `otk-bpe-50k-ig` | Igbo | ~60% fewer tokens |
| `otk-bpe-50k-ha` | Hausa | ~58% fewer tokens |
| `otk-bpe-50k-pcm` | Nigerian Pidgin | ~55% fewer tokens |

Every tokenizer can encode any input, because it falls back to raw bytes. Benchmarks for the Swahili and Kinyarwanda tokenizers are on the [otk-bpe model card](https://huggingface.co/olaverse/otk-bpe); they improve with vocabulary size, so 150k is the recommended size.

---

## MIST speed

| Variant | Params | Throughput |
|---|---|---|
| MIST-Mini-8B | 8B | ~63 tok/s |
| MIST-Mini-8B-Thinking | 8B | ~55 tok/s |
| MIST-1-70B | 70B | ~23 tok/s |
| MIST-1-140B | 140B | ~8 tok/s |

---

## LegalPeace against base Mistral-7B

From the [model card](https://huggingface.co/olaverse/legal-peace-v1.0):

| Benchmark | Improvement |
|---|---|
| Inference Speed | 10.3% faster |
| Contract Analysis | 32.6% faster |
| Case Predictions | 14.0% faster |

---

## Vision (Prism)

- `PrismDenoiser`: +3 to 4 dB PSNR on complex scenes (model card)
- `PrismSteganography`: 99.9% bit accuracy on clean images, and 93.7% averaged over the model card's distortion set (worst case 62.5%). In our own tests, saving as JPEG at any quality, or resizing, dropped recovery to chance (0.42 to 0.50), so treat it as needing a lossless channel such as PNG.
- `PrismUpscaler`: not tested on standard academic benchmarks (Set5, Set14, BSD100, Urban100); the model cards compare it informally with bicubic upscaling.
