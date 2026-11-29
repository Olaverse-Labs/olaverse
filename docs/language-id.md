# Language identification

These models tell you what language a text is in: for routing messages, labelling a corpus, or picking the right model for the next step.

```python
from olaverse import detect_language

detect_language("Bawo ni, se daadaa ni?")   # → 'yor'
```

---

## Choose a model

| If you need | Use | Install |
|---|---|---|
| Yorùbá, Igbo, Hausa, Pidgin or English, instantly, with no extras | `LIDLite5` | none |
| The same five languages, most accurate | `LIDNeural5` | `[deeplearning]` |
| 608 languages on CPU, for bulk filtering | `LIDLite608` | `[lid]` |
| 608 languages, most accurate, especially on short text | `LIDNeural608` | `[deeplearning]` |
| 25 common world languages | `LIDLite25` or `LIDNeural25` | `[lid]` / `[deeplearning]` |
| Only the four Nigerian languages, when input is never English | `LIDNeural5_1` | `[deeplearning]` |
| No install at all | The hosted API: `Client().detect_language(...)` | none |

Every model has `predict(text)`, which returns the language, and `predict_proba(text)`, which returns `{language: probability}`. For many texts at once:

| Method | Returns | Available on |
|---|---|---|
| `predict_batch(texts)` | A list of languages | The neural models and `LIDLite608` |
| `predict_proba_batch(texts)` | A list of `{language: probability}` | The neural models |

The batch methods run one pass over all the texts, which is much faster than a loop. Models other than `LIDLite5` download when first used; call `.load()` to download them up front.

---

## Nigerian languages: LIDLite5 and LIDNeural5

Both cover Yorùbá `yor`, Igbo `ibo`, Hausa `hau`, Nigerian Pidgin `pcm` and English `eng`.

| | LIDLite5 | LIDNeural5 |
|---|---|---|
| Size | 1.1 MB | 484 MB |
| Speed | 0.014 ms per sentence | 13.3 ms per sentence |
| Macro F1 | 98.12% | 98.96% |
| Needs | nothing | `[deeplearning]` |

```python
from olaverse import LIDLite5, LIDNeural5

lite = LIDLite5()
lite.predict("Sannu, yaya kake?")             # → 'hau'
lite.predict("How far, wetin dey happen?")    # → 'pcm'
lite.predict_proba("Kedu, ọ dị mma?")
# → {'eng': 0.037, 'hau': 0.024, 'ibo': 0.807, 'pcm': 0.021, 'yor': 0.112}

neural = LIDNeural5()
neural.predict_batch(["Bawo ni?", "Kedu ọ dị?", "How far?", "Sannu dai."])
# → ['yor', 'ibo', 'pcm', 'hau']
```

`detect_language(text)` is a shortcut for `LIDLite5().predict(text)`.

---

## 608 languages: LIDLite608 and LIDNeural608

Both identify 608 languages in 36 scripts, African languages first. They share the same labels and the same two modes.

| | LIDLite608 | LIDNeural608 |
|---|---|---|
| Model | fastText, CPU only | ModernBERT, 140M parameters |
| Size | 37 MB | ~560 MB |
| Speed | ~6,800 texts/s on one CPU thread | ~1,100 texts/s on an A100 GPU |
| Accuracy, held-out test | 0.858 | 0.867 |
| Accuracy, 1–5 word input (traffic mode) | 0.829 | 0.906 |
| Needs | `[lid]` | `[deeplearning]` |

```python
from olaverse import LIDLite608, LIDNeural608

lite = LIDLite608()
lite.predict("Ẹ kú àárọ̀, ṣé dáadáa ni?")      # → 'yor_Latn'
lite.predict_proba("Habari za asubuhi", top_k=3)
# → {'swh_Latn': 0.916, 'swc_Latn': 0.084, 'hau_Latn': 0.0}

neural = LIDNeural608()                          # uses CUDA if available
neural.predict_batch(["Habari za asubuhi", "Mo fẹ́ lọ sí ọjà lónìí", "Bonjour mon ami"])
# → ['swh_Latn', 'yor_Latn', 'fra_Latn']
```

**Labels** combine the language and its script: `yor_Latn`, `srp_Cyrl`. Use `label.split("_")[0]` for the language code alone. `zxx_Zxxx` means the text isn't a language (numbers, URLs, code).

**Two modes.** Choose with `mode=`:

- `"coverage"` (default) treats every language as equally likely. Use it to build corpora or find low-resource text.
- `"traffic"` leans towards languages that are common in real traffic. Use it for user input, chat and routing.

Short phrases show the difference:

```python
LIDLite608().predict("Bonjour mon ami")                   # → 'dhv_Latn'
LIDLite608(mode="traffic").predict("Bonjour mon ami")     # → 'fra_Latn'
```

**Tips.**

- Very short input is hard for every model, the lite one most of all. Use `LIDNeural608` for one to five words.
- `LIDNeural608` reads up to 512 tokens (about 200 words). Split long documents into chunks; this also catches pages that switch language.
- Newlines are joined into one line. Empty text raises `ValueError`.
- `LIDNeural608` takes `device=` (`"cpu"`, `"cuda"`, `"mps"`, or `None` for CUDA when available) and needs `transformers>=5.14`.
- To save time on large jobs, run `LIDLite608` first and send only short or uncertain texts to `LIDNeural608`.

---

## 25 languages: LIDLite25 and LIDNeural25

Both come in two versions, chosen with `variant=`: `"questions"` (default) for short text such as queries and chat, and `"passages"` for documents.

```python
from olaverse import LIDLite25, LIDNeural25

LIDLite25().predict("What causes ocean tides?")              # → 'eng'
LIDNeural25(variant="passages").predict_proba(article)        # → {'eng': 0.999, ...}
```

Both models confuse Zulu and Xhosa on short text (F1 about 0.78, against 0.98 or more for every other language), because the two languages share much of their vocabulary.

---

## Nigerian only: LIDNeural5_1

A compact classifier (~31M parameters) for Yorùbá, Igbo, Hausa and Nigerian Pidgin. It returns language names, not codes.

```python
from olaverse import LIDNeural5_1

LIDNeural5_1().predict("Ina kwana?")     # → 'Hausa'
```

!!! warning "No English class"
    Any other language, English included, is confidently labelled as one of the four, most often Pidgin. If your input can contain English, use `LIDNeural5` or `LIDNeural608` instead.

---

## Hosted

The hosted API serves `lid-neural-608` (its default) and `lid-lite-608`, with the same modes:

```python
from olaverse import Client

r = Client().detect_language("Bawo ni?", mode="traffic")
r.language, r.label, r.confidence          # 'yor', 'yor_Latn', ...
```

See [Hosted API](hosted-api.md).

---

Full parameter lists: [API reference → Language identification](reference.md#language-identification). More numbers: [Benchmarks](benchmarks.md).
