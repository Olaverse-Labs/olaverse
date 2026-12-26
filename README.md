![Olaverse Lab](docs/assets/banner.png)

# Olaverse

[![PyPI Version](https://img.shields.io/pypi/v/olaverse.svg)](https://pypi.org/project/olaverse/)
[![Downloads](https://img.shields.io/pypi/dm/olaverse.svg)](https://pypi.org/project/olaverse/)
[![Python Version](https://img.shields.io/pypi/pyversions/olaverse.svg)](https://pypi.org/project/olaverse/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-olaverse-yellow)](https://huggingface.co/olaverse)
[![Docs](https://img.shields.io/badge/docs-GitHub_Pages-blue)](https://Olaverse-Labs.github.io/olaverse/)

Small, task-specific open models for African and other underrepresented languages, in one Python package.

```bash
pip install olaverse
```

**[Read the docs →](https://Olaverse-Labs.github.io/olaverse/)**

---

## What you can do

| Task | What it does | Guide |
|---|---|---|
| Restore diacritics | Puts back tone marks and accents: `se eranko` → `ṣé ẹranko`. 11 languages including Yorùbá, Igbo, Hausa and Arabic. | [Diacritics](https://Olaverse-Labs.github.io/olaverse/diacritics/) |
| Identify the language | Up to 608 languages, African-first. | [Language identification](https://Olaverse-Labs.github.io/olaverse/language-id/) |
| Make decisions | Answers typed questions about a message, ticket or image, with calibrated probabilities (PurpleMIST). | [Decisions](https://Olaverse-Labs.github.io/olaverse/decisions/) |
| Extract data | Turns a document, photo or SMS into JSON matching your template (MIST-Extract). | [Document extraction](https://Olaverse-Labs.github.io/olaverse/extraction/) |
| Generate questions or titles | The questions a passage answers, in 324 languages; exam items, quizzes and story coaching to order; or a short chat title. | [Questions and titles](https://Olaverse-Labs.github.io/olaverse/generation/) |
| Search | Reranking, and cross-lingual embeddings for Hausa, Yorùbá and Igbo. | [Retrieval](https://Olaverse-Labs.github.io/olaverse/retrieval/) |
| Tokenize | BPE tokenizers for Nigerian languages, Swahili and Kinyarwanda. | [Tokenizers](https://Olaverse-Labs.github.io/olaverse/tokenizers/) |
| Speak | Text to speech in Yorùbá, Hausa, Igbo, Pidgin, Swahili and more: ten languages, 55 voices, no GPU needed (MIST-TTS). | [Text to speech](https://Olaverse-Labs.github.io/olaverse/speech/) |
| Clean text | Text-to-speech normalization, stopwords, PII masking. | [Text tools](https://Olaverse-Labs.github.io/olaverse/text-tools/) |
| Chat | MIST chat models from 8B to 140B. | [Chat models](https://Olaverse-Labs.github.io/olaverse/chat-models/) |
| Process images | Upscaling, denoising and steganography (Prism). | [Vision](https://Olaverse-Labs.github.io/olaverse/vision/) |

---

## Quick start

Restore Yorùbá tone marks with a small model that runs on any CPU:

```python
from olaverse.nlp import Diacritizer

Diacritizer(model="auto").restore("Ojo lo si oja lana")
# → 'Òjó lọ sí ọjà lana'
```

Use a neural model for 11 languages (`pip install olaverse[deeplearning]`):

```python
Diacritizer(model="diactag-2.0", lang="yor").restore("se eranko naa si gbo o?")
# → 'ṣé ẹranko náà sì gbọ́ ọ?'
```

Turn text into speech in ten languages (`pip install olaverse[tts]`):

```python
from olaverse import MISTTTS

MISTTTS("mist-tts-mini-1.0").speak("Ẹ káàárọ̀, ṣé dáadáa ni?", voice="yetunde").save("hello.wav")
```

Or run the bigger models without a GPU, through the hosted API:

```python
from olaverse import Client

client = Client()                     # reads OLAVERSE_API_KEY
client.detect_language("Bawo ni?")
client.extract(sms_text, template={"amount": "number", "date": "date"})
```

---

## Install

| Command | Adds |
|---|---|
| `pip install olaverse` | Small CPU models, tokenizers, text tools, the hosted API client |
| `pip install olaverse[deeplearning]` | All neural models: diactag, diacnet, LIDNeural, PurpleMIST, MIST-Extract, MIST-QG, MIST-QG-Instruct, MIST chat |
| `pip install olaverse[onnx]` | The fast int8 CPU backend for diactag |
| `pip install olaverse[lid]` | `LIDLite25`, `LIDLite608` |
| `pip install olaverse[retrieval]` | `Reranker`, `Embedder` |
| `pip install olaverse[vision]` | The Prism image models |
| `pip install olaverse[tts]` | `MISTTTS`, text to speech (Python 3.10+) |
| `pip install olaverse[data]` | `load_dataset` |
| `pip install olaverse[hosted]` | MIST through Featherless or your own server |

---

## Links

- [Documentation](https://Olaverse-Labs.github.io/olaverse/): guides, [all models](https://Olaverse-Labs.github.io/olaverse/models/), [API reference](https://Olaverse-Labs.github.io/olaverse/reference/), [benchmarks](https://Olaverse-Labs.github.io/olaverse/benchmarks/), [changelog](https://Olaverse-Labs.github.io/olaverse/changelog/)
- [Models on Hugging Face](https://huggingface.co/olaverse)
- [Hosted API docs](https://docs.olaverselab.com)
- [Website](https://www.olaverselab.com/)
- [Contributing](CONTRIBUTING.md)

Apache 2.0. For fine-tuning, custom languages and deployment help, see [commercial support](https://Olaverse-Labs.github.io/olaverse/enterprise/).
