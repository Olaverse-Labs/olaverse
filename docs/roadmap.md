# Roadmap

What has shipped, and what is planned. Planned items may change. Follow progress on [GitHub](https://github.com/Olaverse-Labs/olaverse); the [changelog](changelog.md) has full details of each release.

---

## Shipped

**0.4.8**

- `MISTTTS`: words with a curly apostrophe are read correctly

**0.4.7**

- `LIDLite608`: loads `model.bin`, so downloads are counted

**0.4.6**

- `MISTTTS`: large models can set their own guidance

**0.4.5**

- `MISTTTS`: a short silence before the first word, so it is never cut off
- `MISTTTS`: numbers, dates, money and units read as words

**0.4.4**

- `MISTQuestionWriter`: exam items, lesson quizzes and story-coaching questions with MIST-QG-Instruct
- `MISTTTS`: voice cloning in beta, and support for large models

**0.4.3**

- `MISTTTS`: text to speech in ten languages with MIST-TTS-Mini-1.0

**0.4.2**

- The hosted API client, `olaverse.Client`
- PurpleMIST, MIST-Extract and MIST-QG 1.x run locally
- A model registry: `list_models()` and `model_info()`
- Faster `import olaverse`
- LegalPeace removed

**0.4.0 and 0.4.1**

- `diactag-2.0`, `diacnet-2.0` and `diacnet-mini-2.0`: 11 languages, adding Arabic
- `LIDLite608` and `LIDNeural608`: 608-language identification
- More reliable model downloads

**0.3**

- `diactag-1.0`: diacritics that never change your text, with per-character confidence and a 38 MB CPU backend
- `diacnet-1.1`
- Login for private Hugging Face repos through `huggingface-cli login`

**0.2**

- `MISTTitleGenerator` and `MISTQuestionGenerator` (`mist-qg-1.5b`)
- Long text no longer cut off by `diacnet-1.0`

**0.1.5**

- 25-language identification (`LIDLite25`, `LIDNeural25`, `LIDNeural5_1`)
- `diacnet-1.0` for 10 languages
- Swahili and Kinyarwanda tokenizers
- `Reranker` and `Embedder`
- The Prism vision models
- `load_dataset`

---

## Planned

- A command-line tool, for example `olaverse diacritize "se eranko naa"`
- More African languages for language identification and diacritics
- Deployment guides: Docker images and cloud and edge recipes

---

## Not planned

New model families for their own sake. The focus is on making the existing models easier to adopt, deploy and trust.
