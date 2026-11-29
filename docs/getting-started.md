# Getting started

## Install

```bash
pip install olaverse
```

The base install has no heavy dependencies. It includes the small CPU models (the Yorùbá and Igbo diacritizers, `LIDLite5`), the tokenizers and the text tools, plus the hosted API client.

Add an extra for the models that need more:

| Extra | Adds | You need it for |
|---|---|---|
| `olaverse[deeplearning]` | PyTorch, transformers, Pillow | Every neural model: diactag, diacnet 1.x and 2.0, LIDNeural5/25/608, PurpleMIST, MIST-Extract, MIST-QG, MIST chat |
| `olaverse[onnx]` | ONNX Runtime | The fast int8 CPU backend for diactag |
| `olaverse[lid]` | fastText | `LIDLite25` and `LIDLite608` |
| `olaverse[retrieval]` | sentence-transformers | `Reranker` and `Embedder` |
| `olaverse[vision]` | PyTorch, torchvision, Pillow | The Prism image models |
| `olaverse[data]` | datasets | `load_dataset` |
| `olaverse[hosted]` | openai | MIST through Featherless or your own vLLM server |
| `olaverse[legal]` | unsloth | `LegalPeace` |

Combine extras with commas: `pip install "olaverse[deeplearning,onnx]"`.

If you use a model without its extra, the error message names the extra to install.

---

## Local or hosted

Most tasks can run either way.

```python
# Locally: the weights download on first use and run on your machine
from olaverse.nlp import Diacritizer
Diacritizer(model="diacnet-2.0", lang="yor").restore("se eranko naa si gbo o?")

# Hosted: the request goes to the Olaverse API
from olaverse import Client
Client().diacritize("se eranko naa si gbo o?", model="diacnet-2.0", language="yor")
```

| | Local | Hosted |
|---|---|---|
| Needs | The right extra, and a GPU for the large models | An API key from the [developer console](https://console.olaverselab.com) |
| Cost | Free | Pay per use |
| Data | Stays on your machine | Sent to the API |
| Models | All of them | The newest diacritics, language-ID, decision, extraction and question models |

The [Hosted API](hosted-api.md) page covers the client.

---

## Model names

Every model has one name, used everywhere: `"diacnet-2.0"`, `"lid-lite-608"`, `"purplemist-mini-2.0"`. Pass it to a model class or to the hosted client exactly as the [catalog](models.md) lists it. (`model_info`, `Client`, `PurpleMIST` and `MISTExtract` also accept other capitalisations and the `olaverse/` prefix.)

Look models up from code:

```python
from olaverse import list_models, model_info

list_models(task="diacritics")        # every diacritics model
list_models(hosted=True)              # models the hosted API serves
list_models(local=True)               # models this version runs locally

info = model_info("purplemist-mini-2.0")
info.repo, info.task, info.extra      # 'olaverse/PurpleMIST-Mini-2.0', 'decisions', 'deeplearning'
```

Tasks: `diacritics`, `language-id`, `decisions`, `extraction`, `question-generation`, `title-generation`, `embeddings`, `reranking`, `encoder`, `tokenizer`, `chat`, `legal`, `vision`.

The [model catalog](models.md) lists all of them.

---

## Downloads and caching

Models download from [Hugging Face](https://huggingface.co/olaverse) the first time you use them and are cached after that.

- Small models (JSON, fastText, tokenizer files) are cached in `~/.cache/olaverse/models`. Set `XDG_CACHE_HOME` to move it.
- transformers models use the Hugging Face cache, `~/.cache/huggingface`. Set `HF_HOME` to move it.
- To use files you downloaded yourself, put them in a folder and set `OLAVERSE_MODELS_DIR` to it.
- For private or gated repos, log in with `huggingface-cli login` or set `HF_TOKEN`.

Neural model classes load lazily: the download happens the first time you call them, or when you call `.load()` yourself.

---

## Next steps

Pick the guide for your task:

- [Diacritics](diacritics.md)
- [Language identification](language-id.md)
- [Decisions](decisions.md)
- [Document extraction](extraction.md)
- [Questions and titles](generation.md)
- [Retrieval](retrieval.md)
- [Tokenizers](tokenizers.md)
- [Text tools](text-tools.md)
- [Chat models](chat-models.md)
- [Vision](vision.md)
