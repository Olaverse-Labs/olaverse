<img src="assets/banner.png" alt="Olaverse Lab" style="width:100%; border-radius:12px; margin-bottom:1rem;">

<div class="ov-hero">
  <div class="ov-hero-badge">v{{ olaverse_version }}</div>
  <h1 class="ov-hero-title">The Olaverse SDK</h1>
  <p class="ov-hero-sub">Small, task-specific open models for African and other underrepresented languages, in one Python package.</p>
  <div class="ov-hero-install">
    <span class="ov-hero-install-label">pip install olaverse</span>
  </div>
  <div class="ov-hero-links">
    <a href="getting-started/" class="md-button md-button--primary">Get started</a>
    <a href="models/" class="md-button">All models</a>
    <a href="https://github.com/Olaverse-Labs/olaverse" class="md-button" target="_blank">GitHub</a>
  </div>
</div>

---

## What you can do

| Task | What it does | Guide |
|---|---|---|
| Restore diacritics | Puts back tone marks and accents, e.g. `se eranko` → `ṣé ẹranko`. 11 languages including Yorùbá, Igbo, Hausa and Arabic. | [Diacritics](diacritics.md) |
| Identify the language | Tells you what language a text is in. Up to 608 languages. | [Language identification](language-id.md) |
| Make decisions | Answers typed questions about a message, ticket or image, with calibrated probabilities. | [Decisions](decisions.md) |
| Extract data | Turns a document, photo or SMS into JSON that matches your template. | [Document extraction](extraction.md) |
| Generate questions or titles | Writes the questions a passage answers, in 324 languages; exam items, quizzes and story coaching to order; or a short title for a chat. | [Questions and titles](generation.md) |
| Search | Reranks results and embeds Hausa, Yorùbá and Igbo text for cross-lingual search. | [Retrieval](retrieval.md) |
| Tokenize | Byte-level BPE tokenizers for Nigerian languages, Swahili and Kinyarwanda. | [Tokenizers](tokenizers.md) |
| Speak | Text to speech in ten languages, 55 voices, no GPU needed (MIST-TTS). | [Text to speech](speech.md) |
| Clean and normalize text | Text-to-speech normalization, stopwords, PII masking. | [Text tools](text-tools.md) |
| Chat | General MIST chat models from 8B to 140B. | [Chat models](chat-models.md) |
| Process images | Upscaling, denoising and steganography. | [Vision](vision.md) |

---

## Try it

Restore Yorùbá tone marks with a small model that runs on any CPU:

```python
from olaverse.nlp import Diacritizer

d = Diacritizer(model="auto")         # detects Yorùbá or Igbo, then picks a model
d.restore("Ojo lo si oja lana")
# → 'Òjó lọ sí ọjà lana'
```

Identify the language of a message:

```python
from olaverse import LIDLite5

LIDLite5().predict("How far, wetin dey happen?")
# → 'pcm'   (Nigerian Pidgin)
```

Run a bigger model without a GPU, through the hosted API:

```python
from olaverse import Client

client = Client()                     # reads OLAVERSE_API_KEY
client.diacritize("se eranko naa si gbo o?", language="yor")
```

---

## Two ways to run a model

**Locally.** The model downloads from Hugging Face the first time you use it, then runs on your machine. Small models need nothing extra; neural models need `pip install olaverse[deeplearning]`. See [Getting started](getting-started.md).

**Hosted.** `olaverse.Client` sends the request to the Olaverse API, so you need no GPU and no downloads. It serves the newest diacritics, language-ID, decision, extraction and question-generation models. See [Hosted API](hosted-api.md).

Both return the same kinds of result, so you can switch between them.

---

## Learn more

- [All models](models.md): every model, what it does, and how to install it.
- [Benchmarks](benchmarks.md): accuracy and speed numbers.
- [Use cases](use-cases.md): how the pieces fit into real pipelines.
- [Changelog](changelog.md): what changed in each release.
- [Commercial support](enterprise.md): fine-tuning, custom languages and deployment help.
