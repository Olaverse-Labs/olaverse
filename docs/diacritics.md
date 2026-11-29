# Diacritics

Text in tonal and accented languages is often typed without its marks. Keyboards, OCR and old systems drop them. But the marks carry meaning: Yorùbá *ogun* can mean war, twenty or medicine depending on its tones. These models put the marks back.

```text
Input:   se eranko naa si gbo o?
Output:  ṣé ẹranko náà sì gbọ́ ọ?
```

---

## Quick start

The small Yorùbá and Igbo models need no extras and run on any CPU:

```python
from olaverse.nlp import Diacritizer

d = Diacritizer(model="auto")        # detects Yorùbá or Igbo, then picks a model
d.restore("Ojo lo si oja lana")      # → 'Òjó lọ sí ọjà lana'
d.restore("Kedu ka i mere")          # → 'Kedụ ka ị mere'
```

For 11 languages, use a neural model (`pip install olaverse[deeplearning]`):

```python
d = Diacritizer(model="diactag-2.0", lang="yor")
d.restore("se eranko naa si gbo o?") # → 'ṣé ẹranko náà sì gbọ́ ọ?'
```

---

## Choose a model

| If you need | Use |
|---|---|
| Text that is never changed except for its marks, on CPU | `diactag-2.0` |
| The lowest error rate on most languages, ideally with a GPU | `diacnet-2.0` (or `diacnet-mini-2.0` at half the size) |
| Arabic | `diactag-2.0` or `diacnet-2.0` |
| A confidence score for every character, to send doubtful text to review | `diactag-2.0` or `diactag-1.0` |
| To help the model with words whose marks depend on meaning | `diacnet-2.0` (meaning hints) |
| Yorùbá or Igbo with no extra install | `diacnet-yor-viterbi`, `diacnet-ig`, or `model="auto"` |
| No GPU and no install at all | The hosted API: `Client().diacritize(...)` |

**Languages.** The 2.0 models cover 11: Yorùbá `yor`, Igbo `ibo`, Hausa `hau`, Vietnamese `vie`, Polish `pol`, Turkish `tur`, Portuguese `por`, Spanish `spa`, French `fra`, Italian `ita` and Arabic `ara`. The 1.x models cover the first ten. `lang=` accepts these three-letter codes or two-letter ones (`"yo"`, `"ar"`).

| Model | Languages | How it works | Size | Install |
|---|---|---|---|---|
| `diactag-2.0` | 11 | Labels each character | 152 MB, or 38.6 MB int8 ONNX | `[deeplearning]` (`[onnx]` for int8) |
| `diactag-1.0` | 10 | Labels each character | 150 MB, or 38 MB int8 ONNX | `[deeplearning]` (`[onnx]` for int8) |
| `diacnet-2.0` | 11 | Rewrites the text (ByT5, 582M) | 2.3 GB | `[deeplearning]` |
| `diacnet-mini-2.0` | 11 | Rewrites the text (ByT5, 300M) | 1.2 GB | `[deeplearning]` |
| `diacnet-1.1` | 10 | Rewrites the text (ByT5) | 1.1 GB | `[deeplearning]` |
| `diacnet-1.0` | 10 | Rewrites the text (ByT5) | ~300 MB | `[deeplearning]` |
| `diacnet-yor-viterbi` | Yorùbá | Statistical (Viterbi) | ~7 MB | none |
| `diacnet-yor-db` | Yorùbá, under-dots only | Statistical (k-NN) | ~2 MB | none |
| `diacnet-ig` | Igbo | Statistical (k-NN) | ~3 MB | none |
| `diacnet-yor` | Yorùbá | BiLSTM | 2.4 MB | `[deeplearning]` |
| `diacnet-yor-x` | Yorùbá | XLM-RoBERTa | 503 MB | `[deeplearning]` |

---

## The `Diacritizer` class

Every model runs through the same class.

```python
from olaverse.nlp import Diacritizer

d = Diacritizer(model="diacnet-2.0", lang="yor", device="cuda")
d.restore(text)                       # one text
d.restore_batch(texts)                # many texts, in order
d.restore(text, lang="ara")           # override the language for one call
```

| Option | Applies to | Meaning |
|---|---|---|
| `model` | all | The model name from the table above. Default `"diacnet-yor-viterbi"`. |
| `lang` | multilingual models | The language. Leave it out on diactag and diacnet-2.0 to detect it; diacnet-1.x falls back to Yorùbá. |
| `device` | neural models | `"cpu"` (default), `"cuda"`, `"mps"`; diacnet-2.0 also takes `"auto"`. diacnet-2.0 runs in bfloat16 on CUDA. |
| `case_endings` | Arabic | `False` leaves the vowel off each word's last letter (see [Arabic](#arabic)). |
| `min_confidence` | diactag | Leave characters below this confidence as typed. |
| `onnx` | diactag | Use the int8 ONNX backend. |
| `use_lexicon` | diactag | Re-check unknown words against a word list. Off by default. |
| `aligned` | diacnet | Keep your letters and take only the model's marks. On by default for diacnet-2.0. |
| `batch_size` | diacnet-2.0 | Chunks per batch in `restore_batch`. Default 16. |
| `split_sentences`, `splitter` | diacnet-1.x | How long text is split into sentences. |

Passing an option to a model it doesn't apply to raises a `ValueError` that says which models take it.

---

## diactag: marks only, never your text

diactag doesn't generate text. For each character it predicts which marks the character carries, and copies the letter itself through unchanged. So the output is always your input with marks added: it can't drop a word, rewrite a phrase or invent punctuation. The library checks this on every call.

That also means diactag can't fix a typo, because fixing one would mean adding or removing a letter.

**Detect the language.** Leave out `lang` and the model's own language detector chooses. This costs almost no accuracy.

```python
d = Diacritizer(model="diactag-2.0")
d.restore("Co ay rat dam dang")          # → 'Cô ấy rất đảm đang'
d.detect_language("Lodz jest piekna")    # → ('pol', 0.9999)
```

**Confidence per character.** Characters the model is unsure about can be left exactly as typed. On `diactag-1.0`, a threshold of 0.9 restores 97% of characters at 99.6% accuracy and leaves the rest alone.

```python
d = Diacritizer(model="diactag-2.0", lang="yor", min_confidence=0.9)
text, details = d.restore("se eranko naa", return_details=True)
to_review = [c for c in details if c.confidence < 0.9]
# each item has .char, .confidence, .abstained, .protected
```

The threshold can also be passed per call: `d.restore(text, min_confidence=0.99)`.

**Fast CPU serving.** `onnx=True` loads the int8 export: three times faster and four times smaller, for about 0.03 points of extra error. It still never changes your letters. Needs `olaverse[onnx]`.

```python
d = Diacritizer(model="diactag-2.0", lang="yor", onnx=True)
```

**Other behaviour.**

- Long documents work directly; there's no need to split them into sentences.
- URLs, email addresses, `@handles`, inline code and `CONSTANT_NAMES` pass through untouched.
- A mark you already typed is kept.

**Word-list check (`use_lexicon=True`).** When the model produces a word that isn't in its word list, this swaps in the most likely listed spelling. Measure it on your own text before turning it on: on diacbench it cuts non-words by 27% but raises the Yorùbá error rate by 15%, because the Yorùbá word list is small (18,436 forms) and often lacks correct rare words.

---

## diacnet-2.0: the most accurate on most languages

diacnet-2.0 and diacnet-mini-2.0 generate the marked text. By default the library then copies only the model's marks onto your original letters (`aligned=True`), so the output still matches your input letter for letter.

```python
d = Diacritizer(model="diacnet-2.0", lang="yor", device="cuda")
d.restore("O so fun ara re pe oun ko ni isoro kankan.")
# → 'Ó sọ fún ara rẹ̀ pé òun kò ní ìṣòro kankan.'

Diacritizer(model="diacnet-2.0").restore("No pude sujetarme a la cuerda mas tiempo.")
# → 'No pude sujetarme a la cuerda más tiempo.'    (no lang: the model detects it)
```

**Meaning hints.** Some words take different marks depending on meaning: Vietnamese *ranh* is *rảnh* (free), *rành* (skilled) or *ranh* (border). Tell the model the meaning in English:

```python
s = "Chi ay chi that su ranh vao nhung buoi toi sau khi da cho con ngu say."
d.restore(s, lang="vie", hints={"ranh": "free (time)"})
# → 'Chị ấy chỉ thật sự rảnh vào những buổi tối sau khi đã cho con ngủ say.'
```

`hints` can be a dict, a list of `"word=meaning"` strings, or a ready `"[g: ...]"` string. Hints help most in Vietnamese, Turkish and Polish. The characters `|`, `]` and newlines aren't allowed inside a hint.

**Raw output.** `aligned=False` returns the model's own text. That can also fix typos, but it changes a letter in a few percent of sentences. Most of diacnet's raw error on Igbo and Hausa comes from changed letters: Igbo's error rate is 0.0926 raw against 0.0185 aligned.

**Long text and batches.** Text is split into pieces of about 300 characters at spaces. `restore_batch` sorts the pieces of many texts by length and runs them in batches, which is much faster on a GPU than one call per text.

```python
d.restore_batch(texts, lang="yor")                     # one language for all
d.restore_batch(texts, lang=["yor", "ara", "auto"])    # one per text
```

In `restore_batch`, `hints` is a list with one entry per text (or `None`).

---

## Arabic

`diactag-2.0` and `diacnet-2.0` restore full Arabic vowelling, including the case ending on each word's last letter. Most modern Arabic is written without those endings; `case_endings=False` leaves them off and keeps any shadda.

```python
d = Diacritizer(model="diactag-2.0", lang="ar")
d.restore("ذهب الطالب إلى المدرسة في الصباح")
# → 'ذَهَبَ الطَّالِبُ إلَى الْمَدْرَسَةِ فِي الصَّبَاحِ'

d.restore("ذهب الطالب إلى المدرسة في الصباح", case_endings=False)
# → 'ذَهَب الطَّالِب إلَى الْمَدْرَسَة فِي الصَّبَاح'
```

On diacnet-2.0, `lang="ara-nocase"` does the same as `case_endings=False`. Hamza letters (أ إ آ ؤ ئ) are spelling, not marks: they are never added or removed, so a missing hamza stays missing.

---

## diacnet-1.0 and diacnet-1.1

The earlier ByT5 models, kept for existing users. Prefer a 2.0 model for new work.

```python
d = Diacritizer(model="diacnet-1.1", lang="vi")
d.restore("Toi khong biet tieng Viet")    # → 'Tôi không biết tiếng Việt'
```

- They were trained on single sentences, so long text is split into sentences and restored one at a time. Turn this off with `split_sentences=False`, or pass your own `splitter=`.
- Very short input (one or two words) can go wrong: repeated output, changed word endings, or another language's marks. Pass whole sentences.
- They add marks only; they don't add apostrophes (`cest` stays `cest`).
- 1.1 is better than 1.0 on Vietnamese, Turkish, Polish, Italian and Portuguese, and worse on Yorùbá (its training text was mostly missing tone marks).

---

## Small Yorùbá and Igbo models

These need no extras and load instantly. There are also shortcut functions:

```python
from olaverse import diacritize_yoruba, diacritize_yoruba_dot_below, diacritize_igbo

diacritize_yoruba("Ojo lo si oja lana")       # → 'Òjó lọ sí ọjà lana'
diacritize_yoruba_dot_below("Ojo lo si oja")  # → 'Ọjọ lo si ọja'      (under-dots only)
diacritize_igbo("Kedu ka i mere")             # → 'Kedụ ka ị mere'
```

`Diacritizer(model="auto")` uses `LIDLite5` to tell Yorùbá from Igbo and routes to these models. Text in any other language is treated as Yorùbá.

---

## Hosted

The hosted API serves `diacnet-2.0` (its default), `diacnet-mini-2.0` and `diactag-2.0`:

```python
from olaverse import Client

client = Client()
client.diacritize("se eranko naa si gbo o?", language="yor")
client.diacritize(texts, model="diactag-2.0")   # up to 64 per request, batched for you
```

See [Hosted API](hosted-api.md).

---

## Accuracy

Diacritic error rate (DER, lower is better) on [diacbench](datasets.md), 1,000 sentences per language, from the diacnet-2.0 model card:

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

diacnet scores are with alignment on. More numbers, including Arabic and speed: [Benchmarks](benchmarks.md).

---

## Limits

- **Yorùbá is the hardest language.** Even the best model gets about 1 in 8 sentences exactly right. Most errors pick the wrong tone, not a missing one.
- **diactag can't fix typos.** It never adds or removes letters.
- **Some cases can't be decided from the text.** Italian *viaggio* and *viaggiò* are both correct words.
- **Igbo and Hausa barely write tone,** so their very low tone error rates say little.

---

Full parameter lists: [API reference → Diacritics](reference.md#diacritics).
