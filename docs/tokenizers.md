# Tokenizers

Byte-level BPE tokenizers trained on text in each language. General-purpose tokenizers split African-language text into many small pieces; these learn real subwords, so the same sentence takes far fewer tokens. On Yorùbá, the `yo` tokenizer uses 63% fewer tokens than GPT-4's tokenizer.

Because they fall back to raw bytes, any input can be encoded: nothing becomes an unknown token.

```python
from olaverse import Tokenizer

tok = Tokenizer("yo")
ids = tok.encode("Ẹ kú àbọ̀")      # → [1272, 2605, 23735, 285]
tok.decode(ids)                    # → 'Ẹ kú àbọ̀'
```

All tokenizers are in the base install; no extras needed.

---

## Choose a tokenizer

**Nigerian languages** ([otk-bpe-50k](https://huggingface.co/olaverse/otk-bpe-50k)), 50,000-token vocabularies:

| `Tokenizer(...)` | Language | Fewer tokens than GPT-4 |
|---|---|---|
| `"yo"` | Yorùbá | 63% |
| `"ig"` | Igbo | ~60% |
| `"ha"` | Hausa | ~58% |
| `"pcm"` | Nigerian Pidgin | ~55% |
| `"naija"` | All four in one vocabulary | — |

**Swahili and Kinyarwanda** ([otk-bpe](https://huggingface.co/olaverse/otk-bpe)), each in three vocabulary sizes:

| `Tokenizer(...)` | Languages |
|---|---|
| `"sw-50k"`, `"sw-100k"`, `"sw-150k"` | Swahili |
| `"kin-50k"`, `"kin-100k"`, `"kin-150k"` | Kinyarwanda |
| `"merged-50k"`, `"merged-100k"`, `"merged-150k"` | French, Kinyarwanda, English and Swahili |

Use the 150k size unless the size of your model's embedding table is a hard limit. It was better on every benchmark on the model card.

---

## Usage

```python
tok = Tokenizer("sw-150k")
ids = tok.encode("Habari yako? Leo ni siku nzuri sana")
tok.decode(ids)                    # → 'Habari yako? Leo ni siku nzuri sana'

# Preparing a dataset
ids = [tok.encode(s) for s in sentences]
```

!!! warning "The Swahili and Kinyarwanda tokenizers drop emoji"
    The `sw-*`, `kin-*` and `merged-*` tokenizers lose emoji (U+1F300 to U+1F9FF) on a round trip: they decode to nothing, with no error. Remove emoji first, or use a placeholder. Other characters, including emoji in the Nigerian tokenizers, round-trip correctly.

---

Full parameter lists: [API reference → Tokenizers](reference.md#tokenizers).
