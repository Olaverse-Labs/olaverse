# Use cases

How the pieces fit into real pipelines.

---

## Text-to-speech front end

A speech system needs tone marks to choose the right pitch. Normalize first, then restore the marks:

```python
from olaverse.nlp import TTSNormalizer, Diacritizer

normalizer = TTSNormalizer(lang="yo")
diacritizer = Diacritizer(model="diacnet-yor-viterbi")

text = normalizer.normalize("Dr. Ade lo si oja lana")    # → 'Dọ́kítà Ade lo si oja lana'
diacritizer.restore(text)                                 # → 'Dọ́kítà Adé lo sí ọjà lana'
```

For better accuracy, use `diactag-2.0` or `diacnet-2.0` (see [Diacritics](diacritics.md)). To turn the result into audio, see [Text to speech](speech.md).

---

## Fixing OCR output

Scanners often drop diacritics. Restore them afterwards with diactag, which can't change the OCR text beyond adding marks:

```python
from olaverse.nlp import Diacritizer

d = Diacritizer(model="diactag-2.0", lang="vi")
d.restore("Toi yeu tieng Viet")
```

`PrismDenoiser` can clean small scan crops before OCR (see [Vision](vision.md)).

---

## Search

Detect the query's language, find candidates, then rerank them:

```python
from olaverse import LIDLite5, Embedder, Reranker

lang = LIDLite5().predict(query)                    # 0.014 ms

query_vec = Embedder().encode([query])[0]           # Hausa, Yorùbá or Igbo
# ... find candidate passages with your vector index ...

ranked = Reranker(size="22.7m").rank(query, candidate_passages)   # English
```

Indexing both the plain and the restored form of each text lets `ogun` match `Ògún`.

---

## Routing support messages

Send each message to the right queue by language:

```python
from olaverse import LIDLite5

LIDLite5().predict("How far, wetin dey happen?")     # → 'pcm'
```

`predict_proba` gives a probability you can use to send unclear messages to a person. For more languages, use `LIDLite608(mode="traffic")` (see [Language identification](language-id.md)).

---

## Triage and data entry

Classify incoming tickets and pull fields out of documents, locally or through the hosted API:

```python
from olaverse import PurpleMIST, MISTExtract

decision = PurpleMIST().decide(ticket, questions={
    "refund": {"type": "noul", "instructions": "The customer asks for money back."},
})
fields = MISTExtract().extract(receipt_text, template={"total": "number", "date": "date"})
```

See [Decisions](decisions.md) and [Document extraction](extraction.md).

---

## Training data for search models

Generate questions from your passages to train a retriever or reranker, in many languages:

```python
from olaverse import MISTQuestionGenerator

qg = MISTQuestionGenerator("mist-qg-1.1")
pairs = [(q, p) for p in passages for q in qg.generate(p, n=2, language="Swahili")]
```

Public training data is also available; see [Datasets](datasets.md).

---

## Need something custom?

Custom languages, fine-tuning and deployment help: see [Commercial support](enterprise.md).
