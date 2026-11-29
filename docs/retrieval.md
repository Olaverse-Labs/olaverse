# Retrieval

Two models for search and retrieval-augmented generation (RAG). `Embedder` finds candidates by meaning, across Hausa, Yorùbá and Igbo. `Reranker` re-scores the top candidates against the query, so the best ones come first.

```text
query → first-stage search (BM25 or Embedder) → top candidates → Reranker → final ranking
```

Install with `pip install olaverse[retrieval]`.

---

## Reranker

Scores how well each passage answers a query.

```python
from olaverse import Reranker

reranker = Reranker(size="22.7m")
reranker.rank("who wrote hamlet", [
    "Hamlet is a tragedy written by William Shakespeare.",
    "The capital of France is Paris.",
])
# → [(0, 0.915...), (1, 0.301...)]     (original index, score), best first

reranker.score("who wrote hamlet", ["Hamlet is a tragedy by Shakespeare."])
# → [0.912...]
```

| `size=` | Parameters | Base model | Best for |
|---|---|---|---|
| `"22.7m"` (default) | 22.7M (23 MB) | MiniLM-L6 | Speed and CPU serving |
| `"150m"` | 150M | ModernBERT-base | Accuracy on factual questions |

Both rerankers are English only.

---

## Embedder

Sentence embeddings for Hausa, Yorùbá and Igbo that work across the three languages: a Hausa query can find a Yorùbá document.

```python
from olaverse import Embedder

embedder = Embedder()
vectors = embedder.encode(["bawo ni", "sannu"])
embedder.similarity(vectors[0], vectors[1])
```

Use it for cross-lingual search, clustering and finding duplicates. Nigerian Pidgin isn't covered.

---

## Training data

The datasets behind these models are public:

```python
from olaverse import load_dataset

pairs = load_dataset("reranker-general-en-llm-judged", "pairs-graded", split="train")   # 844k graded pairs
triplets = load_dataset("reranker-general-en-llm-judged", "triplets", split="train")    # 82k with hard negatives
```

See [Datasets](datasets.md).

---

Full parameter lists: [API reference → Retrieval](reference.md#retrieval). Model cards: [mist-reranker-22.7M](https://huggingface.co/olaverse/mist-reranker-22.7M) · [mist-reranker-150m](https://huggingface.co/olaverse/mist-reranker-150m) · [naija-embed-base](https://huggingface.co/olaverse/naija-embed-base).
