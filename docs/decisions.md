# Decisions

PurpleMIST answers typed questions about a piece of text or an image: which team should handle this ticket, does the customer want a refund, how urgent is it. Every answer comes with calibrated probabilities, from a single pass over the input.

```python
from olaverse import PurpleMIST

pm = PurpleMIST("purplemist-mini-2.0")
d = pm.decide(
    {"channel": "email", "message": "I was charged twice for my order, please refund me"},
    questions={
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "payments, charges and refunds",
                              "tech": "bugs, outages, login problems"}},
        "refund": {"type": "noul", "instructions": "The customer asks for money back."},
        "urgency": {"type": "score", "instructions": "How urgent is this?",
                    "criteria": ["can wait", "this week", "today", "right now"]},
    },
)

d["team"]["choice"]          # e.g. 'billing'
d["team"]["probabilities"]   # e.g. {'billing': 0.99, 'tech': 0.01}
d["refund"]["noul"]          # the probability that the statement is true
d["urgency"]["score"]        # the expected level: 0 = "can wait", 3 = "right now"
```

Install with `pip install olaverse[deeplearning]`.

---

## Choose a model

| Model | Size | Reads images | Input length | Languages |
|---|---|---|---|---|
| `purplemist-mini-2.0` | 4B | yes | ~98,000 tokens, never cut | 19 evaluated |
| `purplemist-flash-1.0` | 7.9B | no | 2,048 tokens | English and 8 African languages |
| `purplemist-mini-1.0` | 1.9B | no | 2,048 tokens | English and African languages |

Start with `purplemist-mini-2.0`. Per its model card it matches Flash-1.0 at half the size, reads images, and never shortens long input.

---

## Questions

`questions` is a dict keyed by your own IDs. Each question has a `type`, `instructions`, and usually `criteria`:

| Type | Asks | `criteria` | Answer |
|---|---|---|---|
| `choice` | Which of these options? | `{option: description}` (a description may be `None`) | `choice`, the best option, and `probabilities` for each |
| `noul` | Is this statement true? | Optional `{"true": ..., "false": ...}` descriptions | `noul`, the probability it's true |
| `score` | Where on this scale? | A list of levels, lowest first | `score`, the expected level, and `probabilities` per level |

A score of 1.9 on a four-level scale means the answer sits between levels 1 and 2. For the single most likely level, take the highest entry in `probabilities`.

You can ask many questions about the same input in one call; they share one pass over it.

---

## Input

`state` can be a string, a dict or a list. It's shown to the model as text.

**Images** (Mini-2.0 only). Pass paths, bytes, base64 strings, data URLs or PIL images. They come before the state text, in order. The state can be left out when you send images.

```python
pm.decide("Screenshot from a user.", questions={...}, images=["screenshot.png"])
```

**Many inputs, same questions:**

```python
decisions = pm.decide_many(tickets, questions=questions)   # one Decision per ticket, in order
```

---

## Options

```python
PurpleMIST(model="purplemist-mini-2.0", device=None, dtype=None,
           max_len=None, truncate=None, image_max_tokens=None)
```

| Option | Meaning |
|---|---|
| `device` | `"cuda"`, `"mps"`, `"cpu"`, or `None` for the best available. |
| `dtype` | Precision. `None` uses the one the model was calibrated in. |
| `max_len` | Tokens per pass. Defaults to the training length. |
| `truncate` | `False` never shortens the input and raises `ValueError` if it doesn't fit. `None` keeps the model's setting (1.0 shortens, 2.0 never does). |
| `image_max_tokens` | Per-image token cap on Mini-2.0. One token covers 32×32 pixels. |

The model downloads on first use, or call `pm.load()`.

---

## Hosted

The hosted API serves `purplemist-mini-2.0` with the same question format, and returns the same `Decision` object:

```python
from olaverse import Client

d = Client().decide(ticket, questions=questions)
d["team"]["confidence"]      # hosted answers also include a confidence field
```

Hosted `choice` and `score` answers also include `confidence` (how peaked the distribution is, 0 to 1), and hosted `score` answers include a `legend`. Local answers don't have these fields. See [Hosted API](hosted-api.md).

---

Full parameter lists: [API reference → Decisions](reference.md#decisions). Model cards: [Mini-2.0](https://huggingface.co/olaverse/PurpleMIST-Mini-2.0) · [Flash-1.0](https://huggingface.co/olaverse/PurpleMIST-Flash-1.0) · [Mini-1.0](https://huggingface.co/olaverse/PurpleMIST-Mini-1.0).
