# Document extraction

MIST-Extract turns a document into JSON that matches a template you write: a bank SMS, a receipt photo, an invoice, a contract. Every field comes with a calibrated confidence, so you can send uncertain values to a person and keep the rest automatic.

```python
from olaverse import MISTExtract

x = MISTExtract("mist-extract-1.0")
sms = ("Txn Alert: Your acct 0123****89 has been credited with NGN45,000.00 by ADEBAYO OLUWASEUN "
       "on 03/11/2026 14:22. Desc: rent share. Avail Bal: NGN112,430.55")

r = x.extract(sms, template={"amount": "number", "currency": "string",
                             "sender": "verbatim-string", "direction": ["credit", "debit"]})
r.data          # e.g. {'amount': 45000, 'currency': 'NGN', 'sender': 'ADEBAYO OLUWASEUN', 'direction': 'credit'}
r.confidence    # e.g. {'amount': 0.99, 'currency': 0.99, 'sender': 0.78, 'direction': 0.99}
```

Install with `pip install olaverse[deeplearning]`.

---

## Choose a model

| Model | Size | Notes |
|---|---|---|
| `mist-extract-1.0` | 4B | More accurate |
| `mist-extract-flash-1.0` | 2B | Faster, half the memory |

Both read text, images, or both, in English and African languages.

---

## Templates

A template is a dict (or a JSON string) whose leaves say what type each field is:

| Leaf | Meaning |
|---|---|
| `"verbatim-string"` | Copied exactly from the document |
| `"string"` | Text, may be tidied |
| `"number"`, `"integer"` | A number without currency symbols or separators |
| `"date"`, `"date-time"` | ISO format: `2026-03-15` |
| `"boolean"` | `true` or `false` |
| `["cash", "card"]` | Pick one |
| `[["cash", "card"]]` | Pick any number |
| `["string"]` | A list of values |
| `[{...}]` | A list of objects, such as line items |

A value that isn't in the document comes back as `None`; an empty list as `[]`.

```python
template = {
    "merchant": "string",
    "total": "number",
    "date": "date",
    "items": [{"name": "string", "price": "number"}],
}
```

---

## Input

```python
x.extract(text, template=template)                       # text
x.extract(template=template, image="receipt.jpg")        # photo or scan
x.extract(text, template=template, image=photo_bytes)    # both
x.extract(text, template=template, instructions="Dates are day/month/year")
```

`image` takes a path, bytes, base64, a data URL or a PIL image. `instructions` adds guidance in plain language. Treat date order with care: in our tests the Flash model still read `03/11/2026` as 11 March despite a day/month/year instruction.

**Many documents:**

```python
results = x.extract_many(documents, template=template, batch_size=4)
```

Each document can be a string, or a dict with `text`, `image`, and its own `template` or `instructions`.

---

## Results

`extract` returns an `Extraction`:

| Field | Meaning |
|---|---|
| `ok` | `True` if the model produced valid JSON |
| `data` | The filled-in template, or `None` if `ok` is `False` |
| `confidence` | Same shape as `data`, a probability for each field |
| `error` | Why it failed, when `ok` is `False` |

`r["total"]` is the same as `r.data["total"]`.

---

## Options

```python
MISTExtract(model="mist-extract-1.0", device=None, dtype=None, max_new_tokens=4096)
```

`device` is `"cuda"`, `"mps"`, `"cpu"`, or `None` for the best available. `dtype=None` uses bfloat16 on a GPU and float32 on CPU. The model downloads on first use, or call `x.load()`.

---

## Hosted

The hosted API serves `mist-extract-1.0` with the same templates, and returns the same `Extraction` object:

```python
from olaverse import Client

r = Client().extract(sms, template=template)
Client().extract_many(documents, template=template)    # 16 per request, batched for you
```

See [Hosted API](hosted-api.md).

---

Full parameter lists: [API reference → Extraction](reference.md#extraction). Model cards: [MIST-Extract-1.0](https://huggingface.co/olaverse/MIST-Extract-1.0) · [MIST-Extract-Flash-1.0](https://huggingface.co/olaverse/MIST-Extract-Flash-1.0).
