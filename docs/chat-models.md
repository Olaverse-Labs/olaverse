# Chat models

General chat models from 8B to 140B parameters (the MIST family), and LegalPeace for contract analysis.

---

## MIST

MIST models are merges of strong Llama 3.1 models. The `MIST` class sets the right stop tokens and sampling settings for each one; without them the models tend to repeat themselves or not stop.

```python
from olaverse import MIST

model = MIST(size="8b")
model.load()
model.generate("Explain what makes Yoruba a tonal language.")
```

### Choose a size

| `size=` | Model | Speed | GPU memory (bfloat16 / 4-bit) | Best for |
|---|---|---|---|---|
| `"8b"` or `"mini"` | MIST-Mini-8B | ~63 tokens/s | 16 GB / 6 GB | Everyday use |
| `"thinking"` | MIST-Mini-8B-Thinking | ~55 tokens/s | 16 GB / 6 GB | Step-by-step reasoning |
| `"70b"` | MIST-1-70B | ~23 tokens/s | 140 GB / 40 GB | Detailed, structured answers |
| `"140b"` | MIST-1-140B | ~8 tokens/s | 280 GB / 70 GB | The hardest questions |
| `"140b-4bit"` | MIST-1-140B-4bit | ~8 tokens/s | 70 GB | 140B on one large GPU |

### Run locally

Needs `pip install olaverse[deeplearning]` and a GPU.

```python
model = MIST(size="8b", quantize=True)   # 4-bit: runs the 8B model on a 6 GB GPU
model.load()

model.chat([
    {"role": "user", "content": "What is the capital of Nigeria?"},
    {"role": "assistant", "content": "The capital of Nigeria is Abuja."},
    {"role": "user", "content": "What languages are spoken there?"},
])
```

The Thinking model writes its reasoning in `<think>...</think>` before the answer. Its system prompt is set for you.

### Run on a hosted server

Needs `pip install olaverse[hosted]`. MIST is not served by the Olaverse API; use [Featherless](https://featherless.ai) or your own vLLM server.

```python
import os
from olaverse import MIST

model = MIST(size="70b", endpoint="featherless", api_key=os.environ["FEATHERLESS_API_KEY"])
model.generate("Summarise the differences between MIST 70B and 140B.")

for chunk in model.generate("Tell me about Lagos.", stream=True):   # streaming, hosted only
    print(chunk, end="")

MIST(size="140b", endpoint="https://your-endpoint.modal.run")       # any OpenAI-compatible server
```

---

## LegalPeace

A Mistral-7B fine-tuned for contract analysis and legal reasoning, run in 4-bit.

```python
from olaverse import LegalPeace

model = LegalPeace()
model.load()
model.generate("Analyze this clause: 'All disputes shall be resolved through binding "
               "arbitration in Delaware.' What are the key implications?", max_new_tokens=300)
```

Needs `pip install olaverse[legal]` and a GPU.

!!! warning "Research model"
    LegalPeace is trained mostly on US legal data. Have a qualified lawyer check anything it produces.

---

Full parameter lists: [API reference → Chat models](reference.md#chat-models). Model cards: [MIST-Mini-8B](https://huggingface.co/olaverse/MIST-Mini-8B) · [MIST-Mini-8B-Thinking](https://huggingface.co/olaverse/MIST-Mini-8B-Thinking) · [MIST-1-70B](https://huggingface.co/olaverse/MIST-1-70B) · [MIST-1-140B](https://huggingface.co/olaverse/MIST-1-140B) · [legal-peace-v1.0](https://huggingface.co/olaverse/legal-peace-v1.0).
