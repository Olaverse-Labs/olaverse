# Questions and titles

Three generators, each for its own job: the questions a passage answers (useful for building search and retrieval training data); exam items, quizzes and coaching questions to order; and a short title for a chat.

---

## Question generation

```python
from olaverse import MISTQuestionGenerator

qg = MISTQuestionGenerator("mist-qg-1.1")
qg.generate(passage, n=2, language="Hausa", question_language="English")
# → ['...?', '...?']
```

Install with `pip install olaverse[deeplearning]`.

### Choose a model

| Model | Size | Passage languages | Questions in another language |
|---|---|---|---|
| `mist-qg-1.1` | 4B | 324 | yes |
| `mist-qg-1.0` | 4B | 324 | English and French only |
| `mist-qg-1.5b` | 1.5B | 25 | no |

Start with `mist-qg-1.1`. `MISTQuestionGenerator()` with no argument still loads `mist-qg-1.5b`, so existing code keeps working.

### MIST-QG 1.1 and 1.0

```python
qg = MISTQuestionGenerator("mist-qg-1.1")

qg.generate(passage, n=3, language="yo")                    # questions in Yorùbá
qg.generate(passage, n=1, language="English", question_language="Japanese")
qg.generate(passage, n=None, language="English")            # let the model decide how many
qg.generate_batch(passages, n=2, language="English")        # many passages at once
```

- **Languages.** `language` is the passage's language: a code (`"yo"`, `"yor"`) or an English name (`"Yoruba"`). Names the library doesn't know are passed to the model as written.
- **Questions in another language.** Any passage can get questions in English or French. An English or French passage can also get them in 30 more languages, including Arabic, Hindi, Chinese, Swahili, Amharic, Hausa, Yorùbá, Igbo, Zulu and Somali. Passages in those 30 languages can go to any other of the 30.
- **How many.** Questions in another language come back exactly as asked, 1 to 5. In the same language, asking for more than 2 may return fewer if the passage doesn't support more distinct questions. Exact repeats are removed.
- **Long passages** are split into pieces of about 2,000 characters. The questions you ask for are spread over the pieces, at most 5 each.
- **Randomness.** Generation samples with the model card's settings. Pass `temperature=0` for the same output every time.
- `MISTQuestionGenerator.build_prompt(...)` returns the exact prompt, if you run the model with vLLM or llama.cpp ([GGUF builds](https://huggingface.co/olaverse/MIST-QG-1.1-GGUF)).

### MIST-QG-1.5b

```python
qg = MISTQuestionGenerator()                 # mist-qg-1.5b
qg.generate(french_passage, n=3, language="fra")
```

Questions always come back in the passage's language; it doesn't translate. It supports 25 languages: `eng, fra, deu, spa, por, ita, nld, rus, pol, tur, vie, ind, hin, jpn, kor, yor, ibo, hau, swh, amh, zul, xho, sna, som, afr`. Amharic, Somali and Shona are weaker, and using them prints a warning.

### Hosted

The hosted API serves `mist-qg-1.1`:

```python
from olaverse import Client

Client().generate_questions(passage, n=2, question_language="English")
```

---

## Questions to order

`MISTQuestionWriter` runs MIST-QG-Instruct, which writes questions for teaching: exam items from a text, lesson quizzes, and coaching questions on a student's story.

```python
from olaverse import MISTQuestionWriter

writer = MISTQuestionWriter("mist-qg-instruct-1.0")

for item in writer.exam(chapter, subject="Biology", n=5):
    print(item["question"], item["options"], item["answer"])
```

| Model | Size | Runs on |
|---|---|---|
| `mist-qg-instruct-1.0` | 4B | Your GPU or the hosted API |
| `mist-qg-instruct-large-1.0` | 9B | Your GPU |

Install with `pip install olaverse[deeplearning]`. A model writes the answers too, so have a teacher check them before students see them.

### Exam items

```python
writer.exam(chapter, "Physics", type="short_answer", n=8, difficulty="hard")
writer.exam(chapter, "History", n=10, options=5, style="negative", language="French")
```

- **Types:** `mcq`, `true_false`, `fill_gap`, `short_answer` and `questions` (open).
- **Styles, for multiple choice:** `mix`, `completion`, `direct`, `negative` and `application`.
- **Long sources** are split into sections, and the items are spread over them.
- Repeats and malformed items are left out, so you may get fewer than you asked for, with a warning.

### Lesson quizzes

```python
writer.quiz(
    {"title": "How rivers shape the land", "subject": "Geography",
     "key_learning_points": ["Rivers erode their banks and bed", "Slow water drops what it carries"],
     "misconceptions": ["Rivers never change course"]},
    items={"mcq": 4, "match": 1, "short_answer": 1},
)
```

Types: `mcq`, `mcq_multi` (several right answers), `fill_gap`, `short_answer`, `match` and `order`, up to 12 in all. Pass `quiz="starter"` with `prior_knowledge` to check what pupils need before the lesson.

### Story coaching

```python
result = writer.coach(draft, age="11-12", language="Swedish")
result["goal"]          # {'evidence': '...', 'status': 'weak'}
result["questions"]     # [{'focus': 'goal', 'question': '...'}, ...]
```

The questions ask about what the student wrote. The model is trained not to suggest plot, but about one question in five still does.

### Languages

34 languages, by code or English name (`olaverse.llm.QW_LANGUAGES`). Results are best in English and the larger European and Asian languages. Polish, Hindi, Bengali, Urdu, Thai, Tamil, Telugu, Swahili, Amharic, Hausa, Yorùbá, Igbo, Zulu and Somali are not yet recommended, and using them prints a warning.

### Hosted

```python
from olaverse import Client

client = Client()
client.write_exam(chapter, "Biology", n=10)["items"]
client.write_quiz(lesson, items={"mcq": 4})["items"]
client.coach_story(draft)["questions"]
```

The hosted API also checks answers against the source and replaces items that fail, which the local class doesn't do. To run the model on a server of your own, `exam_messages`, `quiz_messages` and `coach_messages` return the exact prompts (turn thinking off).

---

## Chat titles

`MISTTitleGenerator` writes a short title from a user's first message, for chat sidebars.

```python
from olaverse import MISTTitleGenerator

tg = MISTTitleGenerator()                    # mist-tg-0.3b, 300M parameters
tg.generate("My laptop keeps freezing every time I open more than five browser tabs, any idea why?")
# → 'Laptop Freezing Impact'
tg.generate_batch(["How do I center a div in CSS?", "What makes Yoruba tonal?"])
# → ['CSS Centering Div In CSS', 'Yoruba Tonal Language']
```

- Pass the user's first message as it is. Only the first 256 bytes are read.
- It's trained on English. Other Latin-script languages often work but aren't guaranteed. Non-Latin scripts (Chinese, Korean, Hindi, Amharic and others) don't work: the model returns unrelated English rather than an error.
- Install with `pip install olaverse[deeplearning]`.

---

Full parameter lists: [API reference → Questions and titles](reference.md#questions-and-titles).
