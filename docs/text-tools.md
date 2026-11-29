# Text tools

Small helpers for preparing text: normalization for text-to-speech, stopword lists, PII masking and cleaning. All are in the base install and run on CPU.

---

## Text-to-speech normalization

`TTSNormalizer` rewrites text the way it should be spoken: abbreviations, numbers and amounts of money. It supports Yorùbá (`"yo"`), Igbo (`"ig"`) and Nigerian Pidgin (`"pcm"`); `"yor"` and `"ibo"` also work. Any other code raises `ValueError`.

```python
from olaverse import TTSNormalizer

TTSNormalizer(lang="yo").normalize("Dr. Ade lo si oja lana")
# → 'Dọ́kítà Ade lo si oja lana'

TTSNormalizer(lang="ig").normalize("Prof. Obi ra ulo")
# → 'Purofesọ Obi ra ulo'
```

**Numbers and money.** A number with thousands separators or decimals is read as one amount, and a currency symbol before it is spoken after it.

```python
TTSNormalizer(lang="pcm").normalize("I pay ₦1,200.50 for am")
# → 'I pay one thousand two hundred naira fifty kobo for am'

TTSNormalizer(lang="yo").normalize("O san ₦1,200")
# → 'O san ọ̀kan éjì òdo òdo náírà'
```

- Nigerian Pidgin reads whole numbers as English words ("one hundred and five"), and knows naira and kobo, dollars, pounds and euros.
- Yorùbá and Igbo read the digits one by one: their own number systems aren't implemented yet. Expand numbers yourself first if you need them read as words.
- A number with a leading zero, like a phone number, is read digit by digit. A phone number written in spaced groups (`0803 123 4567`) only gets this for its first group.

---

## Nigerian Pidgin normalization

`NaijaNormalizer` first expands informal spellings (SMS shorthand like `2moro`, `tnx`, `nd`), then normalizes as above.

```python
from olaverse import NaijaNormalizer

norm = NaijaNormalizer()
norm.normalize("abeg, 2moro na Sunday")
# → 'abeg, tomorrow na Sunday'

norm.normalize("Oga, 2moro na Sunday. Call am nd tell am 2 come.")
# → 'Oga, tomorrow na Sunday. Call am and tell am to come.'

norm.normalize("I get 2 pikin and 4 goats")
# → 'I get two pikin and four goats'
```

In SMS spelling, `2` often means *to* and `4` means *for*. They're read that way only when the next word makes it clear (`2 come`, `4 d help`); otherwise they stay numbers. Pidgin words such as `dey` and `dem` are left as they are. `normalize_informal()` does only the spelling step, without numbers or abbreviations.

---

## Stopwords

Stopword lists for Yorùbá, Igbo, Hausa, Nigerian Pidgin and English, as `frozenset`s.

```python
from olaverse import YORUBA_STOPWORDS, get_stopwords, filter_stopwords

"ni" in YORUBA_STOPWORDS                                        # → True
get_stopwords("yor")                                             # also "yo"; "ibo"/"ig", "hau"/"ha", "pcm", "eng"/"en"

filter_stopwords(["Bawo", "ni", "Ade", "ati", "Sade", "dara"], "yor")
# → ['Ade', 'Sade', 'dara']
```

The lists work with scikit-learn: `TfidfVectorizer(stop_words=list(get_stopwords("yor")))`.

`ENGLISH_STOPWORDS` covers common English function words and contractions, for mixed Nigerian and English text.

---

## PII masking

Replaces email addresses, phone numbers, card numbers and US social security numbers with placeholders.

```python
from olaverse import mask_pii

mask_pii("Contact me at support@example.com or call +1-800-555-0199")
# → 'Contact me at [EMAIL] or call +[PHONE]'

mask_pii("My card is 4111-1111-1111-1111 and SSN 123-45-6789")
# → 'My card is [CREDIT_CARD] and SSN [SSN]'
```

A leading `+` on a phone number is left outside the placeholder.

---

## Cleaning

Removes HTML tags and URLs and collapses repeated spaces.

```python
from olaverse import clean_text

clean_text("Visit <a href='https://example.com'>our site</a>  today!")
# → 'Visit our site today!'

clean_text("Check https://example.com for details.  Multiple   spaces.")
# → 'Check for details. Multiple spaces.'

clean_text("Visit https://example.com", remove_urls=False)
# → 'Visit https://example.com'
```

---

Full parameter lists: [API reference → Text tools](reference.md#text-tools).
