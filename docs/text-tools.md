# Text tools

Small helpers for preparing text: normalization for text-to-speech, stopword lists, PII masking and cleaning. All are in the base install and run on CPU.

---

## Text-to-speech normalization

`TTSNormalizer` rewrites text the way it should be spoken, for example expanding abbreviations. It has rules for Yorùbá (`"yo"`), Igbo (`"ig"`) and Nigerian Pidgin (`"pcm"`). Any other code is accepted but changes nothing.

```python
from olaverse import TTSNormalizer

TTSNormalizer(lang="yo").normalize("Dr. Ade lo si oja lana")
# → 'Dọ́kítà Ade lo si oja lana'

TTSNormalizer(lang="ig").normalize("Prof. Obi ra ulo")
# → 'Purofesọ Obi ra ulo'
```

!!! warning "Numbers and currency aren't spoken correctly yet"
    Amounts are read digit by digit and currency symbols are left in place: `"O san ₦1,200"` becomes `'O san ₦ ọ̀kan , éjì òdo òdo'`. Expand numbers yourself before normalizing if they matter.

---

## Nigerian Pidgin normalization

`NaijaNormalizer` first expands informal spellings (SMS shorthand like `2moro`, `tnx`, `nd`), then normalizes as above.

```python
from olaverse import NaijaNormalizer

norm = NaijaNormalizer()
norm.normalize("abeg, 2moro na Sunday")
# → 'abeg, tomorrow na Sunday'

norm.normalize("Oga, 2moro na Sunday. Call am nd tell am 2 come.")
# → 'Oga, tomorrow na Sunday. Call am and tell am two come.'
```

!!! warning "Known problems"
    Standalone digits become number words, so `2` meaning *to* becomes `two` and `4` meaning *for* becomes `four`. `normalize_informal()`, which only expands spellings, also turns the Pidgin word `dey` into `they`. Check the output before using it for speech.

---

## Stopwords

Stopword lists for Yorùbá, Igbo, Hausa and Nigerian Pidgin, as `frozenset`s.

```python
from olaverse import YORUBA_STOPWORDS, get_stopwords, filter_stopwords

"ni" in YORUBA_STOPWORDS                                        # → True
get_stopwords("yor")                                             # also "yo"; "ibo"/"ig", "hau"/"ha", "pcm"

filter_stopwords(["Bawo", "ni", "Ade", "ati", "Sade", "dara"], "yor")
# → ['Ade', 'Sade', 'dara']
```

The lists work with scikit-learn: `TfidfVectorizer(stop_words=list(get_stopwords("yor")))`.

There's no English list yet: `get_stopwords("eng")` returns an empty set.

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
