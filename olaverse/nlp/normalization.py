"""
TTS Text Normalization
======================
Handles text normalization for Text-to-Speech: expanding numbers, abbreviations,
and symbols into their spoken forms for Yoruba, Igbo, and Nigerian Pidgin.
"""

import re

# ── Abbreviation expansion tables ─────────────────────────────────────────────
ABBREVIATIONS = {
    "yo": {
        "mr.":   "Míṣìtà",
        "mrs.":  "Mísìsì",
        "ms.":   "Mísì",
        "dr.":   "Dọ́kítà",
        "prof.": "Pùrọ̀fẹ́sọ̀",
        "st.":   "Sẹ́nítì",
        "lt.":   "Liẹtenanti",
        "gen.":  "Gbogbogbo",
        "govt":  "Ìjọba",
        "govt.": "Ìjọba",
        "no.":   "nọ́mbà",
        "etc.":  "àti bẹ́ẹ̀bẹ́ẹ̀ lọ",
    },
    "ig": {
        "mr.":   "Mista",
        "mrs.":  "Misis",
        "ms.":   "Mis",
        "dr.":   "Dọkịta",
        "prof.": "Purofesọ",
        "st.":   "Senti",
        "lt.":   "Lietinanọ",
        "gen.":  "Jeneral",
        "govt":  "Gọọmentị",
        "govt.": "Gọọmentị",
        "no.":   "nọmba",
        "etc.":  "na ndị ọzọ",
    },
    "pcm": {
        "mr.":   "Mista",
        "mrs.":  "Misis",
        "ms.":   "Mis",
        "dr.":   "Dokita",
        "prof.": "Profesa",
        "st.":   "Senta",
        "lt.":   "Leftenant",
        "gen.":  "Jeneral",
        "bro":   "broda",
        "bros":  "broda",
        "sis":   "sista",
        "govt":  "goment",
        "govt.": "goment",
        "no.":   "numba",
        "nig.":  "naija",
        "etc.":  "and so on",
        "pls":   "please",
        "plz":   "please",
        "btw":   "by the way",
        "fyi":   "for your information",
        "lol":   "laugh",
        "smh":   "shake my head",
        "imo":   "in my opinion",
    },
}

# ── Digit-to-spoken-word tables ────────────────────────────────────────────────
DIGITS = {
    "yo": {
        "0": "òdo",      "1": "ọ̀kan",   "2": "éjì",
        "3": "ẹ́ta",     "4": "ẹ́rin",   "5": "árùn-ún",
        "6": "ẹ́fà",     "7": "éje",     "8": "ẹ́jọ",
        "9": "ẹ́sàn-án",
    },
    "ig": {
        "0": "efu",      "1": "otu",     "2": "abụo",
        "3": "atọ",      "4": "anọ",     "5": "ise",
        "6": "isi",      "7": "asaa",    "8": "asatọ",
        "9": "itoolu",
    },
    "pcm": {
        "0": "zero",     "1": "one",     "2": "two",
        "3": "three",    "4": "four",    "5": "five",
        "6": "six",      "7": "seven",   "8": "eight",
        "9": "nine",
    },
}


# Spoken currency names, said after the amount ("₦1,200" → "... naira").
CURRENCY_WORDS = {
    "yo":  {"₦": "náírà"},
    "ig":  {"₦": "naịra"},
    "pcm": {"₦": "naira", "$": "dollars", "£": "pounds", "€": "euros"},
}
# Pidgin: the hundredth part, for amounts like "₦1,200.50" → "... naira fifty kobo".
_MINOR_UNITS = {"₦": "kobo", "$": "cents", "£": "pence", "€": "cents"}

# An amount: optional currency symbol, digits with optional thousands
# separators, optional decimal part.
_AMOUNT_RE = re.compile(
    r"(?P<cur>[₦$£€])?\s?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<dec>\d+))?"
)

_LANG_ALIASES = {"yor": "yo", "ibo": "ig"}

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = [(10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")]


def english_cardinal(n: int) -> str:
    """Spell out an integer the way Nigerian and British English say it.

    ``105`` → ``'one hundred and five'``, ``1200`` → ``'one thousand two hundred'``,
    ``2026`` → ``'two thousand and twenty-six'``. Nigerian Pidgin reads numbers
    this way, so ``TTSNormalizer("pcm")`` uses it.
    """
    if n < 0:
        return "minus " + english_cardinal(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + ("-" + _ONES[ones] if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return _ONES[hundreds] + " hundred" + (" and " + english_cardinal(rest) if rest else "")
    for size, word in _SCALES:
        if n >= size:
            head, rest = divmod(n, size)
            words = english_cardinal(head) + " " + word
            if rest:
                words += (" and " if rest < 100 else " ") + english_cardinal(rest)
            return words
    raise AssertionError("unreachable")  # pragma: no cover


class TTSNormalizer:
    """
    Normalizes text for TTS processing by expanding numbers, abbreviations, and
    symbols into their spoken equivalents.

    Numbers: thousands separators and decimals are read as one amount, and a
    currency symbol before an amount is spoken after it. Nigerian Pidgin reads
    whole numbers as English words (``"₦1,200"`` → ``"one thousand two hundred
    naira"``). Yoruba and Igbo read the digits one by one in that language,
    because their own number systems are not implemented yet.

    Args:
        lang: Target language. One of ``'yo'`` (Yoruba), ``'ig'`` (Igbo),
              ``'pcm'`` (Nigerian Pidgin); ``'yor'`` and ``'ibo'`` also work.
              Defaults to ``'yo'``.

    Raises:
        ValueError: If ``lang`` is not one of these.
    """

    SUPPORTED_LANGUAGES = ("yo", "ig", "pcm")

    def __init__(self, lang: str = "yo"):
        code = lang.lower().strip()
        code = _LANG_ALIASES.get(code, code)
        if code not in self.SUPPORTED_LANGUAGES:
            raise ValueError(
                f"TTSNormalizer has no rules for {lang!r}. "
                f"Supported: 'yo' (Yoruba), 'ig' (Igbo), 'pcm' (Nigerian Pidgin)."
            )
        self.lang = code
        self.abbrev_map = ABBREVIATIONS.get(self.lang, {})
        self.digit_map = DIGITS.get(self.lang, {})
        self.currency_map = CURRENCY_WORDS.get(self.lang, {})

        if self.abbrev_map:
            escaped = [re.escape(k) for k in sorted(self.abbrev_map, key=len, reverse=True)]
            self.abbrev_re = re.compile(
                r'\b(?:' + '|'.join(escaped) + r')(?!\w)',
                flags=re.IGNORECASE,
            )
        else:
            self.abbrev_re = None

    def _replace_abbreviations(self, match: re.Match) -> str:
        return self.abbrev_map.get(match.group(0).lower(), match.group(0))

    def expand_abbreviations(self, text: str) -> str:
        """Expand abbreviations to their spoken forms."""
        if not text or not self.abbrev_re:
            return text
        return self.abbrev_re.sub(self._replace_abbreviations, text)

    def _digits(self, digits: str) -> str:
        return " ".join(self.digit_map.get(d, d) for d in digits)

    def _say_number(self, integer: str, decimals: str = None) -> str:
        # A leading zero means an identifier (phone number, code), not a
        # quantity: "0803" is "zero eight zero three", not "eight hundred and three".
        if self.lang == "pcm" and not (len(integer) > 1 and integer.startswith("0")):
            words = english_cardinal(int(integer))
            if decimals:
                words += " point " + self._digits(decimals)
            return words
        words = self._digits(integer)
        if decimals:
            words += " , " + self._digits(decimals)
        return words

    def expand_numbers(self, text: str) -> str:
        """Expand amounts and numbers to spoken words.

        ``"1,200"`` is one number, not ``1``, ``,`` and ``200``. A currency
        symbol before an amount is spoken after it, in this language.
        """
        if not text or not self.digit_map:
            return text

        def _replace(m: re.Match) -> str:
            integer, dec, cur = m.group("int").replace(",", ""), m.group("dec"), m.group("cur")
            if self.lang == "pcm" and cur in self.currency_map and dec and len(dec) == 2:
                spoken = f"{english_cardinal(int(integer))} {self.currency_map[cur]}"
                if int(dec):
                    spoken += f" {english_cardinal(int(dec))} {_MINOR_UNITS[cur]}"
                return f" {spoken} "
            spoken = self._say_number(integer, dec)
            if cur:
                word = self.currency_map.get(cur)
                spoken = f"{spoken} {word}" if word else f"{cur} {spoken}"
            return f" {spoken} "

        return re.sub(r'\s+', ' ', _AMOUNT_RE.sub(_replace, text)).strip()

    def normalize(self, text: str) -> str:
        """
        Run the full normalization pipeline: abbreviations → numbers.

        Args:
            text: Raw input text.

        Returns:
            Normalized text ready for phonetic processing.
        """
        if not text:
            return ""
        text = self.expand_abbreviations(text)
        text = self.expand_numbers(text)
        return text


class NaijaNormalizer(TTSNormalizer):
    """
    Extended text normalizer for **Nigerian Pidgin English** (Naija / ``pcm``).

    Inherits the full ``TTSNormalizer`` pipeline and adds Pidgin-specific
    informal spelling normalization — collapsing common alternate spellings
    to a canonical spoken form before TTS processing.

    Args:
        canonical: If ``True`` (default), apply informal-spelling normalization
                   before the standard abbreviation + number pipeline.
                   Set to ``False`` to use only the base ``TTSNormalizer`` behaviour.

    Example::

        from olaverse.nlp import NaijaNormalizer

        norm = NaijaNormalizer()
        norm.normalize("Oga, e don finish. Call am 2moro.")
        # → 'Oga, e don finish. Call am tomorrow.'
    """

    # Common Pidgin informal spellings → canonical form for TTS
    _INFORMAL: dict = {
        "2moro":  "tomorrow",
        "2day":   "today",
        "2nite":  "tonight",
        "4ward":  "forward",
        "b4":     "before",
        "luv":    "love",
        "hav":    "have",
        "wiv":    "with",
        "dis":    "this",
        "dat":    "that",
        "d":      "the",
        "u":      "you",
        "ur":     "your",
        "r":      "are",
        "nd":     "and",
        "n":      "and",
        "ok":     "okay",
        "kk":     "okay",
        "cuz":    "because",
        "cos":    "because",
        "tho":    "though",
        "thru":   "through",
        "nite":   "night",
        "morn":   "morning",
        "evri":   "every",
        "hw":     "how",
        "whr":    "where",
        "wen":    "when",
        "wot":    "what",
        "hv":     "have",
        "nt":     "not",
        "dnt":    "don't",
        "cnt":    "can't",
        "wnt":    "won't",
        "shd":    "should",
        "cld":    "could",
        "wld":    "would",
        "pls":    "please",
        "plz":    "please",
        "thnks":  "thanks",
        "tnx":    "thanks",
        "lol":    "laugh",
        "omg":    "oh my God",
        "smh":    "shake my head",
        "tbh":    "to be honest",
    }

    # In SMS spelling "2" often means "to" and "4" means "for". They are only
    # read that way when the next word makes it clear ("tell am 2 come",
    # "tnx 4 d help"); otherwise they stay numbers ("I get 2 pikin").
    _TO_BEFORE = frozenset({
        "come", "go", "see", "do", "make", "talk", "buy", "eat", "call", "tell", "know",
        "be", "get", "give", "take", "send", "bring", "help", "reach", "pay", "sleep",
        "work", "school", "house", "market", "church", "town", "me", "you", "u", "am",
        "us", "them", "una", "d", "di", "the", "dat", "dis", "my", "your", "ur",
    })
    _FOR_BEFORE = frozenset({
        "d", "di", "the", "you", "u", "me", "am", "us", "una", "him", "her", "them",
        "my", "your", "ur", "our", "their", "everybody", "everyone", "all", "dat", "dis",
        "that", "this", "real", "sure", "free", "now", "today", "tomorrow", "2moro",
    })
    _SMS_DIGIT_RE = re.compile(r"(?<![\w.,])([24])(?=\s+([^\W\d_]+))")

    def __init__(self, canonical: bool = True):
        super().__init__(lang="pcm")
        self.canonical = canonical

        if self._INFORMAL:
            escaped = [re.escape(k) for k in sorted(self._INFORMAL, key=len, reverse=True)]
            self._informal_re = re.compile(
                r'\b(?:' + '|'.join(escaped) + r')\b',
                flags=re.IGNORECASE,
            )
        else:
            self._informal_re = None

    def _replace_informal(self, match: re.Match) -> str:
        return self._INFORMAL.get(match.group(0).lower(), match.group(0))

    def _replace_sms_digit(self, match: re.Match) -> str:
        digit, following = match.group(1), match.group(2).lower()
        if digit == "2" and following in self._TO_BEFORE:
            return "to"
        if digit == "4" and following in self._FOR_BEFORE:
            return "for"
        return digit

    def normalize_informal(self, text: str) -> str:
        """Collapse Pidgin informal spellings to canonical spoken forms.

        Pidgin words such as ``dey`` and ``dem`` are kept: they are not
        misspellings of "they" and "them". A lone ``2`` or ``4`` becomes "to" or
        "for" only when the next word makes that reading clear.
        """
        if not text:
            return text
        text = self._SMS_DIGIT_RE.sub(self._replace_sms_digit, text)
        if not self._informal_re:
            return text
        return self._informal_re.sub(self._replace_informal, text)

    def normalize(self, text: str) -> str:
        """
        Full normalization pipeline for Pidgin:
        informal spellings → abbreviations → numbers.

        Args:
            text: Raw Pidgin input text.

        Returns:
            TTS-ready normalized text.
        """
        if not text:
            return ""
        if self.canonical:
            text = self.normalize_informal(text)
        text = self.expand_abbreviations(text)
        text = self.expand_numbers(text)
        return text
