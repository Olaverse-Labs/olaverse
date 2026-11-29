"""Regression tests for the text-tool fixes: numbers, currency, Pidgin SMS
spellings, unsupported languages and English stopwords."""
import pytest

from olaverse import (
    ENGLISH_STOPWORDS, NaijaNormalizer, TTSNormalizer, filter_stopwords, get_stopwords,
)
from olaverse.nlp.normalization import english_cardinal


# ─── numbers and currency ────────────────────────────────────────────────────

@pytest.mark.parametrize("n,words", [
    (0, "zero"), (13, "thirteen"), (45, "forty-five"), (100, "one hundred"),
    (105, "one hundred and five"), (999, "nine hundred and ninety-nine"),
    (1200, "one thousand two hundred"), (2026, "two thousand and twenty-six"),
    (45000, "forty-five thousand"),
    (112430, "one hundred and twelve thousand four hundred and thirty"),
    (1_000_005, "one million and five"),
])
def test_english_cardinal(n, words):
    assert english_cardinal(n) == words


def test_yoruba_amount_is_one_number_with_currency_after():
    # Previously: 'O san ₦ ọ̀kan , éjì òdo òdo'
    assert TTSNormalizer("yo").normalize("O san ₦1,200") == "O san ọ̀kan éjì òdo òdo náírà"


def test_igbo_reads_digits_and_currency():
    assert TTSNormalizer("ig").normalize("₦25") == "abụo ise naịra"


def test_pidgin_reads_whole_numbers_and_money():
    n = TTSNormalizer("pcm")
    assert n.normalize("I pay ₦1,200 for am") == "I pay one thousand two hundred naira for am"
    assert n.normalize("I pay ₦1,200.50") == "I pay one thousand two hundred naira fifty kobo"
    assert n.normalize("Na $20.00 e cost") == "Na twenty dollars e cost"
    assert n.normalize("I get 3.5 kg") == "I get three point five kg"


def test_leading_zero_is_read_digit_by_digit():
    assert TTSNormalizer("pcm").normalize("0803").startswith("zero eight zero three")


def test_abbreviations_unchanged():
    assert TTSNormalizer("yo").normalize("Dr. Ade lo si oja lana") == "Dọ́kítà Ade lo si oja lana"
    assert TTSNormalizer("ig").normalize("Prof. Obi ra ulo") == "Purofesọ Obi ra ulo"


# ─── languages ───────────────────────────────────────────────────────────────

def test_unsupported_language_raises():
    with pytest.raises(ValueError, match="no rules for 'ha'"):
        TTSNormalizer("ha")


def test_three_letter_codes_accepted():
    assert TTSNormalizer("yor").lang == "yo"
    assert TTSNormalizer("IBO").lang == "ig"


# ─── Pidgin SMS spellings ────────────────────────────────────────────────────

def test_pidgin_words_dey_and_dem_are_kept():
    # Previously 'dey' became 'they' and 'dem' became 'them'.
    n = NaijaNormalizer()
    assert n.normalize_informal("dem dey come") == "dem dey come"


def test_sms_two_and_four_become_to_and_for_in_context():
    n = NaijaNormalizer()
    assert (n.normalize("Oga, 2moro na Sunday. Call am nd tell am 2 come.")
            == "Oga, tomorrow na Sunday. Call am and tell am to come.")
    assert n.normalize("e don finish. tnx 4 d help, u r d best!") == \
        "e don finish. thanks for the help, you are the best!"
    assert n.normalize_informal("dis tin dey hard nd i no sabi wetin 2 do") == \
        "this tin dey hard and i no sabi wetin to do"


def test_two_and_four_stay_numbers_when_they_count_things():
    n = NaijaNormalizer()
    assert n.normalize("I get 2 pikin and 4 goats") == "I get two pikin and four goats"
    assert n.normalize("I pay 2,400") == "I pay two thousand four hundred"


# ─── stopwords ───────────────────────────────────────────────────────────────

def test_english_stopwords():
    assert get_stopwords("eng") is ENGLISH_STOPWORDS
    assert get_stopwords("en") is ENGLISH_STOPWORDS
    assert {"the", "and", "is", "don't"} <= ENGLISH_STOPWORDS
    assert filter_stopwords(["The", "cat", "is", "on", "the", "mat"], "eng") == ["cat", "mat"]
