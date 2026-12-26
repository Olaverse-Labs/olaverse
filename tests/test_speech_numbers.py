"""Numbers, dates, money and units written out before they are spoken."""
import warnings

import pytest

from olaverse.speech.numbers import SPOKEN_LANGUAGES, spoken

OWN = [
    ("swa", "watu 1,234", "watu elfu moja mia mbili thelathini na nne"),
    ("swa", "35% tarehe 12/09/2026", "asilimia thelathini na tano tarehe kumi na mbili Septemba elfu mbili ishirini na sita"),
    ("swa", "0 au 100", "sifuri au mia moja"),
    ("hau", "18, 121, 1,500", "goma sha takwas, ɗari da ashirin da ɗaya, dubu da ɗari biyar"),
    ("hau", "Naira ₦1,500", "Naira dubu da ɗari biyar"),
    ("ibo", "11, 20, 121", "iri na otu, iri abụọ, otu narị na iri abụọ na otu"),
    ("yor", "₦1200", "náírà ọ̀kan èjì òdo òdo"),
    ("pcm", "I pay ₦1,200.50 for 2 goats", "I pay one thousand two hundred naira fifty kobo for two goats"),
]
WITH_PACKAGE = [
    ("eng", "Preheat to 220°C.", "Preheat to two hundred and twenty degrees Celsius."),
    ("eng", "It was -5 °C, or −3.", "It was minus five degrees Celsius, or minus three."),
    ("eng", "on 12/09/2026 at 14:30", "on the twelfth of September twenty twenty-six at fourteen thirty"),
    ("eng", "on the 2026-12-25", "on the twenty-fifth of December twenty twenty-six"),
    ("eng", "$3.50, £1 and $5 million", "three dollars fifty, one pound and five million dollars"),
    ("eng", "code AB-4471-Z, seat 14C, COVID-19", "code A B, four four seven one, Z, seat fourteen C, COVID nineteen"),
    ("eng", "Call 0803 123 4567", "Call zero eight zero three, one two three, four five six seven"),
    ("eng", "the 1980s, 1st, 5-10 km", "the nineteen eighties, first, five to ten kilometres"),
    ("fra", "9 000 ans, 3,5 % le 1/5/2026 à 21:00",
     "neuf mille ans, trois virgule cinq pour cent le premier mai deux mille vingt-six à vingt et une heures"),
    ("spa", "4.544 casos, 21 €, la 2ª", "cuatro mil quinientos cuarenta y cuatro casos, veintiún euros, la segunda"),
    ("por", "1.200,50 €", "mil e duzentos euros e cinquenta"),
    ("deu", "am 12.09.2026 um 14:30 Uhr", "am zwölften September zweitausendsechsundzwanzig um vierzehn Uhr dreißig"),
    ("ita", "1 kg, 21 €", "un chilo, ventuno euro"),
    ("nld", "200 km/h", "tweehonderd kilometer per uur"),
    ("pol", "1 km, 2 km, 5 km, 22 zł o 14:30",
     "jeden kilometr, dwa kilometry, pięć kilometrów, dwadzieścia dwa złote o czternastej trzydzieści"),
]


@pytest.mark.parametrize("lang,text,said", OWN)
def test_own_rules(lang, text, said):
    assert spoken(text, lang) == said


@pytest.mark.parametrize("lang,text,said", WITH_PACKAGE)
def test_with_num2words(lang, text, said):
    pytest.importorskip("num2words")
    assert spoken(text, lang) == said


@pytest.mark.parametrize("lang", SPOKEN_LANGUAGES)
def test_no_digit_is_ever_left_and_nothing_crashes(lang):
    pytest.importorskip("num2words")
    text = ("0 007 1.2.3 1,2,3 99/99/2026 31/02 25:99 10:15:30 5-10-20 3:2 1/2 12345678901234567890 $1 billion €0.05 "
            "H2O mp3 x2 2x 5° 1st 1er 2ª 3.º #1 @2 1e5 ½5 +44 20 7946 0958 2026-13-45 -0 100% 1.234.567,89 1,234,567.89")
    assert not any(c in "0123456789" for c in spoken(text, lang))


def test_text_without_numbers_and_languages_without_rules_stay_as_they_are():
    assert spoken("A  B & C - d", "eng") == "A  B & C - d"
    assert spoken("abantu 25", "kin") == "abantu 25"


def test_the_voice_gets_words(tmp_path, monkeypatch):
    import json

    import numpy as np

    from olaverse.speech.tts import MISTTTS
    (tmp_path / "voices.json").write_text(json.dumps({"juma": {"name": "Juma", "lang": "swa"}, "aline": {"name": "Aline", "lang": "kin"}}))
    monkeypatch.setattr(MISTTTS, "_file", lambda self, name: str(tmp_path / name))
    tts, said = MISTTTS(), []
    tts._tts, tts._latents = type("M", (), {"sample_rate": 24000})(), {"juma": 0, "aline": 0}
    tts._generate = lambda text, *a: said.append(text) or np.ones(2400, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = tts.speak("Watu 25.", voice="juma")
    assert said == ["Watu ishirini na tano."] and result.text == "Watu 25."
    with pytest.warns(UserWarning, match="Kinyarwanda"):
        tts.speak("Abantu 25.", voice="aline")
    assert said[-1] == "Abantu 25."
