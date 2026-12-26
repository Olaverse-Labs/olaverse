"""MISTTTS: names, voices, text splitting and WAV output, with the model itself faked."""
import json
import sys
import wave

import numpy as np
import pytest

from olaverse.speech import tts as mod
from olaverse.speech.tts import MISTTTS, Speech, _language_code, _sentences

TEN = {c: mod._NAMES[c] for c in "yor hau ibo pcm ewe aka swa lug kin eng".split()}
VOICES = {"yetunde": {"name": "Yetunde", "lang": "yor", "pitch": "high"},
          "segun": {"name": "Segun", "lang": "yor", "pitch": "low"},
          "zainab": {"name": "Zainab", "lang": "hau", "pitch": "high"}}


@pytest.fixture
def tts(tmp_path, monkeypatch):
    (tmp_path / "voices.json").write_text(json.dumps(VOICES), encoding="utf-8")
    monkeypatch.setattr(MISTTTS, "_file", lambda self, name: str(tmp_path / name))
    t = MISTTTS()
    said = []

    def load():
        t._tts = type("M", (), {"sample_rate": 24000})()
        t._latents = {k: k for k in VOICES}

    def generate(text, lang, voice, temperature):
        said.append((text, lang, voice))
        return np.full(2400, 0.5, np.float32)

    t.load, t._generate, t.said = load, generate, said
    return t


@pytest.mark.parametrize("given,code", [("yor", "yor"), ("yo", "yor"), ("Yorùbá", "yor"), ("YORUBA", "yor"), ("twi", "aka"),
                                        ("Akan (Twi)", "aka"), ("Nigerian Pidgin", "pcm"), ("en", "eng")])
def test_language_names(given, code):
    assert _language_code(given, TEN) == code


def test_unknown_language_lists_the_choices():
    with pytest.raises(ValueError, match="yor"):
        _language_code("klingon", TEN)


def test_language_comes_from_the_voice_and_voice_from_the_language(tts):
    assert (tts.speak("Bawo", voice="Segun").language, tts.said[-1][2]) == ("yor", "segun")
    assert tts.speak("Sannu", language="hausa").voice == "zainab"
    assert tts.voices("yo") == ["yetunde", "segun"] and len(tts.voices()) == 3
    assert tts.voice_info("zainab")["pitch"] == "high"


def test_mistakes_are_explained_before_the_model_loads(tts):
    tts.load = lambda: pytest.fail("loaded the model")
    for kwargs, match in (({}, "language or a voice"), ({"voice": "nobody"}, "No voice"),
                          ({"voice": "nobody", "language": "yor"}, "yetunde"), ({"language": "xx"}, "does not speak")):
        with pytest.raises(ValueError, match=match):
            tts.speak("Bawo", **kwargs)
    with pytest.raises(ValueError, match="no text"):
        tts.stream("  ", voice="yetunde")


def test_a_recording_needs_a_language(tts, tmp_path):
    (tmp_path / "me.wav").write_bytes(b"x")
    with pytest.raises(ValueError, match="language"):
        tts.speak("Bawo", voice=str(tmp_path / "me.wav"))


def test_long_text_is_split_and_joined_with_a_gap(tts):
    text = " ".join(["This is a sentence that is long enough to stand on its own, so it is not joined to others."] * 3)
    pieces = list(tts.stream(text, voice="yetunde"))
    assert len(pieces) == 3
    assert len(tts.speak(text, voice="yetunde").audio) == 3 * 2400 + 2 * 3600


def test_no_words_are_lost_when_splitting():
    text = "Short. " * 5 + "word " * 200
    assert "".join(_sentences(text)).replace(" ", "") == text.replace(" ", "")
    assert all(len(s) <= 180 for s in _sentences(text))


def test_save_writes_a_wav(tmp_path):
    s = Speech(np.array([0.0, 1.0, -2.0], np.float32), 24000, "x", "yor", None)
    with wave.open(s.save(str(tmp_path / "a" / "x.wav"))) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()) == (24000, 1, 2, 3)
        assert np.frombuffer(f.readframes(3), "<i2").tolist() == [0, 32767, -32767]
    with pytest.raises(ValueError, match=".wav"):
        s.save(str(tmp_path / "x.mp3"))
    assert s._repr_html_().startswith("<audio")


def test_missing_packages_say_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "pocket_tts", None)
    with pytest.raises(ImportError, match=r"olaverse\[tts\]"):
        MISTTTS().load()


def test_wrong_kind_of_model():
    with pytest.raises(ValueError, match="mist-tts-mini-1.0"):
        MISTTTS("lid-lite-608")


def test_languages_and_voices_come_from_the_chosen_model(tmp_path):
    """A later model with other languages needs no new code, only its name."""
    (tmp_path / "voices.json").write_text(json.dumps({"awa": {"name": "Awa", "lang": "wol", "pitch": "high"},
                                                      "zed": {"name": "Zed", "lang": "zzz", "pitch": "low"}}))
    t = MISTTTS(str(tmp_path))
    assert t.languages == {"wol": "Wolof", "zzz": "zzz"}
    assert t.voices("Wolof") == t.voices("wo") == ["awa"] and t.voices("zzz") == ["zed"]
    with pytest.raises(ValueError, match="does not speak"):
        t.voices("yor")


def test_choosing_a_model():
    assert MISTTTS().repo == MISTTTS("olaverse/MIST-TTS-Mini-1.0").repo == "olaverse/MIST-TTS-Mini-1.0"
    assert MISTTTS("olaverse/MIST-TTS-Mini-9.0").repo == "olaverse/MIST-TTS-Mini-9.0"
    with pytest.raises(ValueError, match="Unknown model"):
        MISTTTS("mist-tts-mini-9.0")
    with pytest.raises(ValueError, match="not a text-to-speech"):
        MISTTTS("olaverse/lid-lite-608")


def test_the_large_models_get_guidance():
    assert mod._default_guidance(6) == 1 and mod._default_guidance(24) == 2
    assert MISTTTS(guidance=1.5).guidance == 1.5


def test_every_model_name_is_public():
    import olaverse
    assert olaverse.MISTTTS is mod.MISTTTS


@pytest.mark.slow
def test_real_model():
    pytest.importorskip("pocket_tts")
    t = MISTTTS(device="cpu")
    assert len(t.voices()) == 55 and t.languages == TEN
    a, b = (t.speak("Ẹ káàárọ̀, ṣé dáadáa ni?", voice="yetunde", seed=1) for _ in range(2))
    assert 0.8 < a.duration < 6 and np.abs(a.audio).max() > 0.05
    assert np.array_equal(a.audio, b.audio)
