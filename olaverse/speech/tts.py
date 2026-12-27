"""
MIST-TTS — text to speech in African languages, run locally.

MIST-TTS-Mini-1.0 speaks ten languages in 55 built-in voices. It is small enough
(89M parameters) to run without a GPU. Languages and voices are read from the model
you choose, so later models work through the same class.

Requires: pip install olaverse[tts]  (Python 3.10 or newer)
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import unicodedata
import warnings
import wave
from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, Iterator, List, Optional

from olaverse import registry

__all__ = ["MISTTTS", "Speech"]

# Names people may type, for this and later models. What a model really speaks comes
# from its own voices.json, so a new model needs no change here.
_NAMES = {
    "yor": "Yorùbá", "hau": "Hausa", "ibo": "Igbo", "pcm": "Nigerian Pidgin", "ewe": "Ewe",
    "aka": "Akan (Twi)", "swa": "Swahili", "lug": "Luganda", "kin": "Kinyarwanda", "eng": "English",
    "kik": "Kikuyu", "luo": "Dholuo", "nya": "Chichewa", "sna": "Shona", "lin": "Lingala", "orm": "Oromo",
    "wol": "Wolof", "bam": "Bambara", "ful": "Fula", "nyn": "Runyankole", "ach": "Acholi", "bci": "Baoulé",
    "nde": "Ndebele", "fra": "French", "por": "Portuguese", "spa": "Spanish", "deu": "German",
    "ita": "Italian", "nld": "Dutch", "pol": "Polish",
}
_ALIASES = {
    "yo": "yor", "ha": "hau", "ig": "ibo", "pidgin": "pcm", "ee": "ewe", "ak": "aka", "tw": "aka", "twi": "aka",
    "akan": "aka", "sw": "swa", "swh": "swa", "lg": "lug", "rw": "kin", "en": "eng", "ki": "kik", "ny": "nya",
    "sn": "sna", "ln": "lin", "om": "orm", "wo": "wol", "bm": "bam", "ff": "ful", "nd": "nde", "fr": "fra",
    "pt": "por", "es": "spa", "de": "deu", "it": "ita", "nl": "nld", "pl": "pol",
}
# How strongly each step follows the text and voice. Large models need 2, which takes a second run of the model per
# step. The Mini (6 layers) has it built in, and so do large models that say so in their own generation.json.
_LARGE_LAYERS, _LARGE_GUIDANCE = 24, 2.0
_GAP_SECONDS = 0.15     # silence between two sentences
_LEAD_SECONDS = 0.15    # silence before the first word, which some players and headphones would cut off
_MAX_SECONDS = 30       # the model was trained on clips of up to 30 seconds


# Expression tags a model may understand. Which ones it does is in its own expressions.json.
_TAGS = {"happy", "sad", "angry", "afraid", "excited", "surprised", "whisper", "laugh", "sigh", "cough"}


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.strip().lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def _language_code(language: str, spoken: Dict[str, str]) -> str:
    """The code in ``spoken`` (code -> name) for a code or name as people type it."""
    key = _plain(language)
    key = _ALIASES.get(key, key)
    for code, name in spoken.items():
        if key in (code, _plain(name)):
            return code
    raise ValueError(f"This model does not speak {language!r}. Languages: "
                     + ", ".join(f"{c} ({n})" for c, n in spoken.items()))


def _default_guidance(layers: int) -> float:
    return _LARGE_GUIDANCE if layers >= _LARGE_LAYERS else 1.0


def _sentences(text: str, limit: int = 180) -> List[str]:
    """Sentences, with short ones joined and long ones cut at a space."""
    out: List[str] = []
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()
    text = re.sub("[\u2019\u2018\u02bc]", "'", text)  # the models misread a word with a curly apostrophe
    for s in re.split(r"(?<=[.!?;:])\s+", text):
        while len(s) > limit:
            cut = s.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            out.append(s[:cut])
            s = s[cut:].strip()
        if out and s and len(out[-1]) + len(s) < limit // 2:
            out[-1] += " " + s
        elif s:
            out.append(s)
    return out


def _tagged_parts(text: str, emotions: List[str], sounds: List[str]) -> List[str]:
    """
    The text cut the way tagged models learned it: an emotion directly before each sentence
    it covers, and a sound on its own. An emotion lasts until the next emotion.
    """
    out: List[str] = []
    mood = ""
    for i, piece in enumerate(re.split(r"<([a-z]+)>", text)):
        if i % 2 == 0:
            sentences = _sentences(piece)
            if mood:
                sentences = [x for s in sentences for x in re.split(r"(?<=[.!?])\s+", s)]
            out += [mood + s for s in sentences if re.search(r"\w", s)]
        elif piece in sounds:
            out.append(f"<{piece}>")
        elif piece in emotions:
            mood = f"<{piece}> "
        elif out:
            out[-1] += f" <{piece}>"        # not a tag of this model: leave it in the text
        else:
            out.append(f"<{piece}>")
    return out


@dataclass(frozen=True)
class Speech:
    """Generated speech. In a notebook it shows up as an audio player."""

    audio: Any
    """The waveform: a 1-D float32 numpy array between -1 and 1."""
    sample_rate: int
    text: str
    language: str
    voice: Optional[str]
    """Name of the built-in voice, or ``None`` when a clip was used."""

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return len(self.audio) / self.sample_rate

    def to_wav(self) -> bytes:
        """The speech as the bytes of a 16-bit WAV file, e.g. for a web response."""
        import numpy as np
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(self.sample_rate)
            f.writeframes((np.clip(self.audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        return buf.getvalue()

    def save(self, path: str) -> str:
        """Write a WAV file and return its path."""
        path = os.fspath(path)
        if not path.lower().endswith(".wav"):
            raise ValueError(f"save() writes WAV files; give a path ending in .wav, not {path!r}")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(self.to_wav())
        return path

    def _repr_html_(self) -> str:
        data = base64.b64encode(self.to_wav()).decode("ascii")
        return f'<audio controls src="data:audio/wav;base64,{data}"></audio>'


class MISTTTS:
    """
    A MIST-TTS model.

    >>> tts = MISTTTS("mist-tts-mini-1.0")
    >>> tts.speak("Ẹ káàárọ̀, ṣé dáadáa ni?", voice="yetunde").save("hello.wav")
    'hello.wav'
    >>> tts.speak("Ina kwana, yaya aiki?", language="hausa")   # that language's first voice
    >>> tts.voices("swahili")
    ['amina', 'neema', 'rehema', 'zuri', 'juma', 'baraka']

    Write Yorùbá with its tone marks (``Diacritizer`` can add them), Igbo without
    tone marks, and numbers and dates as words.

    Args:
        model: A name from ``olaverse.list_models(task="text-to-speech")``. Also a
            Hugging Face repository (``"owner/name"``) or a folder with the same
            files as MIST-TTS-Mini-1.0. Name the model in your code to keep the
            same voices when a newer one comes out.
        device: ``"cuda"``, ``"cpu"``, or ``None`` for CUDA when there is one.
        guidance: How strongly the speech follows the text and voice. Picked for you when
            omitted: the model's own setting if it has one, else 1 for the Mini and 2 for large
            models (24 layers).
    """

    def __init__(self, model: str = "mist-tts-mini-1.0", device: Optional[str] = None,
                 guidance: Optional[float] = None):
        known = registry.list_models()
        if os.path.isdir(model) or ("/" in model and registry.resolve_name(model) not in known):
            self.model = self.repo = model
        else:
            spec = registry.get(model)
            if spec.task != "text-to-speech":
                raise ValueError(f"{spec.name} is not a text-to-speech model. "
                                 f"Choose one of: {', '.join(registry.list_models(task='text-to-speech'))}")
            self.model = spec.name
            self.repo = spec.repo
        self.device = device
        self.guidance = guidance
        self._tts = None
        self._latents: Dict[str, Any] = {}
        self._catalog: Optional[Dict[str, Dict[str, str]]] = None
        self._tags: Optional[Dict[str, List[str]]] = None

    # ─── Voices ──────────────────────────────────────────────────────────────

    def _file(self, name: str) -> str:
        if os.path.isdir(self.repo):
            return os.path.join(self.repo, name)
        from olaverse.hub import get_model_path
        return get_model_path(name, repo_id=self.repo)

    def _voice_catalog(self) -> Dict[str, Dict[str, str]]:
        if self._catalog is None:
            with open(self._file("voices.json"), encoding="utf-8") as f:
                self._catalog = json.load(f)
        return self._catalog

    @property
    def languages(self) -> Dict[str, str]:
        """Languages this model speaks: code -> name."""
        codes = dict.fromkeys(v["lang"] for v in self._voice_catalog().values())
        return {c: _NAMES.get(c, c) for c in codes}

    def voices(self, language: Optional[str] = None) -> List[str]:
        """Names of the built-in voices, for one language or all of them."""
        code = _language_code(language, self.languages) if language else None
        return [k for k, v in self._voice_catalog().items() if code in (None, v["lang"])]

    def voice_info(self, voice: str) -> Dict[str, str]:
        """A built-in voice's ``name``, ``lang`` and ``pitch`` (``high``, ``mid`` or ``low``)."""
        info = self._voice_catalog().get(voice.lower())
        if info is None:
            raise ValueError(f"No voice called {voice!r}. See voices() for the names.")
        return dict(info)

    def _expressions(self) -> Dict[str, List[str]]:
        """The model's expression tags, from its optional ``expressions.json``; empty when it has none."""
        if self._tags is None:
            from olaverse.hub import ModelDownloadError, ModelNotFoundError
            try:
                with open(self._file("expressions.json"), encoding="utf-8") as f:
                    self._tags = json.load(f)
            except (FileNotFoundError, ModelNotFoundError):
                self._tags = {}
            except ModelDownloadError:      # offline: look again next time
                return {}
        return self._tags

    def _numbers(self, text: str, code: str) -> str:
        """The text with its numbers written out: the models were trained on words and misread digits."""
        if not re.search(r"\d", text):
            return text
        from olaverse.speech.numbers import SPOKEN_LANGUAGES, spoken
        if code in SPOKEN_LANGUAGES:
            try:
                return spoken(text, code)
            except ImportError:
                hint = "install num2words to have them read: pip install 'olaverse[tts]'"
        else:
            hint = f"numbers are not read in {self.languages.get(code, code)} yet; write them as words"
        warnings.warn(f"The text has digits, which the voice may read wrongly: {hint}", stacklevel=4)
        return text

    def _parts(self, text: str) -> List[str]:
        """The text in the pieces the model speaks one at a time."""
        found = set(re.findall(r"<([a-z]+)>", text)) & _TAGS
        if not found:
            return _sentences(text)
        tags = self._expressions()
        emotions, sounds = tags.get("emotions", []), tags.get("sounds", [])
        unknown = found - set(emotions) - set(sounds)
        if unknown:
            warnings.warn(f"{self.model} has no expression tag {', '.join(f'<{x}>' for x in sorted(unknown))}; "
                          "left out of the speech", stacklevel=4)
            text = re.sub(rf"<({'|'.join(unknown)})>", " ", text)
        return _tagged_parts(text, emotions, sounds)

    # ─── Model ───────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Download and load the model (runs once; cached after the first call)."""
        if self._tts is not None:
            return
        try:
            import torch
            from pocket_tts import TTSModel
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("MISTTTS needs extra packages (Python 3.10 or newer): "
                              "pip install 'olaverse[tts]'") from exc
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._latents = load_file(self._file("voices.safetensors"))
        self._tts = TTSModel.load_model(config=self._file("config.yaml")).to(self.device).eval()
        if self.guidance is None:
            self.guidance = self._model_guidance(len(self._tts.flow_lm.transformer.layers))

    def _model_guidance(self, layers: int) -> float:
        """The guidance a large model asks for in its optional ``generation.json``, else the default for its size."""
        default = _default_guidance(layers)
        if default == 1:
            return default
        from olaverse.hub import ModelDownloadError, ModelNotFoundError
        try:
            with open(self._file("generation.json"), encoding="utf-8") as f:
                return float(json.load(f).get("guidance", default))
        except (FileNotFoundError, ModelNotFoundError, ModelDownloadError):
            return default

    def _clip_latents(self, path: str, seconds: float = 10.0) -> Any:
        """The first ``seconds`` of a recording, at an even loudness, as the model's voice input."""
        import soundfile as sf
        import torch
        from pocket_tts.data.audio_utils import convert_audio
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        w = torch.from_numpy(data).mean(1)
        w = convert_audio(w[None], rate, self._tts.sample_rate, 1)[0][: int(seconds * self._tts.sample_rate)]
        if len(w) < self._tts.sample_rate or float(w.abs().max()) < 1e-4:
            raise ValueError(f"{path!r} is silent or shorter than a second; use 5 to 10 seconds of one person speaking")
        speech = w[w.abs() > 0.1 * w.abs().max()]
        w = w * (0.1 / speech.pow(2).mean().sqrt().clamp(min=1e-6))
        w = w / max(1.0, float(w.abs().max()) / 0.97)
        with torch.no_grad():
            return self._tts.mimi.encode_to_latent(w[None, None].to(self._tts.device))[0]

    def _generate(self, text: str, lang: str, voice: Any, temperature: float) -> Any:
        """Audio for one sentence: latents written 80 ms at a time until the model says it has finished."""
        import numpy as np
        import torch
        import torch.nn.functional as F
        from pocket_tts.models.flow_lm import lsd_decode
        from pocket_tts.modules.stateful_module import increment_steps, init_states

        fl, mimi = self._tts.flow_lm, self._tts.mimi
        with torch.no_grad():
            ids = torch.tensor(fl.conditioner.tokenizer.encode(f"<{lang}> {text}"))[None].to(self._tts.device)
            prefix = torch.cat([fl.bos_before_voice[0],
                                F.linear(voice.to(fl.speaker_proj_weight), fl.speaker_proj_weight),
                                fl.conditioner(ids)[0]])[None]
            frames = int(_MAX_SECONDS * mimi.frame_rate)
            # with the text and voice and, for guidance, a second run without them
            runs = [(p, init_states(fl, 1, p.shape[1] + frames + 2))
                    for p in ((prefix,) if self.guidance == 1 else (prefix, fl.bos_before_voice[0][None]))]
            x, out = fl.bos_emb.view(1, 1, -1), []
            for t in range(frames):
                zs = []
                for start, state in runs:
                    inp = fl.input_linear(x)
                    inp = torch.cat([start, inp], 1) if t == 0 else inp
                    zs.append(fl.out_norm(fl.transformer(inp, state))[:, -1].float())
                    increment_steps(fl, state, increment=inp.shape[1])
                z = zs[0] if len(zs) == 1 else zs[1] + self.guidance * (zs[0] - zs[1])
                noise = temperature ** 0.5 * torch.randn(1, fl.ldim, device=z.device, dtype=z.dtype)
                latent = lsd_decode(partial(fl.flow_net, z), noise, 1)
                if float(fl.out_eos(z)) > -1.0:
                    break
                out.append(latent)
                x = latent[:, None].to(fl.bos_emb.dtype)
            if len(out) < 2:
                return np.zeros(0, np.float32)
            lat = torch.stack(out, 1) * fl.emb_std + fl.emb_mean
            ratio = round(mimi.encoder_frame_rate / mimi.frame_rate)
            wav = mimi.decode_from_latent(lat, init_states(mimi, 1, (lat.shape[1] + 8) * ratio))
            return wav[0, 0].float().cpu().numpy()

    # ─── Speaking ────────────────────────────────────────────────────────────

    def _resolve(self, language: Optional[str], voice: Optional[str]):
        code = _language_code(language, self.languages) if language else None
        if voice is None:
            if code is None:
                raise ValueError("Give a language or a voice, e.g. speak(text, language='yor') "
                                 "or speak(text, voice='yetunde')")
            return code, self.voices(code)[0]
        voice = os.fspath(voice)
        if voice.lower() in self._voice_catalog():
            return code or self._voice_catalog()[voice.lower()]["lang"], voice.lower()
        if not os.path.isfile(voice):
            raise ValueError(f"No voice or sound file called {voice!r}. "
                             + (f"Voices for {self.languages[code]}: {', '.join(self.voices(code))}" if code
                                else "See voices() for the names."))
        if code is None:
            raise ValueError("Give a language when the voice is a sound file")
        return code, voice

    def stream(self, text: str, *, language: Optional[str] = None, voice: Optional[str] = None,
               temperature: float = 0.3, seed: Optional[int] = None) -> Iterator[Speech]:
        """Like :meth:`speak`, but yields one :class:`Speech` per sentence as soon as it is ready."""
        if temperature < 0:
            raise ValueError("temperature must be 0 or more")
        if not re.search(r"\w", text):
            raise ValueError("There is no text to speak")
        code, name = self._resolve(language, voice)
        parts = self._parts(self._numbers(text, code))
        if not parts:
            raise ValueError("There is no text to speak")
        return self._stream(parts, code, name, temperature, seed)

    def _stream(self, parts, code, name, temperature, seed):
        import numpy as np
        self.load()
        if seed is not None:
            import torch
            torch.manual_seed(seed)
        builtin = name in self._latents
        latents = self._latents[name] if builtin else self._clip_latents(name)
        rate, sounds = self._tts.sample_rate, (self._tags or {}).get("sounds", [])
        lead = np.zeros(int(_LEAD_SECONDS * rate), np.float32)
        for s in parts:
            audio = (self._sound if s[1:-1] in sounds else self._generate)(s, code, latents, temperature)
            if not len(audio):
                continue
            yield Speech(np.concatenate([lead, audio]), rate, s, code, name if builtin else None)
            lead = lead[:0]

    def _sound(self, tag: str, lang: str, voice: Any, temperature: float) -> Any:
        """A laugh, sigh or cough. Some tries come out empty, faint or endless, so it tries a few times."""
        import numpy as np
        rate = self._tts.sample_rate
        for _ in range(4):
            audio = self._generate(tag, lang, voice, max(temperature, 0.3))
            peak = float(np.abs(audio).max()) if len(audio) else 0.0
            if 0.5 * rate < len(audio) < 4 * rate and peak > 0.05:
                return audio * min(4.0, 0.35 / peak)
        return np.zeros(0, np.float32)

    def speak(self, text: str, *, language: Optional[str] = None, voice: Optional[str] = None,
              temperature: float = 0.3, seed: Optional[int] = None) -> Speech:
        """
        Turn text of any length into speech.

        Args:
            text: What to say.
            language: Code or name, e.g. ``"yor"``, ``"yo"`` or ``"Yoruba"``. Optional
                when ``voice`` is a built-in voice.
            voice: A name from :meth:`voices`. Default: the language's first voice.
                The path of a recording also works, as an experiment: 5 to 10
                seconds of one person, with their permission. It follows a speaker
                loosely.
            temperature: Higher is livelier and less exact.
            seed: Set it to get the same audio again.
        """
        import numpy as np
        parts = list(self.stream(text, language=language, voice=voice, temperature=temperature, seed=seed))
        if not parts:       # the model stayed silent
            code, name = self._resolve(language, voice)
            return Speech(np.zeros(0, np.float32), self._tts.sample_rate, text, code,
                          name if name in self._latents else None)
        rate = parts[0].sample_rate
        gap = np.zeros(int(_GAP_SECONDS * rate), np.float32)
        audio = np.concatenate([x for p in parts for x in (p.audio, gap)][:-1])
        return Speech(audio, rate, text, parts[0].language, parts[0].voice)
