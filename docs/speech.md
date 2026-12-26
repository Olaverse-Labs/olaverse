# Text to speech

`MISTTTS` turns text into speech with [MIST-TTS-Mini-1.0](https://huggingface.co/olaverse/MIST-TTS-Mini-1.0). It speaks ten languages in 55 built-in voices, and it is small enough to run without a GPU.

```bash
pip install olaverse[tts]     # Python 3.10 or newer
```

```python
from olaverse import MISTTTS

tts = MISTTTS("mist-tts-mini-1.0")
speech = tts.speak("Ẹ káàárọ̀, ṣé dáadáa ni?", voice="yetunde")
speech.save("hello.wav")
```

The model (0.4 GB) downloads the first time you use it. In a notebook, `speech` on its own line shows a player.

---

## Languages and voices

| Code | Language | Voices |
|---|---|---|
| `yor` | Yorùbá | `yetunde`, `folake`, `kunle`, `femi`, `tunde`, `segun` |
| `hau` | Hausa | `zainab`, `hadiza`, `sani`, `musa`, `ibrahim` |
| `ibo` | Igbo | `adaeze`, `kelechi`, `emeka`, `chidi`, `obinna`, `ikenna` |
| `pcm` | Nigerian Pidgin | `blessing`, `ese`, `efe`, `tega`, `ovie`, `timi` |
| `ewe` | Ewe | `abla`, `esinam`, `selom`, `kodzo` |
| `aka` | Akan (Twi) | `akosua`, `abena`, `kwabena`, `kofi` |
| `swa` | Swahili | `amina`, `neema`, `rehema`, `zuri`, `juma`, `baraka` |
| `lug` | Luganda | `namutebi`, `nakato`, `nambi`, `mukasa`, `kato`, `wasswa` |
| `kin` | Kinyarwanda | `uwase`, `keza`, `nshuti`, `mugisha`, `shema`, `ganza` |
| `eng` | English | `grace`, `emily`, `morgan`, `daniel`, `james`, `henry` |

Give a voice, a language, or both:

```python
tts.speak("Ina kwana, yaya aiki?", voice="zainab")       # the voice's own language
tts.speak("Ina kwana, yaya aiki?", language="hausa")     # that language's first voice
tts.voices("swahili")                                    # names to choose from
tts.voice_info("juma")                                   # its language and pitch
```

`tts.languages` lists what the model speaks. Languages can be written as `"yor"`, `"yo"` or `"Yoruba"`. [Hear every voice](https://www.olaverselab.com/models/mist-tts).

---

## Choosing a model

```python
import olaverse

olaverse.list_models(task="text-to-speech")     # what this version knows
tts = MISTTTS("mist-tts-mini-1.0")
```

Languages and voices are read from the model you name, so moving to a later model means changing its name and nothing else. Name the model in your code: the default may change in a later release.

A Hugging Face repository (`MISTTTS("owner/name")`) or a folder on your computer also works, if it has the same files as MIST-TTS-Mini-1.0.

---

## Long text, web apps and repeatable output

`speak` accepts text of any length and splits it into sentences. To start playing before the whole text is done, use `stream`, which yields one piece of speech per sentence:

```python
for piece in tts.stream(article, voice="amina"):
    play(piece.audio, piece.sample_rate)
```

`speech.to_wav()` gives the bytes of a WAV file, for a web response. `speech.audio` is a numpy array at `speech.sample_rate` (24,000).

Pass `seed=` to get the same audio every time, and `temperature=` (default 0.3) for livelier, less exact speech.

---

## Getting the best results

- **Yorùbá:** write the tone marks. If your text has none, restore them first (`pip install olaverse[deeplearning]`):

    ```python
    from olaverse.nlp import Diacritizer

    text = Diacritizer(model="diacnet-2.0", lang="yor").restore("E kaaro, se daadaa ni?")
    tts.speak(text, voice="yetunde")
    ```

- **Igbo:** write without tone marks, as in everyday spelling.
- **Numbers, dates and symbols** are written out as words for you, in the language you chose: `Meet at 14:30 on 12/09/2026, it costs $3.50` is spoken as "Meet at fourteen thirty on the twelfth of September twenty twenty-six, it costs three dollars fifty".

    | | English, Pidgin | Swahili, Hausa, Igbo | Yorùbá | Twi, Ewe, Luganda, Kinyarwanda |
    |---|---|---|---|---|
    | Numbers | Yes | Yes | Digit by digit | Write them as words |
    | Money, %, units | Yes | Common ones | ₦ and $ | Write them as words |
    | Dates and times | Yes | Dates in Swahili and Hausa | Digit by digit | Write them as words |

    Dates are read day first (`12/09/2026` is 12 September). Codes such as `AB-4471-Z` and phone numbers are read one character at a time. Where digits can't be read, you get a warning. If you want something said another way, write it in words.

---

## Voice cloning (beta)

Give a recording instead of a voice name, with the language to speak:

```python
tts.speak("The market opens early.", voice="clip.wav", language="english").save("cloned.wav")
```

Use 5 to 10 seconds of one person in a quiet room. **Expect a rough match, not a copy:** it often misses the person's voice and accent. For speech that has to sound right every time, use a built-in voice.

Only clone your own voice, or one whose owner has given permission.

---

## Bring your own models (experimental)

`TTSPipeline` normalizes text and restores tone marks, then hands it to an acoustic model and vocoder of your own.

### The text steps

```python
from olaverse import TTSPipeline

pipeline = TTSPipeline(lang="yo")
result = pipeline.synthesize("Mr. Ade lo si oja lana")

result["normalized_text"]    # → 'Míṣìtà Ade lo si oja lana'
result["diacritized_text"]   # → 'Míṣìtà Adé lo sí ọjà lana'
result["audio"]              # → None
result["status"]             # → 'Acoustic model or Vocoder not provided.'
```

Or use the two steps yourself; see [Text tools](text-tools.md) and [Diacritics](diacritics.md).

### Adding your own models

Subclass the two base classes and pass them in:

```python
from olaverse import TTSPipeline, BaseAcousticModel, BaseVocoder

class MyAcousticModel(BaseAcousticModel):
    def load_weights(self, path): ...
    def forward(self, text): ...          # returns a mel spectrogram

class MyVocoder(BaseVocoder):
    def load_weights(self, path): ...
    def generate(self, mel): ...          # returns an audio waveform

pipeline = TTSPipeline(lang="yo", acoustic_model=MyAcousticModel(), vocoder=MyVocoder())
result = pipeline.synthesize("Ẹ káàárọ̀")
result["audio"]                           # the waveform
```

`olaverse.utils.save_audio(waveform, sample_rate, path)` writes it to a `.wav` file (needs scipy).

These classes emit an `ExperimentalWarning`. To silence it:

```python
import warnings
from olaverse import ExperimentalWarning
warnings.filterwarnings("ignore", category=ExperimentalWarning)
```

---

Full parameter lists: [API reference → Speech](reference.md#speech).
