# Speech (experimental)

`olaverse.speech` has a text-to-speech pipeline, but no trained voice yet. The text steps work today; turning text into audio needs an acoustic model and vocoder of your own.

| Step | Status |
|---|---|
| 1. Normalize the text (`TTSNormalizer`) | Works |
| 2. Restore tone marks (`Diacritizer`) | Works |
| 3. Text to spectrogram (acoustic model) | Bring your own |
| 4. Spectrogram to audio (vocoder) | Bring your own |

Restoring tone marks is the hardest front-end step of Yorùbá text-to-speech, and that step is done.

---

## The text steps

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

---

## Adding your own models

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

The speech classes emit an `ExperimentalWarning`. To silence it:

```python
import warnings
from olaverse import ExperimentalWarning
warnings.filterwarnings("ignore", category=ExperimentalWarning)
```

---

Full parameter lists: [API reference → Speech](reference.md#speech).
