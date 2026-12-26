"""
Olaverse: load and run every Olaverse model.

Names are imported lazily: ``import olaverse`` is cheap, and a model family's
dependencies load the first time you use one of its names.
"""
from typing import TYPE_CHECKING

from olaverse._lazy import attach as _attach

__version__ = "0.4.4"

_EXPORTS = {
    # NLP — diacritization
    "Tokenizer": ".nlp",
    "diacritize_yoruba": ".nlp",
    "diacritize_yoruba_dot_below": ".nlp",
    "diacritize_igbo": ".nlp",
    # NLP — language detection
    "detect_language": ".nlp",
    "LIDLite5": ".nlp",
    "LIDNeural5": ".nlp",
    "LIDLite25": ".nlp",
    "LIDNeural25": ".nlp",
    "LIDNeural5_1": ".nlp",
    "LIDLite608": ".nlp",
    "LIDNeural608": ".nlp",
    # NLP — preprocessing
    "mask_pii": ".nlp",
    "clean_text": ".nlp",
    # NLP — normalization
    "TTSNormalizer": ".nlp",
    "NaijaNormalizer": ".nlp",
    # NLP — retrieval
    "Reranker": ".nlp",
    "Embedder": ".nlp",
    # NLP — stopwords
    "YORUBA_STOPWORDS": ".nlp",
    "IGBO_STOPWORDS": ".nlp",
    "HAUSA_STOPWORDS": ".nlp",
    "PIDGIN_STOPWORDS": ".nlp",
    "ENGLISH_STOPWORDS": ".nlp",
    "get_stopwords": ".nlp",
    "filter_stopwords": ".nlp",
    # LLMs
    "MIST": ".llm",
    "MISTTitleGenerator": ".llm",
    "MISTQuestionGenerator": ".llm",
    "QG_LANGUAGES": ".llm",
    "MISTQuestionWriter": ".llm",
    "PurpleMIST": ".llm",
    "MISTExtract": ".llm",
    # Speech
    "MISTTTS": ".speech",
    "TTSPipeline": ".speech",
    "BaseAcousticModel": ".speech",
    "BaseVocoder": ".speech",
    "ExperimentalWarning": ".speech",
    # Vision
    "PrismUpscaler": ".vision",
    "PrismDenoiser": ".vision",
    "PrismSteganography": ".vision",
    # Datasets
    "load_dataset": ".data",
    "list_datasets": ".data",
    "dataset_info": ".data",
    # Model registry
    "list_models": ".registry",
    "model_info": ".registry",
    # Hosted API
    "Client": ".api",
    "APIError": ".api",
}

_SUBMODULES = ("nlp", "llm", "speech", "vision", "data", "utils", "registry", "hub", "api")

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _attach(__name__, _EXPORTS, _SUBMODULES)

if TYPE_CHECKING:  # pragma: no cover — for IDEs and type checkers only
    from olaverse.nlp import (
        Tokenizer, diacritize_yoruba, diacritize_yoruba_dot_below, diacritize_igbo,
        detect_language, LIDLite5, LIDNeural5, LIDLite25, LIDNeural25, LIDLite608, LIDNeural608, LIDNeural5_1,
        mask_pii, clean_text, TTSNormalizer, NaijaNormalizer, Reranker, Embedder,
        YORUBA_STOPWORDS, IGBO_STOPWORDS, HAUSA_STOPWORDS, PIDGIN_STOPWORDS, ENGLISH_STOPWORDS,
        get_stopwords, filter_stopwords,
    )
    from olaverse.llm import (
        MIST, MISTTitleGenerator, MISTQuestionGenerator, QG_LANGUAGES, MISTQuestionWriter,
        PurpleMIST, MISTExtract,
    )
    from olaverse.speech import MISTTTS, TTSPipeline, BaseAcousticModel, BaseVocoder, ExperimentalWarning
    from olaverse.vision import PrismUpscaler, PrismDenoiser, PrismSteganography
    from olaverse.data import load_dataset, list_datasets, dataset_info
    from olaverse.registry import list_models, model_info
    from olaverse.api import Client, APIError
