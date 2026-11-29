"""Olaverse NLP: diacritization, language ID, normalization, retrieval, stopwords."""
from typing import TYPE_CHECKING

from olaverse._lazy import attach as _attach

_EXPORTS = {
    "Diacritizer": ".diacritizer",
    "DiacNetDecoder": ".diacritizer",
    "DiacNet2Decoder": ".diacritizer",
    "DiacTagDecoder": ".diacritizer",
    "diacritize_yoruba": ".diacritizer",
    "diacritize_yoruba_dot_below": ".diacritizer",
    "diacritize_igbo": ".diacritizer",
    "align_marks": ".diacnet_utils:align",
    "detect_language": ".language_detection",
    "LIDLite5": ".language_detection",
    "LIDNeural5": ".language_detection",
    "LIDLite25": ".language_detection",
    "LIDNeural25": ".language_detection",
    "LIDNeural5_1": ".language_detection",
    "LIDLite608": ".language_detection",
    "LIDNeural608": ".language_detection",
    "mask_pii": ".preprocessing",
    "clean_text": ".preprocessing",
    "Tokenizer": ".tokenizer",
    "TTSNormalizer": ".normalization",
    "NaijaNormalizer": ".normalization",
    "Reranker": ".retrieval",
    "Embedder": ".retrieval",
    "YORUBA_STOPWORDS": ".stopwords",
    "IGBO_STOPWORDS": ".stopwords",
    "HAUSA_STOPWORDS": ".stopwords",
    "PIDGIN_STOPWORDS": ".stopwords",
    "ENGLISH_STOPWORDS": ".stopwords",
    "get_stopwords": ".stopwords",
    "filter_stopwords": ".stopwords",
}

_SUBMODULES = ('diacritizer', 'diacnet_utils', 'language_detection', 'preprocessing', 'tokenizer', 'normalization', 'retrieval', 'stopwords')

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _attach(__name__, _EXPORTS, _SUBMODULES)

if TYPE_CHECKING:  # pragma: no cover — for IDEs and type checkers only
    from olaverse.nlp.diacritizer import Diacritizer, DiacNetDecoder, DiacNet2Decoder, DiacTagDecoder, diacritize_yoruba, diacritize_yoruba_dot_below, diacritize_igbo
    from olaverse.nlp.language_detection import detect_language, LIDLite5, LIDNeural5, LIDLite25, LIDNeural25, LIDNeural5_1, LIDLite608, LIDNeural608
    from olaverse.nlp.diacnet_utils import align as align_marks
    from olaverse.nlp.preprocessing import mask_pii, clean_text
    from olaverse.nlp.tokenizer import Tokenizer
    from olaverse.nlp.normalization import TTSNormalizer, NaijaNormalizer
    from olaverse.nlp.retrieval import Reranker, Embedder
    from olaverse.nlp.stopwords import YORUBA_STOPWORDS, IGBO_STOPWORDS, HAUSA_STOPWORDS, PIDGIN_STOPWORDS, ENGLISH_STOPWORDS, get_stopwords, filter_stopwords
