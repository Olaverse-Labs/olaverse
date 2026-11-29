"""
MIST-Extract — documents to JSON, run locally.

Give MIST-Extract a JSON template and a document (text, a photo or scan, or
both); it fills in the template and returns a calibrated confidence for every
field. Templates use the same format as the hosted API
(``olaverse.Client().extract``), and results come back as the same
:class:`~olaverse.api.types.Extraction`.

Requires: pip install olaverse[deeplearning]
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from olaverse.api.types import Extraction
from olaverse.llm.mist_tasks import _pick_device, _require_transformers
from olaverse.llm.purplemist import _local_spec, _torch_dtype

__all__ = ["MISTExtract"]


class MISTExtract:
    """
    A MIST-Extract model.

    >>> x = MISTExtract("mist-extract-1.0")
    >>> r = x.extract(sms, template={"amount": "number", "sender": "string", "date": "date"},
    ...               instructions="Dates are day/month/year")
    >>> r.ok, r["amount"], r.confidence["amount"]
    (True, 4500, 0.98)
    >>> x.extract(template={"total": "number"}, image="receipt.jpg")

    Template leaf types: ``verbatim-string``, ``string``, ``number``, ``integer``,
    ``date``, ``date-time``, ``boolean``, ``["a", "b"]`` (pick one),
    ``[["a", "b"]]`` (pick any), ``["string"]`` (a list), ``[{...}]`` (a list of
    objects). A missing value comes back as ``None``. If the output is not valid
    JSON, ``ok`` is ``False``, ``data`` is ``None`` and ``error`` says why.

    Args:
        model: ``"mist-extract-1.0"`` (default, 4B) or
            ``"mist-extract-flash-1.0"`` (2B, faster).
        device: ``"cuda"``, ``"mps"``, ``"cpu"``, or ``None`` for the best
            available.
        dtype: Torch dtype or its name. ``None`` is bfloat16 on CUDA and MPS
            (as the model card runs it) and float32 on CPU.
        max_new_tokens: Generation budget per document.
    """

    def __init__(self, model: str = "mist-extract-1.0", device: Optional[str] = None,
                 dtype: Any = None, max_new_tokens: int = 4096):
        spec = _local_spec(model, "extraction")
        self.model = spec.name
        self.repo = spec.repo
        self._device_arg = device
        self._dtype = dtype
        self.max_new_tokens = max_new_tokens
        self._extractor = None
        self.device = None

    def load(self):
        """Download and load the model (runs once; cached after first call)."""
        if self._extractor is not None:
            return
        _require_transformers("MISTExtract")
        import torch
        from olaverse.llm._mist_extract.mist_extract import Extractor

        self.device = str(_pick_device(self._device_arg))
        dtype = _torch_dtype(self._dtype)
        if dtype is None:
            dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self._extractor = Extractor.from_pretrained(self.repo, device=self.device, dtype=dtype)

    @staticmethod
    def _result(out: Dict[str, Any], model: str) -> Extraction:
        raw = dict(out)
        return Extraction(data=out.get("data"), confidence=out.get("confidence"), model=model,
                          error=out.get("error"), raw=raw)

    def extract(self, text: Optional[str] = None, *, template: Union[Mapping[str, Any], str],
                image: Any = None, instructions: Optional[str] = None) -> Extraction:
        """
        Turn one document into JSON shaped like ``template``.

        Args:
            text: Document text.
            template: JSON template (dict or JSON string).
            image: A JPEG/PNG photo or scan: path, bytes, base64, data URL or PIL
                image. Give text, image or both.
            instructions: e.g. ``"Dates are day/month/year"``.
        """
        return self.extract_many([{"text": text, "image": image}], template=template,
                                 instructions=instructions)[0]

    def extract_many(self, documents: Sequence[Union[str, Mapping[str, Any]]], *,
                     template: Union[Mapping[str, Any], str, None] = None,
                     instructions: Optional[str] = None, batch_size: int = 4) -> List[Extraction]:
        """
        Extract several documents, ``batch_size`` per ``generate`` call.

        Args:
            documents: Each is document text, or a dict with ``text`` and/or
                ``image`` and optionally its own ``template`` and ``instructions``.
            template: Template for every document that does not carry its own.
            instructions: Instructions for every document that does not carry its own.
        """
        docs = []
        for i, d in enumerate(documents):
            doc = {"text": d} if isinstance(d, str) else dict(d)
            doc.setdefault("template", template)
            if doc["template"] is None:
                raise ValueError(f"document {i} has no template and no shared template was given")
            if not doc.get("text") and doc.get("image") is None:
                raise ValueError(f"document {i}: give text, image or both")
            doc["text"] = doc.get("text") or ""
            doc["instructions"] = doc.get("instructions") or instructions or ""
            docs.append(doc)

        self.load()
        out: List[Extraction] = []
        for start in range(0, len(docs), max(1, batch_size)):
            batch = docs[start:start + batch_size]
            for r in self._extractor.extract_batch(batch, max_new_tokens=self.max_new_tokens):
                out.append(self._result(r, self.model))
        return out
