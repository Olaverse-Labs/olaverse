"""
PurpleMIST — System One decision models, run locally.

Give PurpleMIST a piece of state (a message, ticket, record, transcript or, on
2.0, images) and typed questions about it; it returns a calibrated probability
distribution for every answer in one forward pass. Questions and answers use the
same format as the hosted API (``olaverse.Client().decide``), and results come
back as the same :class:`~olaverse.api.types.Decision`.

Requires: pip install olaverse[deeplearning]
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

from olaverse import registry
from olaverse.api.types import Decision
from olaverse.llm.mist_tasks import _pick_device, _require_transformers

__all__ = ["PurpleMIST"]


def _local_spec(model: str, task: str):
    spec = registry.get(model)
    if spec.task != task:
        raise ValueError(f"{spec.name!r} is a {spec.task} model, not {task}")
    if not spec.local:
        raise ValueError(f"{spec.name!r} cannot run locally with this version of olaverse")
    return spec


def _torch_dtype(dtype):
    """Accept a torch dtype, its name ("bfloat16"), or None."""
    if dtype is None or not isinstance(dtype, str):
        return dtype
    import torch
    return getattr(torch, dtype)


class PurpleMIST:
    """
    A PurpleMIST decision model.

    >>> pm = PurpleMIST("purplemist-mini-2.0")
    >>> d = pm.decide(
    ...     {"channel": "email", "message": "I was charged twice, refund me"},
    ...     questions={
    ...         "team": {"type": "choice", "instructions": "Which team handles this?",
    ...                  "criteria": {"billing": "payments and refunds", "tech": "bugs"}},
    ...         "refund": {"type": "noul", "instructions": "The customer asks for money back."},
    ...         "urgency": {"type": "score", "instructions": "How urgent is it?",
    ...                     "criteria": ["can wait", "this week", "today", "now"]},
    ...     })
    >>> d["team"]["choice"], d["refund"]["noul"], d["urgency"]["score"]
    ('billing', 0.97, 1.9)

    Question types, keyed by your own IDs:

    * ``choice`` — ``criteria`` maps each option key to a description (or
      ``None``); the answer has ``choice`` and ``probabilities``.
    * ``noul`` — a yes/no statement in ``instructions`` (``criteria`` may give
      ``"true"``/``"false"`` descriptions); the answer is ``noul``, the
      probability it holds.
    * ``score`` — ``criteria`` lists levels lowest first; the answer has
      ``score`` (the expected level) and ``probabilities`` per level.

    Unlike the hosted API, local answers carry no ``confidence`` or ``legend``
    field; the probabilities are the same calibrated distribution.

    Args:
        model: ``"purplemist-mini-2.0"`` (default; 4B, reads images, long
            context), ``"purplemist-flash-1.0"`` (7.9B, text) or
            ``"purplemist-mini-1.0"`` (1.9B, text).
        device: ``"cuda"``, ``"mps"``, ``"cpu"``, or ``None`` for the best
            available.
        dtype: Torch dtype or its name. ``None`` uses the precision the model
            was calibrated in (``inference_dtype`` in its config).
        max_len: Tokens per pass. Defaults to the training length (2,048 for
            1.0, 98,304 for 2.0).
        truncate: ``False`` never shortens the state; a request that cannot fit
            raises ``ValueError``. ``None`` uses the model's setting (1.0
            truncates, 2.0 never does).
        image_max_tokens: Per-image token cap on 2.0 (one token = 32x32 px).
    """

    def __init__(self, model: str = "purplemist-mini-2.0", device: Optional[str] = None,
                 dtype=None, max_len: Optional[int] = None, truncate: Optional[bool] = None,
                 image_max_tokens: Optional[int] = None):
        spec = _local_spec(model, "decisions")
        self.model = spec.name
        self.repo = spec.repo
        self._device_arg = device
        self._dtype = dtype
        self._max_len = max_len
        self._truncate = truncate
        self._image_max_tokens = image_max_tokens
        self._decider = None
        self.device = None

    def load(self):
        """Download and load the model (runs once; cached after first call)."""
        if self._decider is not None:
            return
        _require_transformers("PurpleMIST")
        from olaverse.llm._purplemist.purplemist import Decider

        self.device = str(_pick_device(self._device_arg))
        self._decider = Decider.from_pretrained(
            self.repo, device=self.device, dtype=_torch_dtype(self._dtype),
            max_len=self._max_len, truncate=self._truncate,
            image_max_tokens=self._image_max_tokens,
        )

    @property
    def reads_images(self) -> bool:
        """Whether this model takes images (2.0). Loads the model."""
        self.load()
        return self._decider.images is not None

    def decide(self, state: Any = None, *, questions: Mapping[str, Mapping[str, Any]],
               images: Optional[Sequence[Any]] = None) -> Decision:
        """
        Answer typed questions about one state.

        Args:
            state: A string, dict or list. Optional when ``images`` are given.
            questions: Question objects keyed by your own IDs (see the class docs).
            images: 2.0 only. Image paths, bytes, base64 strings, data URLs or
                PIL images, placed in order before the state text.
        """
        if state is None and not images:
            raise ValueError("give a state, images or both")
        if not questions:
            raise ValueError("questions is empty")
        self.load()
        answers = self._decider.decide("" if state is None else state, dict(questions),
                                       image=list(images) if images else None)
        return Decision(answers=answers, model=self.model, raw={"answers": answers})

    def decide_many(self, states: Sequence[Any], *,
                    questions: Mapping[str, Mapping[str, Any]]) -> List[Decision]:
        """Ask the same questions about each state, in order."""
        return [self.decide(s, questions=questions) for s in states]
