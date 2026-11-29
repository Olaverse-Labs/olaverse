"""Olaverse datasets."""
from typing import TYPE_CHECKING

from olaverse._lazy import attach as _attach

_EXPORTS = {
    "DATASETS": ".datasets",
    "list_datasets": ".datasets",
    "dataset_info": ".datasets",
    "load_dataset": ".datasets",
}

_SUBMODULES = ('datasets',)

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _attach(__name__, _EXPORTS, _SUBMODULES)

if TYPE_CHECKING:  # pragma: no cover — for IDEs and type checkers only
    from olaverse.data.datasets import DATASETS, list_datasets, dataset_info, load_dataset
