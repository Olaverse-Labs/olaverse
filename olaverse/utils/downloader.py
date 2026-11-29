"""Backward-compatible alias for :mod:`olaverse.hub`.

The module object is replaced with ``olaverse.hub`` itself rather than
re-exporting its names, so ``patch("olaverse.utils.downloader.get_model_path")``
patches the one function every caller actually uses.
"""
import sys

from olaverse import hub as _hub

sys.modules[__name__] = _hub
