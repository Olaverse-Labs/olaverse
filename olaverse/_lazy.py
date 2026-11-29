"""
Lazy attribute loading for package ``__init__`` modules (PEP 562).

``import olaverse`` used to import every submodule up front, which pulled in
scipy (via ``olaverse.utils.audio``) and ``tokenizers`` before any model was
used. Packages now declare which module each public name lives in, and the
module is imported the first time the name is touched.
"""

from __future__ import annotations

import importlib
from typing import Callable, Dict, Iterable, List, Tuple


def attach(package: str, exports: Dict[str, str],
           submodules: Iterable[str] = ()) -> Tuple[Callable[[str], object], Callable[[], List[str]]]:
    """Build ``__getattr__`` and ``__dir__`` for ``package``.

    Args:
        package: The package's ``__name__``.
        exports: Public name -> module path relative to ``package``
            (e.g. ``{"Diacritizer": ".diacritizer"}``) or absolute. Use
            ``".module:attr"`` when the public name is an alias of ``attr``.
        submodules: Subpackage/module names reachable as attributes
            (``olaverse.nlp``), imported on first access.
    """
    submodules = frozenset(submodules)

    def __getattr__(name: str):
        if name in exports:
            target, _, attr = exports[name].partition(":")
            module = importlib.import_module(target, package)
            value = getattr(module, attr or name)
        elif name in submodules:
            value = importlib.import_module(f"{package}.{name}")
        else:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        # Cache on the package so __getattr__ runs once per name.
        importlib.import_module(package).__dict__[name] = value
        return value

    def __dir__() -> List[str]:
        mod = importlib.import_module(package)
        return sorted(set(mod.__dict__) | set(exports) | submodules)

    return __getattr__, __dir__
