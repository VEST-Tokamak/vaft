"""Reproducible scientific schematics.

``vaft.diagram`` explains concepts -- topology, coordinates, workflows --
where :mod:`vaft.plot` shows data and results. The boundary:

``vaft.formula``
    owns the physics: every equation a diagram depends on is a formula
    function, called here rather than restated.
``vaft.diagram``
    owns explanatory geometry: sampling, projection, camera, annotation.
``vaft.plot``
    owns data and numerical results.

The builders, grouped by family with their assets and the formula functions
each one draws on, are listed on the generated reference page
(``/reference/diagram/``, from :mod:`vaft.diagram.docs_catalog`). Each family
module declares the names it exports (``EXPORTS``) and the reference SVGs it
owns (``CANONICAL_ASSETS``); ``_index.py``, generated from those declarations,
tells this package where to find each name without importing any family
module until one is used.

A builder returns a :class:`Diagram`, which holds the TikZ source at once
and renders it to SVG -- the canonical artifact -- on first request (inline
in Jupyter through ``_repr_svg_``). Rendering needs ``latex`` and
``dvisvgm``; importing this package and building a diagram do not.

The committed reference SVGs are regenerated and checked with::

    python -m vaft.diagram.build          # render what changed
    python -m vaft.diagram.build --check  # verify, needs no TeX
    python -m vaft.diagram.build --index  # after changing a module's EXPORTS
"""

from importlib import import_module

from ._index import LEGACY_ORDER as _LEGACY_ORDER
from ._index import LOCATIONS as _INDEX

# The pre-registry order first, so existing star-imports and listings keep their
# order; every newer name after it, sorted, so two new diagrams never append to
# the same line.
__all__ = [*_LEGACY_ORDER, *sorted(set(_INDEX) - set(_LEGACY_ORDER))]

# ``side_by_side`` is reachable as ``vaft.diagram.side_by_side`` but deliberately
# not part of ``__all__``: a layout helper, not a diagram.
_LOCATIONS = {**_INDEX, "side_by_side": "._render"}


def __getattr__(name: str):
    if name in _LOCATIONS:
        value = getattr(import_module(_LOCATIONS[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + __all__)
