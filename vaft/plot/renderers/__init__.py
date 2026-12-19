"""Canonical low-level renderers, grouped by view model family.

Importing this package registers every canonical renderer in
:mod:`vaft.plot.registry`.  Renderers are re-exported from :mod:`vaft.plot`, so
application code imports them from there rather than reaching into these modules.
"""

from . import fields, geometry, gyrokinetics, images, lines, panels, profiles, spectra, spectrograms
# The non-graphical views (tables and text summaries) register here too.  Their renderers are
# exported from vaft.plot, not from this package, whose ``render_*`` names are
# the Matplotlib bodies that take ``ax=``/``format=``/``theme=``.
from . import tables
from . import edge_q
from . import transport_hierarchy
from . import waves
from .fields import render_field_2d
from .geometry import draw_geometry_layer, render_geometry_layers
from .images import render_image_2d, render_image_sequence
from .lines import render_line_series
from .panels import render_panels
from .profiles import render_profile_1d
from .spectra import render_power_spectrum
from .spectrograms import render_spectrogram

__all__ = [
    "draw_geometry_layer",
    "edge_q",
    "fields",
    "geometry",
    "gyrokinetics",
    "images",
    "lines",
    "panels",
    "profiles",
    "render_field_2d",
    "render_geometry_layers",
    "render_image_2d",
    "render_image_sequence",
    "render_line_series",
    "render_panels",
    "render_power_spectrum",
    "render_profile_1d",
    "render_spectrogram",
    "spectra",
    "spectrograms",
    "tables",
    "transport_hierarchy",
    "waves",
]
