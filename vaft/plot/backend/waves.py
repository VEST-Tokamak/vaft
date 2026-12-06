"""Build wave-tracing view models from mapped waves IDS leaves."""

from numbers import Integral

import numpy as np

from vaft.machine_mapping.conventions import cylindrical_to_cartesian
from vaft.plot.models import Geometry3DLayer, Geometry3DLayers, GeometryLayer, GeometryLayers
from vaft.plot.models import LineSeries, Series, WavePowerBudget

from .access import array, count, get

__all__ = []  # The registered waves plots are public; the extraction is not.

_WAVE = "waves.coherent_wave.{i}"
_BEAM = f"{_WAVE}.beam_tracing.{{j}}.beam.{{k}}"
_GLOBAL = f"{_WAVE}.global_quantities.{{j}}"

RZ_FIELDS = ("position.r", "position.z")
XY_FIELDS = ("position.r", "position.phi")
XYZ_FIELDS = (*XY_FIELDS, "position.z")
ABSORPTION_FIELDS = ("length", "electrons.power")
WAVE_COMPONENTS = {
    "n_parallel": ("N parallel", "1"),
    "n_perpendicular": ("N perpendicular", "1"),
    "k_r": ("k_R", "m⁻¹"),
    "k_z": ("k_Z", "m⁻¹"),
    "k_tor": ("k_phi", "m⁻¹"),
}
VECTOR_FIELDS = tuple(f"wave_vector.{name}" for name in WAVE_COMPONENTS)
GLOBAL_TERMS = {"Total absorbed": "power", "Electron absorbed": "electrons.power_thermal"}
BUDGET_PATHS = (f"{_BEAM}.power_initial", *(f"{_GLOBAL}.{leaf}" for leaf in GLOBAL_TERMS.values()))


def beam_paths(*fields):
    return tuple(f"{_BEAM}.{field}" for field in fields)


def _is_ods(obj):
    from omas import ODS

    return isinstance(obj, ODS)


def _index(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a zero-based nonnegative integer")
    return value


def _beams(wave, tracing_index):
    return f"{wave}.beam_tracing.{_index(tracing_index, 'tracing_index')}.beam"


def _wave_path(wave_index):
    return f"waves.coherent_wave.{_index(wave_index, 'wave_index')}"


def _rays(ods, wave, tracing_index, fields):
    base = _beams(wave, tracing_index)
    for index in range(count(ods, base)):
        values = tuple(array(ods, f"{base}.{index}.{field}") for field in fields)
        if any(value is None for value in values):
            continue
        if all(value.ndim == 1 and value.shape == values[0].shape for value in values):
            yield index, values


def _scalar(ods, path):
    value = get(ods, path)
    if value is None:
        return None
    value = np.asarray(value, dtype=float)
    return float(value) if value.ndim == 0 and np.isfinite(value) else None


def _budget(ods, wave, tracing_index, global_index):
    base = _beams(wave, tracing_index)
    initial = [_scalar(ods, f"{base}.{i}.power_initial") for i in range(count(ods, base))]
    totals = {}
    if initial and all(value is not None for value in initial):
        totals["Traced input"] = sum(initial)
    global_ = f"{wave}.global_quantities.{_index(global_index, 'global_index')}"
    for name, leaf in GLOBAL_TERMS.items():
        value = _scalar(ods, f"{global_}.{leaf}")
        if value is not None:
            totals[name] = value
    return totals


def available(ods, *, fields=None):
    """Discover a view when its default wave and slice supply its inputs."""
    if not _is_ods(ods):
        return "a mapped OMAS ODS"
    wave = _wave_path(0)
    if fields is None:
        return None if _budget(ods, wave, 0, 0) else "mapped waves power totals"
    if next(_rays(ods, wave, 0, fields), None) is not None:
        return None
    return "mapped waves beams with " + ", ".join(fields)


def _entries_with_rays(entries, wave_index, tracing_index, fields):
    wave = _wave_path(wave_index)
    _index(tracing_index, "tracing_index")
    found = False
    for label, ods in entries:
        if not _is_ods(ods):
            raise TypeError("wave plots require an OMAS ODS with mapped waves")
        rays = list(_rays(ods, wave, tracing_index, fields))
        for index, values in rays:
            found = True
            ray_label = f"Ray {index + 1}"
            if len(entries) > 1:
                ray_label = label if len(rays) == 1 else f"{label} · {ray_label}"
            yield ray_label, label if len(entries) > 1 else "", values
    if not found:
        raise ValueError(f"{wave}.beam_tracing.{tracing_index} has no beams with {', '.join(fields)}")


def geometry(entries, *, projection, wave_index=0, tracing_index=0, **options):
    fields = {"rz": RZ_FIELDS, "xy": XY_FIELDS, "3d": XYZ_FIELDS}[projection]
    rays = _entries_with_rays(entries, wave_index, tracing_index, fields)
    if projection == "rz":
        return GeometryLayers(tuple(GeometryLayer(r, z, label=label, entry=entry)
                                    for label, entry, (r, z) in rays))
    if projection == "xy":
        layers = []
        for label, entry, (r, phi) in rays:
            x, y, _ = cylindrical_to_cartesian(r, phi, 0.0)
            layers.append(GeometryLayer(x, y, label=label, entry=entry))
        return GeometryLayers(tuple(layers), x_label="X [m]", y_label="Y [m]")
    return Geometry3DLayers(tuple(
        Geometry3DLayer(*cylindrical_to_cartesian(r, phi, z), label=label, group="waves")
        for label, _, (r, phi, z) in rays
    ))


def arc_length(entries, *, field, y_label, y_unit, wave_index=0, tracing_index=0, **options):
    rays = _entries_with_rays(entries, wave_index, tracing_index, ("length", field))
    return LineSeries(
        series=tuple(Series(x, y, label=label) for label, _, (x, y) in rays),
        x_label="Ray arc length", x_unit="m", y_label=y_label, y_unit=y_unit,
    )


def wavevector(entries, *, component="n_parallel", **options):
    if component not in WAVE_COMPONENTS:
        raise ValueError(f"component must be one of {', '.join(WAVE_COMPONENTS)}")
    label, unit = WAVE_COMPONENTS[component]
    return arc_length(entries, field=f"wave_vector.{component}", y_label=label, y_unit=unit, **options)


def power_budget(ods, *, wave_index=0, tracing_index=0, global_index=0, **options):
    if not _is_ods(ods):
        raise TypeError("wave plots require an OMAS ODS with mapped waves")
    wave = _wave_path(wave_index)
    totals = _budget(ods, wave, tracing_index, global_index)
    if not totals:
        raise ValueError(f"{wave} has no power totals for the selected tracing and global indices")
    return WavePowerBudget(tuple(totals), tuple(totals.values()))
