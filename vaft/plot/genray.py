"""Scientific plots for GENRAY output and its IMAS waves representation."""

from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from typing import Any

import numpy as np

from vaft.code.genray import GENRAYResult, read_genray_netcdf
from vaft.plot.backend.access import array, count, get

__all__ = [
    "plot_ray_trajectories", "plot_ray_power", "plot_ray_wavevector", "plot_wave_power_budget",
]

_WAVE_COMPONENTS = {
    "n_parallel": "n parallel [1]",
    "n_perpendicular": "n perpendicular [1]",
    "k_r": "k_R [m⁻¹]",
    "k_z": "k_Z [m⁻¹]",
    "k_tor": "k_phi [m⁻¹]",
}


def _native(source):
    if isinstance(source, (str, PathLike)):
        return read_genray_netcdf(source)
    if isinstance(source, GENRAYResult):
        if not source.parsed or "rays" not in source.parsed:
            raise ValueError("GENRAY result contains no parsed ray data")
        return source.parsed
    return source if isinstance(source, Mapping) and "rays" in source else None


def _rays(source, wave_index, tracing_index):
    native = _native(source)
    if native is not None:
        for index, ray in enumerate(native["rays"]):
            if not ray.get("traced", True):
                continue
            power = np.asarray(ray["power"], dtype=float)
            yield index, {
                **ray,
                "remaining": power,
                "absorbed": power[0] - power if power.size and native.get("refl_loss") == 0 else None,
                "k_r": np.asarray(ray["n_r"]) * ray["k_scale"],
                "k_z": np.asarray(ray["n_z"]) * ray["k_scale"],
                "k_tor": np.asarray(ray["n_phi"]) * ray["k_scale"],
            }
        return

    wave = f"waves.coherent_wave.{wave_index}"
    base = f"{wave}.beam_tracing.{tracing_index}.beam"
    paths = {
        "r": "position.r", "z": "position.z", "phi": "position.phi", "length": "length",
        "absorbed": "electrons.power",
        **{name: f"wave_vector.{name}" for name in _WAVE_COMPONENTS},
    }
    for index in range(count(source, base)):
        beam = f"{base}.{index}"
        yield index, {name: array(source, f"{beam}.{path}") for name, path in paths.items()}


def _axes(ax, *, projection=None):
    if ax is not None:
        if projection == "3d" and not hasattr(ax, "set_zlabel"):
            raise ValueError("The 3D trajectory needs a Matplotlib 3D Axes")
        return ax.figure, ax
    import matplotlib.pyplot as plt

    return plt.subplots(subplot_kw={"projection": projection} if projection else {})


def _values(rays, keys):
    data = []
    for index, ray in rays:
        values = [ray.get(key) for key in keys]
        if any(value is None for value in values):
            absent = [key for key, value in zip(keys, values) if value is None]
            raise ValueError(f"Ray {index + 1} has no {', '.join(absent)} data")
        arrays = [np.asarray(value, dtype=float) for value in values]
        if any(value.ndim != 1 or not value.size or value.shape != arrays[0].shape for value in arrays):
            raise ValueError(f"Ray {index + 1} has inconsistent {', '.join(keys)} arrays")
        data.append((index, arrays))
    if not data:
        raise ValueError("No traced rays are available to plot")
    return data


def _ray_label(label, index, count):
    if count == 1:
        return label
    return f"{label or 'Ray'} {index + 1}"


def plot_ray_trajectories(
    source: Any, *, projection="rz", boundary=None, wave_index=0, tracing_index=0,
    ax=None, label=None, **line_kwargs,
):
    """Plot traced ray paths in R–Z, X–Y or 3D machine coordinates.

    Accept a genray.nc path, parsed GENRAY output, GENRAYResult, or an
    OMAS/VAFT IMAS data entry with waves. A boundary may be supplied as
    (R, Z) arrays for R–Z. Coordinates and spatial axes are in metres.
    Returns (figure, axes) without displaying the figure.
    """
    if projection not in ("rz", "xy", "3d"):
        raise ValueError("projection must be 'rz', 'xy', or '3d'")
    if boundary is not None and projection != "rz":
        raise ValueError("An R–Z boundary requires projection='rz'")
    rays = _values(
        _rays(source, wave_index, tracing_index),
        ("r", "z") if projection == "rz" else ("r", "z", "phi"),
    )
    fig, ax = _axes(ax, projection="3d" if projection == "3d" else None)
    if boundary is not None:
        ax.plot(*boundary, color="0.45", linestyle="--", label="Plasma boundary")
    for index, coords in rays:
        r, z = coords[:2]
        if projection != "rz":
            phi = coords[2]
            coords = (r * np.cos(phi), r * np.sin(phi))
            if projection == "3d":
                coords = (*coords, z)
        ax.plot(*coords, label=_ray_label(label, index, len(rays)), **line_kwargs)

    if projection == "rz":
        ax.set(xlabel="R [m]", ylabel="Z [m]")
    else:
        ax.set(xlabel="X [m]", ylabel="Y [m]")
        if projection == "3d":
            ax.set_zlabel("Z [m]")
    ax.set_aspect("equal", adjustable="box" if projection != "3d" else None)
    if label or boundary is not None or len(rays) > 1:
        ax.legend()
    return fig, ax


def _arc_plot(source, key, ylabel, *, wave_index, tracing_index, ax, label, line_kwargs):
    rays = _values(_rays(source, wave_index, tracing_index), ("length", key))
    fig, ax = _axes(ax)
    for index, (length, values) in rays:
        ax.plot(length, values, label=_ray_label(label, index, len(rays)), **line_kwargs)
    ax.set(xlabel="Arc length in plasma [m]", ylabel=ylabel)
    if label or len(rays) > 1:
        ax.legend()
    return fig, ax


def plot_ray_power(
    source: Any, *, quantity="absorbed", wave_index=0, tracing_index=0, ax=None,
    label=None, **line_kwargs,
):
    """Plot cumulative electron absorption or native remaining power versus arc length.

    The IMAS mapping provides cumulative electron absorption when available.
    Native remaining power may include reflection losses. Native absorption
    is inferred from the loss along a ray only with zero reflection loss.
    Returns (figure, axes).
    """
    if quantity not in ("absorbed", "remaining"):
        raise ValueError("quantity must be 'absorbed' or 'remaining'")
    ylabel = "Cumulative electron absorption [W]" if quantity == "absorbed" else "Remaining ray power [W]"
    return _arc_plot(source, quantity, ylabel, wave_index=wave_index,
                     tracing_index=tracing_index, ax=ax, label=label, line_kwargs=line_kwargs)


def plot_ray_wavevector(
    source: Any, *, component="n_parallel", wave_index=0, tracing_index=0,
    ax=None, label=None, **line_kwargs,
):
    """Plot k_R, k_Z, k_phi, n_parallel or n_perpendicular versus ray arc length."""
    if component not in _WAVE_COMPONENTS:
        raise ValueError(f"component must be one of {', '.join(_WAVE_COMPONENTS)}")
    return _arc_plot(source, component, _WAVE_COMPONENTS[component], wave_index=wave_index,
                     tracing_index=tracing_index, ax=ax, label=label, line_kwargs=line_kwargs)


def plot_wave_power_budget(source: Any, *, wave_index=0, tracing_index=0, global_index=0, ax=None, **bar_kwargs):
    """Plot available input and absorption totals in watts without filling missing terms.

    For IMAS the input bar sums initial power over the selected traced beams.
    GENRAY supplies its own injected total and may also report reflection loss.
    Returns (figure, axes).
    """
    native = _native(source)
    if native is not None:
        budget = {
            "Injected": native.get("power_injected_w"),
            "Total absorbed": native.get("power_absorbed_w"),
            "Electron absorbed": native.get("power_absorbed_electrons_w"),
            "Reflection loss": native.get("power_absorbed_at_reflections_w"),
        }
    else:
        wave = f"waves.coherent_wave.{wave_index}"
        base = f"{wave}.beam_tracing.{tracing_index}.beam"
        initial = [get(source, f"{base}.{i}.power_initial") for i in range(count(source, base))]
        global_ = f"{wave}.global_quantities.{global_index}"
        budget = {
            "Traced input": sum(initial) if initial and all(v is not None for v in initial) else None,
            "Total absorbed": get(source, f"{global_}.power"),
            "Electron absorbed": get(source, f"{global_}.electrons.power_thermal"),
        }
    available = {name: value for name, value in budget.items() if value is not None and np.isfinite(value)}
    if not available:
        raise ValueError("No power totals are available to plot")
    fig, ax = _axes(ax)
    ax.bar(list(available), list(available.values()), **bar_kwargs)
    ax.set_ylabel("Power [W]")
    return fig, ax
