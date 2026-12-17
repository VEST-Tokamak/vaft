"""Canonical ``<domain>_image_<quantity>`` and ``<domain>_animation_<quantity>``
renderers for raster pixel data (camera frames), as opposed to
:mod:`vaft.plot.renderers.fields`'s physical ``(r, z)`` scalar fields.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..models import Image2D, ImageSequence
from ..registry import renderer
from ..presentation import presented
from ..style import finalize, resolve_axes
from .geometry import draw_geometry_layer

__all__ = [
    "camera_visible_animation_frames",
    "camera_visible_image",
    "camera_visible_image_efit_overlay",
    "camera_visible_image_field_line",
    "camera_visible_image_vacuum_field_line",
    "camera_visible_image_fluctuation",
    "camera_visible_image_frame",
    "camera_visible_image_mhd_power",
    "render_image_2d",
    "render_image_sequence",
]

_DEFAULT_FIGSIZE = (5.0, 6.0)


def _save_cad_mesh_overlay(model: Image2D, path: Path) -> None:
    """Save the VEST CAD study's dense point overlay without registering a pyplot figure."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(7, 8.5))
    FigureCanvasAgg(figure)
    try:
        axes = figure.subplots()
        axes.imshow(model.values, cmap=model.cmap, origin=model.origin, vmax=model.vmax)
        # Use scatter area in points squared for the dense CAD vertex clouds.
        for layer in model.overlays:
            axes.scatter(layer.r, layer.z, s=0.05, alpha=0.4, label=layer.label, **layer.style)
        height, width = model.values.shape
        axes.set_xlim(0, width)
        axes.set_ylim(height, 0)
        axes.set_title(model.title)
        axes.legend(markerscale=60, fontsize=7, loc="lower right")
        figure.tight_layout()
        figure.savefig(path, dpi=90)
    finally:
        figure.clear()


def _colorbar_extend(frames: Any, vmin: float | None, vmax: float | None) -> str:
    """Which ends of the colour bar get an arrow: where values lie beyond the limits.

    ``frames`` is an iterable of frames, scanned one at a time so a long
    sequence is never copied whole.
    """
    if vmin is None and vmax is None:
        return "neither"
    below = above = False
    for frame in frames:
        array = np.asarray(frame, dtype=float)
        if vmin is not None and not below:
            below = bool(np.nanmin(array, initial=np.inf) < vmin)
        if vmax is not None and not above:
            above = bool(np.nanmax(array, initial=-np.inf) > vmax)
        if below and above:
            break
    return "both" if below and above else "min" if below else "max" if above else "neither"


@presented(default_figsize=_DEFAULT_FIGSIZE)
def render_image_2d(
    model: Image2D,
    *,
    ax: Axes | None = None,
    show: bool = False,
    figsize: tuple[float, float] | None = None,
    colorbar: bool = True,
    format: str | None = None,
    theme: str | None = None,
    **style: Any,
) -> tuple[Figure, Axes]:
    """Draw an :class:`Image2D` with ``imshow`` plus its pixel-space overlays."""
    if not isinstance(model, Image2D):
        raise TypeError(
            f"expected a vaft.plot.models.Image2D; got {type(model).__name__}. "
            "Adapters such as vaft.omas.plot_* build the model from data objects."
        )
    figure, axes = resolve_axes(ax, figsize=figsize or _DEFAULT_FIGSIZE)
    # A grid that reserved a colorbar cell beside this panel (a composed
    # figure) hands it over.
    colorbar_axes = style.pop("colorbar_ax", None)

    # The builder reads cmap= too and stores it on the model; the same
    # keyword reaching here as a style must not be passed to imshow twice.
    cmap = style.pop("cmap", None) or model.cmap
    # A movie fixes its colour-bar arrows over the sequence (internal key).
    fixed_extend = style.pop("_colorbar_extend", None)

    image = axes.imshow(
        model.values, cmap=cmap, origin=model.origin,
        vmin=model.vmin, vmax=model.vmax, **style,
    )
    if colorbar:
        # Arrows on the colour bar say the range is clipped (#2533).
        extend = fixed_extend or _colorbar_extend((model.values,), model.vmin, model.vmax)
        if colorbar_axes is not None:
            figure.colorbar(image, cax=colorbar_axes, label=model.value_label, extend=extend)
        else:
            figure.colorbar(image, ax=axes, label=model.value_label, extend=extend)

    labelled = False
    for layer in model.overlays:
        draw_geometry_layer(axes, layer)
        labelled = labelled or bool(layer.label)

    axes.set_xlabel(model.x_label)
    axes.set_ylabel(model.y_label)
    if model.title:
        axes.set_title(model.title)
    if model.aspect_equal:
        axes.set_aspect("equal", adjustable="box")
    else:
        # imshow defaults to equal aspect; an aspect_equal=False model (e.g. a
        # chord-versus-time map with wildly unequal extents) must actually fill
        # the axes rather than collapse to the pixel aspect ratio.
        axes.set_aspect("auto")
    if labelled:
        axes.legend(loc="best", fontsize="small")
    return finalize(figure, axes, show=show, tight_layout=ax is None)


@presented(default_figsize=_DEFAULT_FIGSIZE)
def render_image_sequence(
    model: ImageSequence,
    *,
    ax: Axes | None = None,
    show: bool = False,
    figsize: tuple[float, float] | None = None,
    colorbar: bool = True,
    interval_ms: float = 100.0,
    save_path: str | Path | None = None,
    fps: float = 10.0,
    format: str | None = None,
    theme: str | None = None,
    **style: Any,
):
    """Animate an :class:`ImageSequence`, optionally saving it to disk.

    Returns ``(Figure, Axes, FuncAnimation)`` -- the one extension to the
    ``(Figure, Axes)`` renderer contract, since none of the other five view
    kinds models a time animation. Callers must keep a reference to the
    ``FuncAnimation`` alive (e.g. by not discarding the return value) or
    Matplotlib may garbage-collect it before it plays/renders. If
    ``save_path`` is given, the animation is written there instead of shown
    live -- ``.gif`` uses Pillow, any other extension (e.g. ``.mp4``) uses
    ffmpeg.

    For a movie of a camera plot prefer ``plot_camera_visible_image(...,
    animation=True)``: it draws each frame as the static plot
    draws it, overlays included, and records every frame's physical time.
    """
    from matplotlib import animation

    if not isinstance(model, ImageSequence):
        raise TypeError(
            f"expected a vaft.plot.models.ImageSequence; got {type(model).__name__}. "
            "Adapters such as vaft.omas.plot_* build the model from data objects."
        )
    figure, axes = resolve_axes(ax, figsize=figsize or _DEFAULT_FIGSIZE)

    cmap = style.pop("cmap", None) or model.cmap
    style.pop("_colorbar_extend", None)
    image = axes.imshow(
        model.frames[0], cmap=cmap, origin=model.origin,
        vmin=model.vmin, vmax=model.vmax, **style,
    )
    if colorbar:
        extend = _colorbar_extend(model.frames, model.vmin, model.vmax)
        figure.colorbar(image, ax=axes, label=model.value_label, extend=extend)
    axes.set_xlabel(model.x_label)
    axes.set_ylabel(model.y_label)
    title_text = axes.set_title(model.title)
    if model.aspect_equal:
        axes.set_aspect("equal", adjustable="box")
    else:
        # imshow defaults to equal aspect; an aspect_equal=False model (e.g. a
        # chord-versus-time map with wildly unequal extents) must actually fill
        # the axes rather than collapse to the pixel aspect ratio.
        axes.set_aspect("auto")

    def _update(step: int):
        image.set_data(model.frames[step])
        if not model.title:
            title_text.set_text(f"t={model.time[step]:.4f}s")
        return image, title_text

    anim = animation.FuncAnimation(
        figure, _update, frames=len(model.frames), interval=interval_ms, blit=False
    )

    if save_path is not None:
        save_path = Path(save_path).expanduser()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        writer = (
            animation.PillowWriter(fps=fps)
            if save_path.suffix.lower() == ".gif"
            else animation.FFMpegWriter(fps=fps)
        )
        anim.save(str(save_path), writer=writer)
    elif show:
        import matplotlib.pyplot as plt

        plt.show()

    return figure, axes, anim


def _image_renderer(*, domain: str, subject: str, quantity: str, description: str,
                    ids: tuple[str, ...], required_paths: tuple[str, ...],
                    optional_paths: tuple[str, ...] = ()):
    return renderer(
        domain=domain, subject=subject, view="image", quantity=quantity,
        model=Image2D, description=description, ids=ids,
        required_paths=required_paths, optional_paths=optional_paths,
    )


@_image_renderer(
    domain="camera_visible", quantity="",
    subject="camera_visible",
    description=(
        "One camera frame with optional overlays -- wall, equilibrium, field "
        "line -- through one projection (issue #261)."
    ),
    ids=("camera_visible",),
    required_paths=(
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.image_raw",
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.time",
    ),
)
def camera_visible_image(
    model: Image2D, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Camera frame with optional overlays; the ``_frame``/``_efit_overlay``/``_field_line`` renderers are its presets."""
    return render_image_2d(model, ax=ax, show=show, **style)


@_image_renderer(
    domain="camera_visible", quantity="fluctuation",
    subject="camera_visible",
    description=(
        "One FAST-camera frame with its local temporal background removed, the "
        "published step that brings fast filamentary structure out of the slowly "
        "varying line emission (issue #161)."
    ),
    ids=("camera_visible",),
    required_paths=(
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.image_raw",
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.time",
    ),
)
def camera_visible_image_fluctuation(
    model: Image2D, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """FAST-camera frame with its local temporal background subtracted."""
    return render_image_2d(model, ax=ax, show=show, **style)


@_image_renderer(
    domain="camera_visible", quantity="mhd_power",
    subject="camera_visible",
    description=(
        "Per-pixel MHD-band power divided by the local average emission: the "
        "published spectrally filtered image, which is a band magnitude and not "
        "an inverse-transform reconstruction (issue #161)."
    ),
    ids=("camera_visible",),
    required_paths=(
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.image_raw",
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.time",
    ),
)
def camera_visible_image_mhd_power(
    model: Image2D, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Normalised MHD-band power of every pixel at one time."""
    return render_image_2d(model, ax=ax, show=show, **style)


@_image_renderer(
    domain="camera_visible", quantity="frame",
    subject="camera_visible",
    description="One FAST-camera frame (raw digital levels, uncalibrated).",
    ids=("camera_visible",),
    required_paths=(
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.image_raw",
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.time",
    ),
)
def camera_visible_image_frame(
    model: Image2D, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """One FAST-camera frame (raw digital levels, uncalibrated)."""
    return render_image_2d(model, ax=ax, show=show, **style)


@_image_renderer(
    domain="camera_visible", quantity="efit_overlay",
    subject="camera_visible",
    description=(
        "FAST-camera frame with the calibrated pinhole projection of the "
        "wall, LCFS, magnetic axis, and flux surfaces overlaid."
    ),
    ids=("camera_visible", "equilibrium", "wall"),
    required_paths=(
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.image_raw",
        "equilibrium.time_slice.{i}.boundary.outline.r",
        "wall.description_2d.{i}.limiter.unit.{j}.outline.r",
    ),
)
def camera_visible_image_efit_overlay(
    model: Image2D, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """FAST-camera frame with the projected EFIT/wall overlay."""
    return render_image_2d(model, ax=ax, show=show, **style)


@_image_renderer(
    domain="camera_visible", quantity="field_line",
    subject="camera_visible",
    description=(
        "FAST-camera frame with a traced magnetic field line projected onto it."
    ),
    ids=("camera_visible", "equilibrium"),
    required_paths=(
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.image_raw",
        "equilibrium.time_slice.{i}.profiles_2d.{j}.psi",
    ),
)
def camera_visible_image_field_line(
    model: Image2D, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """FAST-camera frame with a projected traced field line."""
    return render_image_2d(model, ax=ax, show=show, **style)


@_image_renderer(
    domain="camera_visible", quantity="vacuum_field_line",
    subject="camera_visible",
    description=(
        "FAST-camera frame with vacuum field lines -- coils and vessel only, never an "
        "equilibrium -- traced from (R, Z) seeds at the frame's time (seeds=, "
        "ec_frequency_Hz= adds the ECR radius)."
    ),
    ids=("camera_visible", "pf_active", "pf_passive", "wall", "tf", "equilibrium"),
    required_paths=(
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.image_raw",
        "pf_active.coil.{i}.current.data",
        "tf.b_field_tor_vacuum_r.data",
    ),
)
def camera_visible_image_vacuum_field_line(
    model: Image2D, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """FAST-camera frame with projected vacuum field lines."""
    return render_image_2d(model, ax=ax, show=show, **style)


@renderer(
    domain="camera_visible", view="animation", quantity="frames", model=ImageSequence,
    subject="camera_visible",
    description="Animate a sequence of FAST-camera frames on a shared color scale.",
    ids=("camera_visible",),
    required_paths=(
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.image_raw",
        "camera_visible.channel.{i}.detector.{j}.frame.{k}.time",
    ),
)
def camera_visible_animation_frames(
    model: ImageSequence, *, ax: Axes | None = None, show: bool = False, **style: Any
):
    """Animate a sequence of FAST-camera frames on a shared color scale."""
    return render_image_sequence(model, ax=ax, show=show, **style)
