#!/usr/bin/env python3
"""Normalize Jupyter notebook outputs for version control.

Keep only static, reviewable code-cell results: text, images, and ordinary
stdout/stderr streams.  This script intentionally leaves cell sources and
notebook/kernel metadata alone.

Modes (#2597); directories are searched recursively for ``*.ipynb``:

``python notebooks/_clean_outputs.py PATH...``
    Normalize in place (the pre-commit hook).  ``--optimize-png`` also
    re-encodes PNG payloads, keeping a result only when it is smaller and
    decodes to the same format, size, mode, pixels and PNG metadata.
``--report [PATH...]``
    Read-only inventory of notebook, cell, output and MIME bytes.
``--check [--base-ref REF] [PATH...]``
    Read-only output budget for CI and pre-commit: legacy debt is reported,
    only new or changed notebooks can fail.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import nbformat
from nbformat import NotebookNode

ALLOWED_MIME_TYPES = frozenset(
    {
        "text/plain",
        "text/markdown",
        "image/png",
        "image/jpeg",
        "image/svg+xml",
    }
)
#: MIME types whose payload is human-readable text rather than base64 data.
_TEXT_MIME_TYPES = frozenset({"text/plain", "text/markdown", "image/svg+xml"})
_WIDGET_METADATA_KEYS = frozenset({"widgets", "widget_state"})
_RENDERING_CELL_METADATA_KEYS = frozenset({"slideshow", "tags"})

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: Absolute paths leak the machine that ran the notebook -- a home directory, a
#: checkout location, a per-run temporary directory -- and would differ for
#: every reader. `test_notebook_reliability` already bans such literals in cell
#: sources; outputs are held to the same standard. Order matters: the checkout
#: lives under a home directory, and temp directories are matched before the
#: generic home rule so their tails are dropped rather than kept.
_PATH_REDACTIONS = (
    (re.compile(re.escape(str(_REPO_ROOT))), "<repo>"),
    (re.compile(r"/var/folders/[^\s\"\'\],)]+"), "<tmp>"),
    (re.compile(r"/private/tmp/[^\s\"\'\],)]+"), "<tmp>"),
    (re.compile(r"(?:/Users|/home)/[^/\s\"\']+"), "~"),
)


def redact_paths(text: str) -> str:
    """Replace machine-specific absolute paths with stable placeholders."""
    for pattern, replacement in _PATH_REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def _clean_output(output: NotebookNode) -> NotebookNode | None:
    """Return a normalized output, or ``None`` when it is not reviewable."""
    if output.output_type == "stream":
        if output.get("name") in {"stdout", "stderr"}:
            text = output.get("text", "")
            if isinstance(text, list):
                text = "".join(text)
            return nbformat.v4.new_output(
                output_type="stream", name=output.name, text=redact_paths(text)
            )
        return None

    if output.output_type not in {"display_data", "execute_result"}:
        return None

    data = output.get("data", {})
    allowed_data = {}
    for mime_type in data:
        if mime_type not in ALLOWED_MIME_TYPES:
            continue
        value = data[mime_type]
        if mime_type in _TEXT_MIME_TYPES:
            if isinstance(value, list):
                value = "".join(value)
            value = redact_paths(value)
        allowed_data[mime_type] = value
    if not allowed_data:
        return None

    cleaned = nbformat.v4.new_output(output_type=output.output_type, data=allowed_data)
    if output.output_type == "execute_result":
        cleaned.execution_count = None
    return cleaned


def clean_notebook(notebook: NotebookNode) -> bool:
    """Apply the output policy in place and return whether it changed."""
    changed = False

    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue

        cleaned_metadata = {
            key: cell.metadata[key]
            for key in cell.metadata
            if key in _RENDERING_CELL_METADATA_KEYS
        }
        if cleaned_metadata != cell.metadata:
            cell.metadata = cleaned_metadata
            changed = True

        if cell.get("execution_count") is not None:
            cell.execution_count = None
            changed = True

        outputs = cell.get("outputs", [])
        cleaned_outputs = []
        for output in outputs:
            cleaned = _clean_output(output)
            if cleaned is not None:
                cleaned_outputs.append(cleaned)

        if cleaned_outputs != outputs:
            cell.outputs = cleaned_outputs
            changed = True

    for key in _WIDGET_METADATA_KEYS:
        if key in notebook.metadata:
            del notebook.metadata[key]
            changed = True

    return changed


def clean_path(path: Path, *, optimize_png: bool = False) -> bool:
    """Clean *path*, rewriting it only when its normalized content differs."""
    with path.open(encoding="utf-8") as source:
        notebook = nbformat.read(source, as_version=nbformat.NO_CONVERT)

    changed = clean_notebook(notebook)
    if optimize_png:
        changed = bool(optimize_notebook_pngs(notebook)["replaced"]) or changed
    if not changed:
        return False

    with path.open("w", encoding="utf-8") as destination:
        nbformat.write(notebook, destination, version=nbformat.NO_CONVERT)
    return True


# --------------------------------------------------------------------------
# Lossless PNG recompression (#2597)
# --------------------------------------------------------------------------

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
#: Chunks Pillow's PNG writer emits from what it read (``info``/``text``);
#: any other chunk in the original would be silently dropped by a re-encode.
_PNG_CHUNKS_PILLOW_WRITES = frozenset(
    {"IHDR", "PLTE", "tRNS", "iCCP", "pHYs", "tEXt", "zTXt", "iTXt", "IDAT", "IEND"}
)


def _png_chunk_types(raw: bytes) -> list[str]:
    """Chunk types in file order (stops at a truncated chunk)."""
    types, offset = [], len(_PNG_SIGNATURE)
    while offset + 8 <= len(raw):
        length = int.from_bytes(raw[offset : offset + 4], "big")
        types.append(raw[offset + 4 : offset + 8].decode("latin-1"))
        offset += 12 + length
    return types


def _payload_text(value) -> str:
    return "".join(value) if isinstance(value, list) else value


def recompress_png(value: str) -> tuple[str | None, str]:
    """Return ``(smaller_payload, reason)`` for a base64 ``image/png`` value.

    The payload is re-encoded with Pillow (``optimize=True``, zlib level 9).
    It is returned only when the new file is smaller **and** re-opening it
    gives the same format, dimensions, mode, palette, decoded pixel bytes and
    ``info`` dictionary (transparency, gamma/ICC colour interpretation, dpi,
    text chunks).  Otherwise ``None`` is returned with the reason the original
    bytes were kept.  Never lossy: no palette conversion, alpha removal or
    resizing is attempted.
    """
    try:
        from PIL import Image
    except ImportError:  # Pillow ships with Matplotlib, a VAFT dependency.
        return None, "Pillow is not installed"

    text = _payload_text(value)
    stripped = text.rstrip("\n")
    trailing = text[len(stripped) :]
    try:
        raw = base64.b64decode("".join(stripped.split()), validate=True)
    except (binascii.Error, ValueError):
        return None, "payload is not valid base64"
    if not raw.startswith(_PNG_SIGNATURE):
        return None, "payload is not a PNG"
    try:
        original = Image.open(io.BytesIO(raw))
        original.load()
    except Exception as error:  # noqa: BLE001 - any decoder failure means "keep"
        return None, f"PNG does not decode ({type(error).__name__})"
    if getattr(original, "n_frames", 1) != 1:
        return None, "animated PNG"
    foreign = sorted(set(_png_chunk_types(raw)) - _PNG_CHUNKS_PILLOW_WRITES)
    if foreign:
        # Pillow neither reports nor writes these (cICP, sBIT, bKGD, tIME, ...);
        # the info comparison below cannot see them, so keep the original.
        return None, "PNG chunk(s) Pillow would drop: " + ", ".join(foreign)

    from PIL import PngImagePlugin

    info = dict(original.info)
    pnginfo = PngImagePlugin.PngInfo()
    for key, text_value in getattr(original, "text", {}).items():
        pnginfo.add_text(key, text_value)
    options = {"optimize": True, "pnginfo": pnginfo}
    for key in ("dpi", "transparency", "icc_profile"):
        if key in info:
            options[key] = info[key]

    buffer = io.BytesIO()
    try:
        original.save(buffer, format="PNG", **options)
    except Exception as error:  # noqa: BLE001
        return None, f"PNG does not re-encode ({type(error).__name__})"
    candidate = buffer.getvalue()
    if len(candidate) >= len(raw):
        return None, "re-encoding is not smaller"

    reopened = Image.open(io.BytesIO(candidate))
    reopened.load()
    if reopened.format != "PNG" or reopened.size != original.size:
        return None, "format or dimensions would change"
    if reopened.mode != original.mode or reopened.getpalette() != original.getpalette():
        return None, "mode or palette would change"
    if dict(reopened.info) != info:
        return None, "PNG metadata (colour, transparency, dpi or text) would change"
    if reopened.tobytes() != original.tobytes():
        return None, "decoded pixels would change"
    return base64.b64encode(candidate).decode("ascii") + trailing, "recompressed"


def optimize_notebook_pngs(notebook: NotebookNode) -> dict:
    """Recompress ``image/png`` outputs in place where :func:`recompress_png` allows.

    Returns ``{"replaced": n, "saved_bytes": encoded bytes saved,
    "kept": Counter(reason)}``.
    """
    summary = {"replaced": 0, "saved_bytes": 0, "kept": Counter()}
    for cell in notebook.cells:
        for output in cell.get("outputs", []) if cell.cell_type == "code" else []:
            data = output.get("data", {})
            if "image/png" not in data:
                continue
            before = _payload_text(data["image/png"])
            after, reason = recompress_png(before)
            if after is None:
                summary["kept"][reason] += 1
                continue
            data["image/png"] = after
            summary["replaced"] += 1
            summary["saved_bytes"] += len(before) - len(after)
    return summary


# --------------------------------------------------------------------------
# Read-only inventory and budget (#2597)
# --------------------------------------------------------------------------

#: Thresholds chosen from the 2026-12-05 inventory of 61 research notebooks
#: (docs/architecture/data_assets/measurements/2026-12-05-notebook-outputs.md):
#: 511 PNG figures, median 0.33 Mpx / 80 kB encoded, P99 1.8 Mpx / 415 kB,
#: largest 3.9 Mpx / 594 kB; the largest non-image output is 22 kB.  The
#: warnings flag roughly the top percent; nothing is resized or truncated.
IMAGE_WARN_PIXELS = 2_000_000
IMAGE_WARN_ENCODED_BYTES = 400_000
OUTPUT_WARN_BYTES = 100_000

#: Per-notebook serialized budget.  58 of 61 notebooks are below it (the next
#: largest is 2.3 MB); it stays below the repository-wide 5 MB new-file review
#: of #2304/#207, so a notebook is flagged here before the guard sees it.
NOTEBOOK_BUDGET_BYTES = 3_000_000

#: Notebooks allowed above the budget, each with its own ceiling and reason.
#: Ceilings sit ~5 % above the 2026-12-05 size so an ordinary re-run (PNG
#: bytes jitter between renders) does not fail, but the notebook cannot keep
#: growing.  Paths are relative to the repository root.
BUDGET_EXCEPTIONS: dict[str, tuple[int, str]] = {
    "notebooks/conference_operational_space_atlas.ipynb": (
        10_750_000,
        (
            "conference operational-space atlas (2026-10 talk): the figure panels "
            "are the deliverable; splitting it belongs to the #2444 role layout"
        ),
    ),
    "notebooks/multi_machine_operation_space_database.ipynb": (
        5_000_000,
        (
            "multi-machine population figures; ceiling held at the 5 MB "
            "repository-wide review threshold rather than above it"
        ),
    ),
    "notebooks/plotting_sample_using_vaft_plot_module.ipynb": (
        4_500_000,
        (
            "the vaft.plot gallery: its stored figures are the evidence "
            "test/architecture/notebooks/test_notebook_outputs.py requires and have been lost three times; "
            "the gallery measured 4,242,812 bytes with 52 PNGs "
            "as verified on 2026-12-17 (#2670)"
        ),
    ),
}

_SERIALIZE = {"indent": 1, "sort_keys": True, "ensure_ascii": False}


def _json_bytes(value) -> int:
    """UTF-8 bytes of *value* serialized the way nbformat writes notebooks."""
    return len(json.dumps(value, **_SERIALIZE).encode("utf-8"))


def iter_notebooks(paths: Iterable[Path]) -> Iterator[Path]:
    """Yield notebooks named by *paths*, searching directories recursively.

    Checkpoint copies (``.ipynb_checkpoints``) are skipped; each notebook is
    yielded once, in sorted order per argument.
    """
    seen: set[Path] = set()
    for path in paths:
        candidates = sorted(path.rglob("*.ipynb")) if path.is_dir() else [path]
        for candidate in candidates:
            if ".ipynb_checkpoints" in candidate.parts:
                continue
            key = candidate.resolve()
            if key not in seen:
                seen.add(key)
                yield candidate


def _display_path(path: Path) -> str:
    """Repository-relative when possible, so reports do not pin a checkout."""
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _image_shape(mime: str, raw: bytes) -> tuple[int, int] | None:
    """Pixel dimensions from the image header, without decoding pixels."""
    if mime == "image/png" and raw.startswith(_PNG_SIGNATURE) and len(raw) >= 24:
        return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as image:
            return image.size
    except Exception:  # noqa: BLE001 - unknown or broken image: no shape
        return None


def inventory_notebook(path: Path, *, assess_png: bool = False) -> dict:
    """Measure where the serialized bytes of one notebook go.  Read-only.

    ``source_bytes``/``outputs_bytes``/``attachments_bytes``/metadata bytes are
    each serialized with nbformat's layout, so they show the split but do not
    add up exactly to ``file_bytes`` (cell structure and indentation are the
    remainder).  For base64 images ``encoded_bytes`` is what the JSON stores
    and ``decoded_bytes`` is the image file; ``text/*`` payloads count UTF-8
    bytes.  With *assess_png* each PNG is also trial-recompressed in memory.
    """
    raw_file = path.read_bytes()
    record: dict = {
        "path": _display_path(path),
        "file_bytes": len(raw_file),
        "cells": 0,
        "code_cells": 0,
        "outputs": 0,
        "source_bytes": 0,
        "outputs_bytes": 0,
        "attachments_bytes": 0,
        "notebook_metadata_bytes": 0,
        "cell_metadata_bytes": 0,
        "mime": {},
        "streams": {},
        "images": [],
        "largest_outputs": [],
        "diagnostics": [],
    }
    try:
        notebook = json.loads(raw_file)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        record["diagnostics"].append(f"unreadable notebook JSON: {error}")
        if assess_png:
            record["png_recompression"] = {"outcomes": {}, "saved_encoded_bytes": 0}
        return record

    record["notebook_metadata_bytes"] = _json_bytes(notebook.get("metadata", {}))
    sized_outputs = []
    first_seen: dict[str, tuple[int, int]] = {}
    png_trial = Counter()
    png_saved = 0
    for cell_index, cell in enumerate(notebook.get("cells", [])):
        record["cells"] += 1
        record["source_bytes"] += len(
            _payload_text(cell.get("source", "")).encode("utf-8")
        )
        record["cell_metadata_bytes"] += _json_bytes(cell.get("metadata", {}))
        if cell.get("attachments"):
            record["attachments_bytes"] += _json_bytes(cell["attachments"])
        if cell.get("cell_type") != "code":
            continue
        record["code_cells"] += 1
        for output_index, output in enumerate(cell.get("outputs", [])):
            size = _json_bytes(output)
            record["outputs"] += 1
            record["outputs_bytes"] += size
            mimes = sorted(output.get("data", {}))
            sized_outputs.append(
                (size, cell_index, output_index, output.get("output_type"), mimes)
            )
            if size > OUTPUT_WARN_BYTES and not any(
                m.startswith("image/") for m in mimes
            ):
                record["diagnostics"].append(
                    f"cell {cell_index} output {output_index}: {size} bytes of "
                    f"non-image output (> {OUTPUT_WARN_BYTES})"
                )
            if output.get("output_type") == "stream":
                name = output.get("name", "?")
                record["streams"][name] = record["streams"].get(name, 0) + len(
                    _payload_text(output.get("text", "")).encode("utf-8")
                )
            for mime, value in output.get("data", {}).items():
                text = (
                    _payload_text(value)
                    if isinstance(value, (str, list))
                    else json.dumps(value)
                )
                entry = record["mime"].setdefault(
                    mime, {"count": 0, "encoded_bytes": 0, "decoded_bytes": 0}
                )
                entry["count"] += 1
                entry["encoded_bytes"] += len(text.encode("utf-8"))
                if not mime.startswith("image/") or mime == "image/svg+xml":
                    entry["decoded_bytes"] += len(text.encode("utf-8"))
                    continue
                try:
                    raw = base64.b64decode("".join(text.split()), validate=True)
                except (binascii.Error, ValueError):
                    record["diagnostics"].append(
                        f"cell {cell_index} output {output_index}: {mime} is not valid base64"
                    )
                    continue
                entry["decoded_bytes"] += len(raw)
                shape = _image_shape(mime, raw)
                image = {
                    "cell": cell_index,
                    "output": output_index,
                    "mime": mime,
                    "width": shape[0] if shape else None,
                    "height": shape[1] if shape else None,
                    "encoded_bytes": len(text),
                    "decoded_bytes": len(raw),
                }
                record["images"].append(image)
                earlier = first_seen.setdefault(text, (cell_index, output_index))
                if earlier != (cell_index, output_index):
                    image["duplicate_of"] = list(earlier)
                    record["diagnostics"].append(
                        f"cell {cell_index} output {output_index}: {mime} is byte-identical "
                        f"to cell {earlier[0]} output {earlier[1]} (displayed twice)"
                    )
                pixels = shape[0] * shape[1] if shape else 0
                if pixels > IMAGE_WARN_PIXELS or len(text) > IMAGE_WARN_ENCODED_BYTES:
                    record["diagnostics"].append(
                        f"cell {cell_index} output {output_index}: {mime} "
                        f"{image['width']}x{image['height']} px, {len(text)} encoded bytes "
                        f"(warn > {IMAGE_WARN_PIXELS} px or > {IMAGE_WARN_ENCODED_BYTES} bytes)"
                    )
                if assess_png and mime == "image/png":
                    smaller, reason = recompress_png(text)
                    png_trial[reason] += 1
                    if smaller is not None:
                        png_saved += len(text) - len(smaller)
    sized_outputs.sort(key=lambda item: item[0], reverse=True)
    record["largest_outputs"] = [
        {
            "bytes": size,
            "cell": cell,
            "output": index,
            "output_type": kind,
            "mime": mimes,
        }
        for size, cell, index, kind, mimes in sized_outputs[:5]
    ]
    if assess_png:
        record["png_recompression"] = {
            "outcomes": dict(sorted(png_trial.items())),
            "saved_encoded_bytes": png_saved,
        }
    return record


def _percentile(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


def build_report(paths: Iterable[Path], *, assess_png: bool = False) -> dict:
    """Per-notebook records plus an aggregate.  Read-only; executes nothing."""
    notebooks = [
        inventory_notebook(path, assess_png=assess_png)
        for path in iter_notebooks(paths)
    ]
    mime_totals: dict = {}
    for record in notebooks:
        for mime, entry in record["mime"].items():
            total = mime_totals.setdefault(
                mime, {"count": 0, "encoded_bytes": 0, "decoded_bytes": 0}
            )
            for key in total:
                total[key] += entry[key]
    images = [image for record in notebooks for image in record["images"]]
    pixels = [i["width"] * i["height"] for i in images if i["width"]]
    encoded = [i["encoded_bytes"] for i in images]
    aggregate = {
        "notebooks": len(notebooks),
        "file_bytes": sum(r["file_bytes"] for r in notebooks),
        "source_bytes": sum(r["source_bytes"] for r in notebooks),
        "outputs_bytes": sum(r["outputs_bytes"] for r in notebooks),
        "attachments_bytes": sum(r["attachments_bytes"] for r in notebooks),
        "notebook_metadata_bytes": sum(r["notebook_metadata_bytes"] for r in notebooks),
        "cell_metadata_bytes": sum(r["cell_metadata_bytes"] for r in notebooks),
        "mime": dict(
            sorted(mime_totals.items(), key=lambda kv: -kv[1]["encoded_bytes"])
        ),
        "images": len(images),
        "duplicate_images": sum(1 for i in images if "duplicate_of" in i),
        "duplicate_image_encoded_bytes": sum(
            i["encoded_bytes"] for i in images if "duplicate_of" in i
        ),
        "image_pixels_percentiles": {
            f"p{int(q * 100)}": _percentile(pixels, q) for q in (0.5, 0.9, 0.99, 1.0)
        },
        "image_encoded_bytes_percentiles": {
            f"p{int(q * 100)}": _percentile(encoded, q) for q in (0.5, 0.9, 0.99, 1.0)
        },
        "thresholds": {
            "notebook_budget_bytes": NOTEBOOK_BUDGET_BYTES,
            "image_warn_pixels": IMAGE_WARN_PIXELS,
            "image_warn_encoded_bytes": IMAGE_WARN_ENCODED_BYTES,
            "output_warn_bytes": OUTPUT_WARN_BYTES,
        },
    }
    if assess_png:
        outcomes = Counter()
        for record in notebooks:
            outcomes.update(record["png_recompression"]["outcomes"])
        aggregate["png_recompression"] = {
            "outcomes": dict(sorted(outcomes.items())),
            "saved_encoded_bytes": sum(
                r["png_recompression"]["saved_encoded_bytes"] for r in notebooks
            ),
        }
    largest_images = sorted(
        ({"path": r["path"], **image} for r in notebooks for image in r["images"]),
        key=lambda image: image["encoded_bytes"],
        reverse=True,
    )[:10]
    return {
        "aggregate": aggregate,
        "largest_images": largest_images,
        "notebooks": notebooks,
    }


def format_report(report: dict) -> str:
    """Plain-text summary of :func:`build_report` (the JSON is the full record)."""
    aggregate = report["aggregate"]
    lines = [
        f"{aggregate['notebooks']} notebooks, {aggregate['file_bytes']:,} bytes serialized",
        (
            f"  sources {aggregate['source_bytes']:,}  outputs {aggregate['outputs_bytes']:,}  "
            f"attachments {aggregate['attachments_bytes']:,}  "
            f"metadata {aggregate['notebook_metadata_bytes'] + aggregate['cell_metadata_bytes']:,}"
        ),
        "MIME (count, encoded bytes, decoded bytes):",
    ]
    for mime, entry in aggregate["mime"].items():
        lines.append(
            f"  {mime:<16} {entry['count']:>5} {entry['encoded_bytes']:>12,} {entry['decoded_bytes']:>12,}"
        )
    lines.append(
        f"images: {aggregate['images']} ({aggregate['duplicate_images']} byte-identical repeats, "
        f"{aggregate['duplicate_image_encoded_bytes']:,} bytes), "
        f"pixels {aggregate['image_pixels_percentiles']}"
    )
    if "png_recompression" in aggregate:
        lines.append(f"PNG recompression trial: {aggregate['png_recompression']}")
    lines.append("notebooks by size:")
    for record in sorted(report["notebooks"], key=lambda r: -r["file_bytes"]):
        lines.append(
            f"  {record['file_bytes']:>11,}  outputs {record['outputs_bytes']:>11,}  "
            f"images {len(record['images']):>3}  {record['path']}"
        )
        lines.extend(f"      ! {message}" for message in record["diagnostics"])
    return "\n".join(lines)


def _git(cwd: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(cwd), *arguments], capture_output=True, text=True, check=False
    )


def _base_blob(
    path: Path, base_ref: str
) -> tuple[str, str | None, str | None, int | None]:
    """``(relative path, base path, base blob id, base size)``; None if absent."""
    toplevel = _git(path.resolve().parent, "rev-parse", "--show-toplevel")
    if toplevel.returncode != 0:
        raise RuntimeError(f"{path} is not inside a git repository")
    root = Path(toplevel.stdout.strip())
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    if (
        _git(
            root, "rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}"
        ).returncode
        != 0
    ):
        raise RuntimeError(f"base ref {base_ref!r} does not resolve")
    base_path = relative
    blob = _git(root, "rev-parse", "--verify", "--quiet", f"{base_ref}:{relative}")
    if blob.returncode != 0:
        # A moved notebook (e.g. into a #2444 role directory) is not new: follow
        # the rename git detects between the base and the working tree.
        base_path = _renamed_from(root, base_ref, relative)
        if base_path is None:
            return relative, None, None, None
        blob = _git(root, "rev-parse", "--verify", "--quiet", f"{base_ref}:{base_path}")
    size = _git(root, "cat-file", "-s", blob.stdout.strip())
    return relative, base_path, blob.stdout.strip(), int(size.stdout)


def _renamed_from(root: Path, base_ref: str, relative: str) -> str | None:
    """The base path git pairs with *relative* as a rename, if any."""
    diff = _git(
        root, "diff", "--find-renames", "--name-status", "--diff-filter=R", base_ref
    )
    for line in diff.stdout.splitlines():
        fields = line.split("\t")
        if len(fields) == 3 and fields[2] == relative:
            return fields[1]
    return None


def _is_normalized(path: Path) -> bool:
    try:
        with path.open(encoding="utf-8") as source:
            notebook = nbformat.read(source, as_version=nbformat.NO_CONVERT)
    except Exception:  # noqa: BLE001 - unreadable: cannot be normalized
        return False
    return not clean_notebook(notebook)


def check_notebook(path: Path, base_ref: str) -> tuple[list[str], list[str]]:
    """Return ``(errors, warnings)`` for one notebook against *base_ref*.

    A notebook is *changed* when it is new or its blob differs from the base.
    A notebook git detects as renamed is compared with its base path, and keeps
    that path's :data:`BUDGET_EXCEPTIONS` entry until the entry is re-keyed.
    Errors only ever come from changed notebooks:

    * a new notebook above its ceiling;
    * a changed notebook above its ceiling that is larger than at the base;
    * a changed notebook the cleaner would still rewrite.

    Legacy debt (unchanged notebooks above the ceiling or not normalized) and
    oversize images/outputs are warnings.  The ceiling is
    :data:`NOTEBOOK_BUDGET_BYTES` unless :data:`BUDGET_EXCEPTIONS` names one.
    """
    relative, base_path, base_blob, base_size = _base_blob(path, base_ref)
    size = path.stat().st_size
    current_blob = _git(
        path.resolve().parent, "hash-object", str(path.resolve())
    ).stdout.strip()
    changed = base_blob is None or current_blob != base_blob
    ceiling, _reason = BUDGET_EXCEPTIONS.get(
        relative, BUDGET_EXCEPTIONS.get(base_path, (NOTEBOOK_BUDGET_BYTES, ""))
    )
    errors: list[str] = []
    warnings: list[str] = []
    if size > ceiling:
        message = (
            f"{relative}: {size:,} bytes exceeds the {ceiling:,}-byte notebook budget"
        )
        if base_size is None:
            errors.append(f"{message} (new notebook)")
        elif changed and size > base_size:
            errors.append(f"{message} and grew from {base_size:,} bytes")
        else:
            warnings.append(f"{message} (legacy, not growing)")
    if not _is_normalized(path):
        message = f"{relative}: not normalized (or unreadable); run python notebooks/_clean_outputs.py {relative}"
        (errors if changed else warnings).append(
            message if changed else f"{message} (legacy)"
        )
    warnings.extend(f"{relative}: {d}" for d in inventory_notebook(path)["diagnostics"])
    return errors, warnings


def main(paths: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="notebooks or directories (searched recursively); "
        "--report/--check default to notebooks/",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true", help="read-only size inventory")
    mode.add_argument(
        "--check", action="store_true", help="read-only output budget check"
    )
    parser.add_argument(
        "--optimize-png",
        action="store_true",
        help="normalize mode: also recompress PNG payloads losslessly (smaller only)",
    )
    parser.add_argument(
        "--assess-png", action="store_true", help="--report: trial PNG recompression"
    )
    parser.add_argument(
        "--json", type=Path, help="--report: also write the full JSON record here"
    )
    parser.add_argument(
        "--base-ref",
        default="HEAD",
        help="--check: what 'new' and 'growing' are relative to",
    )
    arguments = parser.parse_args(paths)

    invalid_paths = [
        path
        for path in arguments.paths
        if not path.is_dir() and path.suffix != ".ipynb"
    ]
    if invalid_paths:
        parser.error(
            "only .ipynb files are supported: " + ", ".join(map(str, invalid_paths))
        )
    if arguments.optimize_png and (arguments.report or arguments.check):
        parser.error(
            "--optimize-png rewrites notebooks; it cannot be combined with --report/--check"
        )

    if arguments.report or arguments.check:
        targets = arguments.paths or [Path(__file__).resolve().parent]
    elif arguments.paths:
        targets = arguments.paths
    else:
        parser.error("name the notebooks to normalize")

    if arguments.report:
        report = build_report(targets, assess_png=arguments.assess_png)
        print(format_report(report))
        if arguments.json:
            arguments.json.write_text(
                json.dumps(report, indent=1) + "\n", encoding="utf-8"
            )
        return 0

    if arguments.check:
        failed = False
        for path in iter_notebooks(targets):
            try:
                errors, warnings = check_notebook(path, arguments.base_ref)
            except RuntimeError as error:
                print(f"error: {error}", file=sys.stderr)
                return 2
            for message in warnings:
                print(f"warning: {message}")
            for message in errors:
                print(f"error: {message}")
            failed = failed or bool(errors)
        return 1 if failed else 0

    for path in iter_notebooks(targets):
        if clean_path(path, optimize_png=arguments.optimize_png):
            print(f"normalized {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
