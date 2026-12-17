"""Read-only inventory, lossless PNG recompression and the output budget (#2597).

Everything here builds its own notebooks and images in ``tmp_path``; nothing
executes a notebook or rewrites a committed one.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import subprocess
import zlib
from pathlib import Path

import nbformat
import pytest
from PIL import Image

from notebooks import _clean_outputs as cleaner

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- helpers


def _png(size=(64, 48), *, level=0, **save) -> bytes:
    """An RGBA gradient with a text chunk and dpi, deliberately under-compressed."""
    from PIL import PngImagePlugin

    image = Image.new("RGBA", size)
    image.putdata(
        [
            (x * 4 % 256, y * 5 % 256, (x + y) % 256, 200)
            for y in range(size[1])
            for x in range(size[0])
        ]
    )
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "matplotlib version3.10, https://matplotlib.org/")
    buffer = io.BytesIO()
    image.save(
        buffer, "PNG", compress_level=level, pnginfo=info, dpi=(100, 100), **save
    )
    return buffer.getvalue()


def _with_chunk(png: bytes, kind: bytes, payload: bytes) -> bytes:
    """Insert an ancillary chunk right after IHDR (8-byte signature + 25-byte IHDR)."""
    chunk = struct.pack(">I", len(payload)) + kind + payload
    chunk += struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    return png[:33] + chunk + png[33:]


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _notebook(outputs, *, source="plot()") -> nbformat.NotebookNode:
    notebook = nbformat.v4.new_notebook()
    notebook.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
    }
    cell = nbformat.v4.new_code_cell(source)
    cell.outputs = outputs
    notebook.cells = [nbformat.v4.new_markdown_cell("# Title"), cell]
    return notebook


def _figure(raw: bytes) -> nbformat.NotebookNode:
    return nbformat.v4.new_output(
        "display_data",
        data={
            "image/png": _b64(raw),
            "text/plain": "<Figure size 640x480 with 1 Axes>",
        },
    )


def _write(path: Path, notebook) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        nbformat.write(notebook, handle)
    return path


def _git(repo: Path, *arguments: str) -> None:
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *arguments,
        ],
        check=True,
        capture_output=True,
    )


# ---------------------------------------------------------------- discovery


def test_discovery_is_recursive_and_skips_checkpoints(tmp_path):
    _write(tmp_path / "a.ipynb", _notebook([]))
    _write(tmp_path / "analysis" / "b.ipynb", _notebook([]))
    _write(
        tmp_path / "analysis" / ".ipynb_checkpoints" / "b-checkpoint.ipynb",
        _notebook([]),
    )
    found = list(cleaner.iter_notebooks([tmp_path, tmp_path / "a.ipynb"]))
    assert [p.relative_to(tmp_path).as_posix() for p in found] == [
        "a.ipynb",
        "analysis/b.ipynb",
    ]


def test_cli_normalizes_a_role_directory_recursively(tmp_path):
    notebook = _notebook(
        [
            nbformat.v4.new_output(
                "execute_result", data={"text/plain": "1"}, execution_count=3
            )
        ]
    )
    path = _write(tmp_path / "modeling" / "deep.ipynb", notebook)
    assert cleaner.main([str(tmp_path)]) == 0
    assert nbformat.read(path, as_version=4).cells[1].outputs[0].execution_count is None


# ---------------------------------------------------------------- lossless PNG


def test_recompression_is_smaller_and_decodes_identically():
    raw = _png()
    value, reason = cleaner.recompress_png(_b64(raw))
    assert reason == "recompressed"
    new = base64.b64decode(value)
    assert len(new) < len(raw)
    before, after = Image.open(io.BytesIO(raw)), Image.open(io.BytesIO(new))
    assert after.format == before.format == "PNG"
    assert (after.size, after.mode) == (before.size, before.mode)
    assert after.tobytes() == before.tobytes()
    assert after.info == before.info  # dpi and the Software text chunk survive


def test_recompression_keeps_the_trailing_newline_convention():
    value, _ = cleaner.recompress_png(_b64(_png()) + "\n")
    assert value.endswith("\n") and not value.endswith("\n\n")


def test_already_optimal_payload_is_kept_and_rerun_is_stable():
    value, _ = cleaner.recompress_png(_b64(_png()))
    assert cleaner.recompress_png(value) == (None, "re-encoding is not smaller")


@pytest.mark.parametrize(
    "payload, reason",
    [
        ("not base64!!", "payload is not valid base64"),
        (_b64(b"\xff\xd8\xff\xe0 jpeg-ish"), "payload is not a PNG"),
        (_b64(b"\x89PNG\r\n\x1a\n" + b"\0" * 30), "PNG does not decode"),
    ],
)
def test_unsupported_payloads_are_kept_with_a_reason(payload, reason):
    value, why = cleaner.recompress_png(payload)
    assert value is None and why.startswith(reason)


def test_colour_metadata_pillow_cannot_rewrite_blocks_recompression():
    """A gAMA chunk changes colour interpretation; Pillow does not write it back."""
    raw = _with_chunk(_png(), b"gAMA", struct.pack(">I", 45455))
    assert Image.open(io.BytesIO(raw)).info["gamma"] == pytest.approx(0.45455)
    value, reason = cleaner.recompress_png(_b64(raw))
    assert value is None
    assert reason == "PNG chunk(s) Pillow would drop: gAMA"


def test_palette_and_transparency_are_preserved():
    image = Image.new("P", (40, 30))
    image.putpalette([i % 256 for i in range(768)])
    image.putdata([(x + y) % 16 for y in range(30) for x in range(40)])
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=0, transparency=3)
    value, reason = cleaner.recompress_png(_b64(buffer.getvalue()))
    assert reason == "recompressed"
    after = Image.open(io.BytesIO(base64.b64decode(value)))
    assert after.mode == "P" and after.info["transparency"] == 3
    assert after.getpalette() == image.getpalette()
    assert after.tobytes() == image.tobytes()


def test_optimize_png_rewrites_once_and_keeps_fallback_text(tmp_path):
    path = _write(tmp_path / "n.ipynb", _notebook([_figure(_png())]))
    assert cleaner.clean_path(path, optimize_png=True)
    once = path.read_bytes()
    assert not cleaner.clean_path(path, optimize_png=True)
    assert not cleaner.clean_path(path)
    assert path.read_bytes() == once
    data = nbformat.read(path, as_version=4).cells[1].outputs[0].data
    assert data["text/plain"] == "<Figure size 640x480 with 1 Axes>"


def test_default_cleaning_never_touches_png_bytes(tmp_path):
    payload = _b64(_png())
    path = _write(tmp_path / "n.ipynb", _notebook([_figure(base64.b64decode(payload))]))
    cleaner.clean_path(path)
    assert (
        nbformat.read(path, as_version=4).cells[1].outputs[0].data["image/png"]
        == payload
    )


# ---------------------------------------------------------------- inventory


def test_inventory_separates_encoded_decoded_source_and_attachments(tmp_path):
    raw = _png((30, 20))
    notebook = _notebook(
        [
            _figure(raw),
            _figure(raw),
            nbformat.v4.new_output("stream", name="stdout", text="hello\n"),
        ]
    )
    markdown = nbformat.v4.new_markdown_cell("![x](attachment:x.png)")
    markdown.attachments = {"x.png": {"image/png": _b64(raw)}}
    notebook.cells.append(markdown)
    path = _write(tmp_path / "n.ipynb", notebook)
    record = cleaner.inventory_notebook(path, assess_png=True)

    assert record["file_bytes"] == path.stat().st_size
    assert record["outputs"] == 3 and record["code_cells"] == 1 and record["cells"] == 3
    png = record["mime"]["image/png"]
    assert png["count"] == 2
    assert png["encoded_bytes"] == 2 * len(_b64(raw))
    assert png["decoded_bytes"] == 2 * len(raw)
    assert record["streams"] == {"stdout": 6}
    assert record["attachments_bytes"] > len(_b64(raw))
    assert [(i["width"], i["height"]) for i in record["images"]] == [(30, 20), (30, 20)]
    assert record["images"][1]["duplicate_of"] == [1, 0]
    assert any("displayed twice" in d for d in record["diagnostics"])
    assert record["png_recompression"]["outcomes"] == {"recompressed": 2}
    assert record["largest_outputs"][0]["mime"] == ["image/png", "text/plain"]


def test_inventory_is_read_only_and_reports_broken_inputs(tmp_path):
    broken = tmp_path / "broken.ipynb"
    broken.write_text("{not json", encoding="utf-8")
    bad_image = _notebook(
        [nbformat.v4.new_output("display_data", data={"image/png": "@@@"})]
    )
    bad = _write(tmp_path / "bad.ipynb", bad_image)
    before = {p: p.read_bytes() for p in (broken, bad)}

    report = cleaner.build_report([tmp_path], assess_png=True)

    assert {p: p.read_bytes() for p in before} == before
    messages = {Path(r["path"]).name: r["diagnostics"] for r in report["notebooks"]}
    assert messages["broken.ipynb"][0].startswith("unreadable notebook JSON")
    assert "not valid base64" in messages["bad.ipynb"][0]
    assert report["aggregate"]["notebooks"] == 2


def test_oversize_images_and_outputs_are_reported_not_resized(tmp_path, monkeypatch):
    monkeypatch.setattr(cleaner, "IMAGE_WARN_PIXELS", 100)
    monkeypatch.setattr(cleaner, "OUTPUT_WARN_BYTES", 50)
    raw = _png((20, 20))
    notebook = _notebook(
        [_figure(raw), nbformat.v4.new_output("stream", name="stdout", text="x" * 200)]
    )
    path = _write(tmp_path / "n.ipynb", notebook)
    before = path.read_bytes()
    diagnostics = cleaner.inventory_notebook(path)["diagnostics"]
    assert any("20x20 px" in d for d in diagnostics)
    assert any("non-image output" in d for d in diagnostics)
    assert path.read_bytes() == before


def test_report_cli_writes_json(tmp_path, capsys):
    _write(tmp_path / "n.ipynb", _notebook([_figure(_png())]))
    target = tmp_path / "report.json"
    assert cleaner.main(["--report", "--json", str(target), str(tmp_path)]) == 0
    assert json.loads(target.read_text())["aggregate"]["images"] == 1
    assert "1 notebooks" in capsys.readouterr().out


# ---------------------------------------------------------------- budget


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repository with one committed notebook and a 4 kB budget."""
    monkeypatch.setattr(cleaner, "NOTEBOOK_BUDGET_BYTES", 4_000)
    monkeypatch.setattr(cleaner, "BUDGET_EXCEPTIONS", {})
    _git(tmp_path, "init", "-q")
    _write(tmp_path / "notebooks" / "small.ipynb", _notebook([]))
    _write(tmp_path / "notebooks" / "legacy.ipynb", _notebook([], source="x" * 6_000))
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "base")
    return tmp_path


def test_legacy_debt_warns_but_does_not_fail(repo):
    errors, warnings = cleaner.check_notebook(
        repo / "notebooks" / "legacy.ipynb", "HEAD"
    )
    assert errors == []
    assert any("legacy, not growing" in w for w in warnings)


def test_new_notebook_over_budget_fails(repo):
    path = _write(
        repo / "notebooks" / "analysis" / "new.ipynb", _notebook([], source="y" * 6_000)
    )
    errors, _ = cleaner.check_notebook(path, "HEAD")
    assert errors and "new notebook" in errors[0]
    assert cleaner.main(["--check", "--base-ref", "HEAD", str(path)]) == 1


def test_growing_over_budget_fails_and_shrinking_does_not(repo):
    path = repo / "notebooks" / "legacy.ipynb"
    _write(path, _notebook([], source="x" * 7_000))
    errors, _ = cleaner.check_notebook(path, "HEAD")
    assert errors and "grew from" in errors[0]
    _write(path, _notebook([], source="x" * 5_000))
    assert cleaner.check_notebook(path, "HEAD")[0] == []


def test_a_notebook_crossing_the_budget_fails(repo):
    path = repo / "notebooks" / "small.ipynb"
    _write(path, _notebook([], source="z" * 6_000))
    assert cleaner.check_notebook(path, "HEAD")[0]


def test_exception_ceiling_replaces_the_budget(repo, monkeypatch):
    path = repo / "notebooks" / "legacy.ipynb"
    _write(path, _notebook([], source="x" * 7_000))
    monkeypatch.setattr(
        cleaner, "BUDGET_EXCEPTIONS", {"notebooks/legacy.ipynb": (9_000, "test reason")}
    )
    assert cleaner.check_notebook(path, "HEAD") == ([], [])


def test_unnormalized_changes_fail_but_unnormalized_legacy_warns(repo):
    path = repo / "notebooks" / "small.ipynb"
    notebook = _notebook([])
    notebook.cells[1].execution_count = 7
    _write(path, notebook)
    errors, _ = cleaner.check_notebook(path, "HEAD")
    assert errors and "not normalized" in errors[0]
    _git(repo, "commit", "-q", "-am", "legacy debt")
    errors, warnings = cleaner.check_notebook(path, "HEAD")
    assert errors == [] and any("(legacy)" in w for w in warnings)


def test_check_is_read_only(repo):
    path = repo / "notebooks" / "legacy.ipynb"
    before = path.read_bytes()
    cleaner.main(["--check", "--base-ref", "HEAD", str(repo / "notebooks")])
    assert path.read_bytes() == before


def test_unresolvable_base_ref_is_an_error_not_a_pass(repo, capsys):
    assert (
        cleaner.main(["--check", "--base-ref", "no-such-ref", str(repo / "notebooks")])
        == 2
    )
    assert "does not resolve" in capsys.readouterr().err


def test_optimize_cannot_be_combined_with_read_only_modes():
    with pytest.raises(SystemExit):
        cleaner.main(["--check", "--optimize-png"])


# ---------------------------------------------------------------- repository policy


def test_budget_stays_inside_the_repository_wide_guard():
    """#2304/#207 review every new file >= 5 MB; the notebook budget must flag first."""
    assert cleaner.NOTEBOOK_BUDGET_BYTES <= 5_000_000


@pytest.mark.parametrize("relative", sorted(cleaner.BUDGET_EXCEPTIONS))
def test_every_budget_exception_is_justified_and_current(relative):
    ceiling, reason = cleaner.BUDGET_EXCEPTIONS[relative]
    path = ROOT / relative
    assert path.is_file(), f"{relative}: exception for a notebook that no longer exists"
    assert len(reason) > 30, (
        f"{relative}: give the reason the notebook may exceed the budget"
    )
    assert ceiling > cleaner.NOTEBOOK_BUDGET_BYTES, (
        f"{relative}: exception below the budget"
    )
    assert path.stat().st_size <= ceiling, f"{relative}: already above its ceiling"


# ---------------------------------------------------------------- review follow-ups


@pytest.mark.parametrize(
    "kind, payload",
    [(b"cICP", bytes([1, 13, 0, 1])), (b"tIME", bytes(7)), (b"vpAg", bytes(9))],
)
def test_chunks_pillow_cannot_carry_block_recompression(kind, payload):
    """Pillow neither reports nor writes these, so its info dict cannot detect their loss."""
    value, reason = cleaner.recompress_png(_b64(_with_chunk(_png(), kind, payload)))
    assert value is None
    assert reason == f"PNG chunk(s) Pillow would drop: {kind.decode()}"


def test_line_wrapped_base64_is_read():
    raw = _png((16, 16))
    wrapped = base64.encodebytes(raw).decode("ascii")
    assert "\n" in wrapped.rstrip("\n")
    value, reason = cleaner.recompress_png(wrapped)
    assert reason == "recompressed"
    assert (
        Image.open(io.BytesIO(base64.b64decode(value))).tobytes()
        == Image.open(io.BytesIO(raw)).tobytes()
    )


def test_a_moved_notebook_is_not_new_and_keeps_its_exception(repo, monkeypatch):
    monkeypatch.setattr(
        cleaner, "BUDGET_EXCEPTIONS", {"notebooks/legacy.ipynb": (9_000, "test reason")}
    )
    (repo / "notebooks" / "modeling").mkdir()
    _git(repo, "mv", "notebooks/legacy.ipynb", "notebooks/modeling/legacy_moved.ipynb")
    errors, warnings = cleaner.check_notebook(
        repo / "notebooks" / "modeling" / "legacy_moved.ipynb", "HEAD"
    )
    assert errors == [] and warnings == []


def test_unreadable_legacy_notebook_warns_instead_of_crashing(repo):
    path = repo / "notebooks" / "small.ipynb"
    path.write_text("{not json", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "corrupt")
    errors, warnings = cleaner.check_notebook(path, "HEAD")
    assert errors == []
    assert any("unreadable" in w for w in warnings)
