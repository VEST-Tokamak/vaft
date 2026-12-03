"""Thin discovery projection of the generated Plot and Diagram catalogs (#2486).

The Plot and Diagram catalogs stay authoritative: this module only re-shapes
their generated snapshots into one compact row per canonical scientific object
(id, title, summary, keywords, facet values, preview descriptor, detail
anchor), which the documentation gallery loads and filters in the browser.

It reads the catalog YAML files the earlier generators in
``docs/generators.yml`` have just written next to ``--output``; it never
introspects the library a second time and holds no hand-written registry.
The snapshot's ``source`` list records the checksum of this module and of
both catalog files, so ``docs/build.py`` can prove which tree it came from.

Run as ``python -m vaft._gallery_projection --output docs/_data/gallery_projection.yml``.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_GENERATOR = "python -m vaft._gallery_projection"
_ROOT = Path(__file__).resolve().parents[1]
INPUTS = {"plot": "plot_catalog.yml", "diagram": "diagram_catalog.yml"}

#: Facets the gallery offers, in display order. ``tier`` decides whether a
#: facet is shown at once or folded; values are sorted by label unless the
#: facet names an explicit order.
PLOT_FACETS = (
    {"key": "subject", "label": "Subject", "tier": "primary"},
    {"key": "view", "label": "View", "tier": "primary"},
    {"key": "kind", "label": "Subject kind", "tier": "secondary"},
    {"key": "ids", "label": "IDS", "tier": "secondary"},
    {"key": "backend", "label": "Backend", "tier": "secondary"},
    {"key": "preview", "label": "Preview", "tier": "secondary",
     "order": ["rendered", "stale", "no_sample", "no_figure", "failed", "missing"]},
)
DIAGRAM_FACETS = (
    {"key": "family", "label": "Family", "tier": "primary"},
    {"key": "capability", "label": "Representation", "tier": "primary",
     "order": ["static", "animated", "state_selection"]},
    {"key": "formula", "label": "Formula", "tier": "secondary", "order": ["linked", "none"]},
)
#: What the preview status means to a reader; the gallery shows the reason
#: instead of a picture, never an invented one.
PREVIEW_REASONS = {
    "rendered": "",
    "no_sample": "No packaged sample can draw it",
    "no_figure": "Table or text view",
    "failed": "Not drawable from the samples",
    "missing": "No thumbnail recorded",
}
VALUE_LABELS = {
    "preview": {"rendered": "Rendered", "stale": "Stale", "no_sample": "No sample",
                "no_figure": "Table or text", "failed": "Failed", "missing": "Missing"},
    "capability": {"static": "Static SVG", "animated": "Animated replay",
                   "state_selection": "Interactive state selection"},
    "formula": {"linked": "Linked to vaft.formula", "none": "No formula link"},
}


class GalleryProjectionError(ValueError):
    """A catalog row the gallery cannot represent faithfully."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tokens(*values: Any) -> list[str]:
    """Lower-case search keywords that are not already in the title, summary
    or facet values (the browser searches those too), de-duplicated.

    An underscored term also yields its underscore-free form, so ``q_95``
    finds ``q95``; the browser splits the query the same way.
    """
    seen: dict[str, None] = {}
    for value in values:
        items = value if isinstance(value, (list, tuple)) else [value]
        for item in items:
            text = str(item or "").strip().lower()
            if not text:
                continue
            for token in (text, text.replace("_", "")):
                if len(token) > 1:
                    seen.setdefault(token, None)
    return list(seen)


def _facets(definitions: Iterable[Mapping], items: list[dict], labels: Mapping[str, Mapping[str, str]]) -> list[dict]:
    """Facet definitions with every value present in ``items`` and its label."""
    result = []
    for definition in definitions:
        key = definition["key"]
        present = {value for item in items for value in item["facets"].get(key, [])}
        names = labels.get(key, {})
        order = definition.get("order")
        values = sorted(present, key=lambda v: (order.index(v) if order and v in order else len(order or ()),
                                                 names.get(v, v).lower()))
        result.append({
            "key": key, "label": definition["label"], "tier": definition["tier"],
            "values": [{"value": v, "label": names.get(v, v)} for v in values],
        })
    return result


def plot_items(catalog: Mapping) -> dict:
    """One gallery row per registered plot; entry points stay on the reference page."""
    subjects = {subject["name"]: subject for subject in catalog["subjects"]}
    items = []
    for plot in catalog["plots"]:
        subject = subjects.get(plot["subject"])
        if subject is None:
            raise GalleryProjectionError(f"plot {plot['name']}: unknown subject {plot['subject']!r}")
        thumbnail = plot.get("thumbnail") or {}
        status = thumbnail.get("status") or "missing"
        if status not in PREVIEW_REASONS:
            raise GalleryProjectionError(f"plot {plot['name']}: unknown thumbnail status {status!r}")
        stale = thumbnail.get("stale") or ""
        preview = {"status": status, "reason": PREVIEW_REASONS[status], "stale": stale}
        if status == "rendered":
            preview.update(src=thumbnail["png"], alt=f"{plot['name']}, drawn from sample shot {thumbnail['shot']}",
                           caption=f"shot {thumbnail['shot']}")
        items.append({
            "id": plot["name"],
            "title": plot["name"],
            "qualified_name": plot["adapter"],
            "summary": plot["description"],
            "status": plot["status"],
            "badges": [plot["view"], *([plot["quantity"]] if plot["quantity"] else [])],
            "keywords": _tokens(subject.get("aliases", []), plot["quantity"], plot["domain"], plot["model"]),
            "facets": {
                "subject": [plot["subject"]],
                "view": [plot["view"]],
                "kind": [subject["kind"]],
                "ids": list(plot["ids"]),
                "backend": list(plot["backends"]),
                "preview": [status, *(["stale"] if stale else [])],
            },
            "preview": preview,
            "detail": f"#{plot['name']}",
        })
    return {"facets": _facets(PLOT_FACETS, items, VALUE_LABELS), "items": items}


def diagram_items(catalog: Mapping) -> dict:
    """One gallery row per diagram builder; its assets are variants, not new identities."""
    families = {family["name"]: family for family in catalog["families"]}
    assets = {asset["asset"]: asset for asset in catalog["assets"]}
    items = []
    for builder in catalog["builders"]:
        family = families.get(builder["family"])
        if family is None:
            raise GalleryProjectionError(f"diagram {builder['name']}: unknown family {builder['family']!r}")
        variants = [assets[name] for name in builder["assets"] if name in assets]
        if len(variants) != len(builder["assets"]):
            raise GalleryProjectionError(f"diagram {builder['name']}: asset missing from the catalog")
        capability = ["static"] if variants else []
        if builder.get("animations"):
            capability.append("animated")
        # #2488 declarations, when the catalog carries them; never inferred
        capability += sorted({row["mode"] for row in builder.get("interactions") or []})
        if variants:
            preview = {"status": "rendered", "reason": "", "stale": "", "src": variants[0]["svg"],
                       "alt": f"{builder['name']} ({Path(variants[0]['asset']).stem})",
                       "caption": f"{len(variants)} variants" if len(variants) > 1 else ""}
        else:
            preview = {"status": "missing", "reason": "No committed SVG", "stale": ""}
        formula = [row["name"] for row in builder.get("formula") or []]
        items.append({
            "id": builder["name"],
            "title": builder["name"],
            "qualified_name": f"vaft.diagram.{builder['name']}",
            "summary": builder["summary"],
            "status": "canonical",
            "badges": [family["name"].replace("_", " ")],
            "keywords": _tokens(family["title"], formula),
            "facets": {
                "family": [family["name"]],
                "capability": capability,
                "formula": ["linked" if formula else "none"],
            },
            "preview": preview,
            "detail": f"#{builder['name']}",
        })
    labels = dict(VALUE_LABELS, family={name: f["title"] for name, f in families.items()})
    return {"facets": _facets(DIAGRAM_FACETS, items, labels), "items": items}


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def gallery_snapshot(catalog_dir: str | Path, provenance: Mapping[str, str] | None = None) -> dict:
    """The projection of both catalogs found in ``catalog_dir``."""
    import yaml

    directory = Path(catalog_dir)
    paths = {kind: directory / name for kind, name in INPUTS.items()}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise GalleryProjectionError(f"generate the catalogs first; missing {missing}")
    catalogs = {kind: yaml.safe_load(p.read_text(encoding="utf-8")) for kind, p in paths.items()}
    galleries = {"plot": plot_items(catalogs["plot"]), "diagram": diagram_items(catalogs["diagram"])}
    for kind, gallery in galleries.items():
        ids = [item["id"] for item in gallery["items"]]
        if len(set(ids)) != len(ids):
            raise GalleryProjectionError(f"{kind}: duplicate gallery id")
    sources = [Path(__file__), *paths.values()]
    snapshot: dict = {
        "schema_version": SCHEMA_VERSION,
        "generator": _GENERATOR,
        "source": [{"path": _relative(p), "sha256": _sha256(p)} for p in sources],
        **galleries,
    }
    if provenance:
        snapshot["provenance"] = {key: provenance[key] for key in sorted(provenance)}
    return snapshot


def _dump(snapshot: Mapping[str, Any]) -> str:
    import yaml

    return yaml.safe_dump(dict(snapshot), allow_unicode=True, sort_keys=False, default_flow_style=False, width=100)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", required=True, help="YAML destination for the projection")
    parser.add_argument("--catalogs", help="directory holding the generated catalogs (default: next to --output)")
    parser.add_argument("--provenance-commit", help="Commit the source tree was taken from")
    parser.add_argument("--provenance-ref", help="Ref that commit was resolved from")
    arguments = parser.parse_args(argv)
    destination = Path(arguments.output)
    provenance = {key: value for key, value in (("commit", arguments.provenance_commit),
                                                ("ref", arguments.provenance_ref)) if value}
    try:
        snapshot = gallery_snapshot(arguments.catalogs or destination.parent, provenance or None)
    except GalleryProjectionError as error:
        raise SystemExit(str(error)) from None
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(_dump(snapshot), encoding="utf-8")


if __name__ == "__main__":
    main()
