"""Discovery projection of the Plot and Diagram catalogs (#2486)."""

import copy

import pytest

from vaft._gallery_projection import (
    PREVIEW_REASONS,
    GalleryProjectionError,
    diagram_items,
    gallery_snapshot,
    main,
    plot_items,
)


@pytest.fixture(scope="module")
def catalogs(tmp_path_factory):
    from vaft.diagram.docs_catalog import (
        export_documentation_snapshot as diagram_export,
    )
    from vaft.plot.docs_catalog import export_documentation_snapshot as plot_export

    directory = tmp_path_factory.mktemp("data")
    plot_export(directory / "plot_catalog.yml")
    diagram_export(directory / "diagram_catalog.yml")
    return directory


@pytest.fixture(scope="module")
def loaded(catalogs):
    import yaml

    return {kind: yaml.safe_load((catalogs / f"{kind}_catalog.yml").read_text(encoding="utf-8"))
            for kind in ("plot", "diagram")}


def test_one_row_per_canonical_object(loaded):
    plots = plot_items(loaded["plot"])["items"]
    assert [item["id"] for item in plots] == [p["name"] for p in loaded["plot"]["plots"]]
    entry_points = {e["name"] for e in loaded["plot"]["entry_points"]}
    assert not entry_points & {item["id"] for item in plots}
    diagrams = diagram_items(loaded["diagram"])["items"]
    assert [item["id"] for item in diagrams] == [b["name"] for b in loaded["diagram"]["builders"]]


def test_preview_status_is_preserved_never_invented(loaded):
    by_name = {p["name"]: p for p in loaded["plot"]["plots"]}
    for item in plot_items(loaded["plot"])["items"]:
        thumbnail = by_name[item["id"]]["thumbnail"]
        assert item["preview"]["status"] == thumbnail["status"]
        assert ("src" in item["preview"]) == (thumbnail["status"] == "rendered")
        assert item["preview"]["reason"] == PREVIEW_REASONS[thumbnail["status"]]
        assert ("stale" in item["facets"]["preview"]) == bool(thumbnail.get("stale"))


def test_facet_values_cover_items_and_are_deterministic(loaded):
    first, second = plot_items(loaded["plot"]), plot_items(copy.deepcopy(loaded["plot"]))
    assert first == second
    for facet in first["facets"]:
        offered = {v["value"] for v in facet["values"]}
        used = {v for item in first["items"] for v in item["facets"].get(facet["key"], [])}
        assert offered == used


def test_diagram_capability_comes_from_declarations_only(loaded):
    catalog = copy.deepcopy(loaded["diagram"])
    for builder in catalog["builders"]:
        builder.pop("interactions", None)
    items = {i["id"]: i for i in diagram_items(catalog)["items"]}
    animated = {b["name"] for b in catalog["builders"] if b.get("animations")}
    assert {i for i, item in items.items() if "animated" in item["facets"]["capability"]} == animated
    assert not any("state_selection" in item["facets"]["capability"] for item in items.values())
    target = next(b for b in catalog["builders"] if b["name"] in animated)
    target["interactions"] = [{"mode": "state_selection"}]
    items = {i["id"]: i for i in diagram_items(catalog)["items"]}
    assert "state_selection" in items[target["name"]]["facets"]["capability"]


def test_unknown_subject_or_status_fails(loaded):
    catalog = copy.deepcopy(loaded["plot"])
    catalog["plots"][0]["thumbnail"]["status"] = "guessed"
    with pytest.raises(GalleryProjectionError, match="thumbnail status"):
        plot_items(catalog)
    catalog = copy.deepcopy(loaded["plot"])
    catalog["plots"][0]["subject"] = "nonexistent"
    with pytest.raises(GalleryProjectionError, match="unknown subject"):
        plot_items(catalog)


def test_snapshot_records_its_sources_and_cli_writes_it(catalogs, tmp_path):
    snapshot = gallery_snapshot(catalogs, {"commit": "abc"})
    assert snapshot["provenance"] == {"commit": "abc"}
    assert {s["path"].rsplit("/", 1)[-1] for s in snapshot["source"]} == {
        "_gallery_projection.py", "plot_catalog.yml", "diagram_catalog.yml"}
    output = tmp_path / "gallery_projection.yml"
    main(["--output", str(output), "--catalogs", str(catalogs)])
    assert output.read_text(encoding="utf-8").startswith("schema_version: 1")


def test_missing_catalogs_are_an_error(tmp_path):
    with pytest.raises(GalleryProjectionError, match="generate the catalogs first"):
        gallery_snapshot(tmp_path)
