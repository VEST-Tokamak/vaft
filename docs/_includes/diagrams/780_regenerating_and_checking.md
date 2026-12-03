## Regenerating and checking

```bash
python -m vaft.diagram.build            # re-render diagrams whose TikZ source changed
python -m vaft.diagram.build --check    # verify the committed assets; needs no TeX
python -m vaft.diagram.build --index    # regenerate vaft/diagram/_index.py after editing a module's EXPORTS
```

A new diagram is registered in its own family module -- its name in `EXPORTS`, its committed SVGs in
`CANONICAL_ASSETS` -- and `--index` regenerates the sorted index `vaft.diagram` resolves names from;
`--check` also fails while that index is stale. `CONTRIBUTING.md` has the full recipe.

Each SVG carries its own build record: one comment line after the XML declaration holding the call,
the SHA-256 of the generated TikZ document it was rendered from, and the SHA-256 of the SVG without
that line. Because the record lives in the diagram's own file, two pull requests that change different
diagrams share no generated file and do not conflict. `--check` rebuilds the TikZ in pure
Python and fails in five cases: an asset is stale, an asset was edited by hand, an asset is missing,
an asset has no record, or an asset is orphaned. CI runs it on every pull request. Freshness is judged on the source
and not on SVG bytes, because two `dvisvgm` releases write different but equally correct SVG for the
same picture. Rendering needs `latex` and `dvisvgm`, which TeX Live and MacTeX provide. The generated
`.tex`, PDF, PNG and LaTeX by-products are never committed.
