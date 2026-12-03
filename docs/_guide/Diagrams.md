---
title: Scientific diagrams
author: VEST team
date: 2026-09-17 09:00
category: guide
layout: post
permalink: /reference/diagrams/
guide:
  architecture: Explanatory schematics drawn from vaft.formula physics and rendered to self-contained SVG.
  prerequisites: Nothing to build a diagram or read its TikZ source; latex and dvisvgm to render a new SVG.
  expected: One physical model drawn consistently in every projection, and committed SVG assets whose freshness CI checks.
related:
  api: [diagram, formula, plot]
---

`vaft.diagram` draws **concepts**: topology, coordinate systems, workflows. It does not draw data, with
one deliberate exception: `electron_density_semantics` carries a measured sample through
`vaft.process` and the `vaft.plot` view models to show how its representations differ (below). The three layers split the work:

| Layer | Owns | Example |
| --- | --- | --- |
| `vaft.formula` | the physics: every equation a diagram depends on | `helical_phase`, `island_pendulum_hamiltonian` |
| `vaft.diagram` | explanatory geometry: sampling, projection, camera, labels | `magnetic_island(projection="3d")` |
| `vaft.plot` | data and numerical results from an ODS | `equilibrium_2d_profiles` |

A diagram never restates an equation. It calls the formula function, so the picture and the
[formula reference]({{ site.baseurl }}/reference/formula/) cannot drift apart.

This page explains the diagrams family by family. The complete list -- every builder, every committed
SVG and the exact call that draws it -- is the generated
[diagram gallery]({{ site.baseurl }}/reference/diagram/).

{% comment %}
The sections live in docs/_includes/diagrams/, one file per section, ordered by their
numeric prefix. vaft.diagram.docs_catalog lists them as guide_sections in
_data/diagram_catalog.yml, so a new section is a new file and edits nothing here.
{% endcomment %}
{% for section in site.data.diagram_catalog.guide_sections %}
{% assign fragment = "diagrams/" | append: section %}
{% include {{ fragment }} %}
{% endfor %}
