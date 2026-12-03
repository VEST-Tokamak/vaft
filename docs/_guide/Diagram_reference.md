---
title: Diagram gallery
author: VEST team
date: 2026-09-27 10:05
category: guide
layout: post
permalink: /reference/diagram/
guide:
  architecture: Generated gallery of every canonical vaft.diagram builder and its committed, TikZ-derived SVG assets.
  prerequisites: None to browse; latex and dvisvgm to render a diagram yourself.
  expected: What each diagram looks like, the exact call that draws it, and which vaft.formula functions it is computed from.
related:
  api: [diagram, formula]
---
{%- assign catalog = site.data.diagram_catalog -%}
{%- comment -%}Source links are pinned to the commit the catalog was generated from, never to a branch, so a link shows the code the entry was generated from.{%- endcomment -%}{%- assign source_ref = catalog.provenance.commit | default: "" -%}

<p class="ref-intro">Generated from <code>vaft.diagram.build.CANONICAL</code> and
the build record in each committed SVG by <code>python -m vaft.diagram.docs_catalog</code>:
<strong>{{ catalog.builders.size }}</strong> builders, <strong>{{ catalog.assets.size }}</strong> committed SVGs.
Nothing on this page is written by hand.</p>

Each picture is the committed SVG rendered from the builder's TikZ source; the caption is the exact
call that produced it, so `vaft.diagram.<call>.save("x.svg")` reproduces it. What the diagrams mean,
and the conventions they share, is explained on [Scientific diagrams]({{ site.baseurl }}/reference/diagrams/).
`python -m vaft.diagram.build --check` verifies that every SVG here still matches its source.

## Gallery

Search by builder name, family or the formula a diagram draws on, and narrow by family or by
representation (static, animated replay, interactive state selection). Each card opens the lead
SVG at full size; all variants, their exact calls and the source are in the full entries below,
grouped by family.

{% include reference/gallery.html kind="diagram" noun="diagrams" hint="name, family or formula" %}

{% for family in catalog.families %}
## {{ family.title }} {#family-{{ family.name }}}

<p class="ref-note">Module <code>{{ family.module }}</code></p>

<div class="ref-entries" markdown="block">
{% for name in family.builders %}{% assign b = catalog.builders | where: "name", name | first %}
{% include reference/diagram-entry.html b=b ref=source_ref %}
{% endfor %}
</div>
{% endfor %}
