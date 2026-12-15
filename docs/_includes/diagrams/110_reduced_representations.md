## Reduced representations

How formulas compress plasma information, from fields to profiles to scalars and from dimensional to
dimensionless quantities, is classified on
[Reduced representations]({{ '/reference/reduced-representations/' | relative_url }}). The figures
are built from the formulas' `Reduction` docstring sections and the relation metadata in
`vaft.formula._taxonomy`.

```python
vaft.diagram.reduced_representation_hierarchy()
vaft.diagram.reduced_representation_hierarchy_compact()
vaft.diagram.reduction_graph(family="current_q")   # "pressure_energy", "kinetic_profiles", "dimensionless_similarity"
```

| Diagram | Concept |
| --- | --- |
| `reduced_representation_hierarchy` | Spatial reduction (field, profile, scalar) down, dimensionless normalisation across, so a dimensionless quantity can still be a profile. Each cell counts the catalogued formulas that land there |
| `reduced_representation_hierarchy_compact` | The same axes and arrows with only the example symbols in each box, without the counts, at reduced box height and spacing, for slides and overview pages |
| `reduction_graph` | One family as a layered graph of quantities. A solid edge is a formula, and its catalogued reduction kind is shown as *via*. A dashed edge is a step VAFT performs elsewhere |

