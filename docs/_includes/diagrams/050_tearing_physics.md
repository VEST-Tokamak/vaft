## Tearing physics

The ideas upstream of an island, **one concept per diagram**, so each can be used on its own in a
page, notebook or slide. None takes an equilibrium, shot or solver output: the curves are schematic.

```python
vaft.diagram.rational_surface(m=2, n=1)
vaft.diagram.delta_prime(sign="positive")   # "positive", "zero" or "negative"
vaft.diagram.tearing_layer_matching()
```

| | | |
| --- | --- | --- |
| ![rational surface]({{ '/assets/diagrams/rational_surface.svg' | relative_url }}) | ![Delta prime]({{ '/assets/diagrams/delta_prime.svg' | relative_url }}) | ![layer matching]({{ '/assets/diagrams/tearing_layer_matching.svg' | relative_url }}) |

| Diagram | Question | What is schematic |
| --- | --- | --- |
| `rational_surface` | Where does a perturbation resonate with the field-line pitch, $q(r_s) = m/n$? | The monotonic $q(r)$; it is not an equilibrium profile |
| `delta_prime` | What does the tearing stability index measure? | The outer solutions: quadratics that vanish on the axis and at the edge. Their slopes at $r_s$ go through `vaft.formula.delta_prime_from_outer_derivatives`, and only the sign of $\Delta'$ is meaningful |
| `tearing_layer_matching` | Why are the ideal outer regions and the non-ideal inner layer solved separately? | The layer width and the layer solution, which only joins the outer solutions in value and slope |

The index drawn here is the definition, not a stability result: no outer equation is solved. Solver
values of $\Delta'$ (RDCON, STRIDE) belong to `vaft.plot`, and they are not the RDCON $D_R$ or the
Modified Rutherford terms. The object these lead to is `magnetic_island`.

