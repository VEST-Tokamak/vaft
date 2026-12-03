## Collision processes

A classification of the interactions in a fusion plasma, built from the concept-diagram primitives.
Coulomb collisions between charged particles relax the distribution. Atomic processes change charge
states and bound electrons. Nuclear reactions change nuclei.

```python
vaft.diagram.collision_processes()
```

![collision processes]({{ '/assets/diagrams/collision_processes.svg' | relative_url }})

The diagram contains no numbers except the D–T alpha energy, which is `vaft.formula.constants.E_ALPHA`. Collision frequencies, the
Coulomb logarithm and collisionality regimes are left to the formula-backed diagrams of
[Neoclassical and NTV collisionality regimes](#neoclassical-and-ntv-collisionality-regimes).

