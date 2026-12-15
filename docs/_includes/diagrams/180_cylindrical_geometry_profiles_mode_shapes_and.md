## Cylindrical geometry: profiles, mode shapes and matching

The screw-pinch picture between the torus and the slab. The profile is Wesson's peaked current
$j \propto (1 - x^2)^\nu$, given by `peaked_current_safety_factor` together with
`cylindrical_poloidal_field` (Ampère). The screw-pinch field line is
`field_line_geometry("cylindrical")`, and the cylinder-versus-torus harmonic contrast is
`poloidal_harmonic_coupling`.

```python
vaft.diagram.current_to_q_profile(nu=1.0, q_a=3.5)
vaft.diagram.cylindrical_rational_surfaces(n=1)
vaft.diagram.cylindrical_mode_morphology()
vaft.diagram.internal_external_kink()
vaft.diagram.plasma_vacuum_wall(m=2)
vaft.diagram.cylindrical_tearing_outer(m=2, n=1)
```

![profiles]({{ '/assets/diagrams/current_to_q_profile.svg' | relative_url }})

| | |
| --- | --- |
| ![rational surfaces]({{ '/assets/diagrams/cylindrical_rational_surfaces.svg' | relative_url }}) | ![mode shapes]({{ '/assets/diagrams/cylindrical_mode_morphology.svg' | relative_url }}) |
| ![kinks]({{ '/assets/diagrams/internal_external_kink.svg' | relative_url }}) | ![wall]({{ '/assets/diagrams/plasma_vacuum_wall.svg' | relative_url }}) |

![tearing outer]({{ '/assets/diagrams/cylindrical_tearing_outer.svg' | relative_url }})

| Diagram | Concept |
| --- | --- |
| `current_to_q_profile` | $j \to B_\theta \to q$. More peaked current means lower $q_0 = q_a/(\nu+1)$ and stronger shear |
| `cylindrical_rational_surfaces` | For one $n$, one surface $q(r_s) = m/n$ for each $m$ between $q_0$ and $q_a$ |
| `cylindrical_mode_morphology` | $m = 0$ sausage, $m = 1$ kink (a rigid shift), $m = 2, 3$ helical distortions |
| `internal_external_kink` | The $m = 1$ internal kink lives inside $q = 1$. An external kink reaches the boundary. Kruskal–Shafranov is a heuristic |
| `plasma_vacuum_wall` | One harmonic matched across plasma, vacuum ($Ar^m + Br^{-m}$) and an ideal wall |
| `cylindrical_tearing_outer` | The outer solutions at $r_s$ and their $\Delta'$, for the outer, ideal problem. The inner layer at $r_s$ is `slab_parity` |

From the cylinder to the slab: `mode_number_mapping` expands $k_\parallel(r)$ about $r_s$ into the local
slab of `local_slab_from_cylinder`, and `resonant_layer_matching` couples several such layers.
The screw-pinch field line itself is `field_line_geometry("cylindrical")`, and the cylinder-vs-torus harmonic
picture (independent $m$ vs toroidally coupled $m, m\pm1$) is `poloidal_harmonic_coupling`.

