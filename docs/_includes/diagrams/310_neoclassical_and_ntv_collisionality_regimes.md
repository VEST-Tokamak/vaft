## Neoclassical and NTV collisionality regimes

Two different regime families that share the word "collisionality". Axisymmetric neoclassical transport
orders the collision frequency against the transit and bounce frequencies. Neoclassical toroidal
viscosity (NTV) in broken symmetry orders it against the bounce-averaged precession
$\omega_d = \omega_E + \omega_B$:

```text
Coulomb collisions -> transit / bounce motion -> nu_hat = qR nu/v -> banana / plateau / Pfirsch-Schlueter
3-D delta B + precession omega_d -> 1/nu / nu-sqrt(nu) / superbanana-plateau / nu -> NTV torque
```

The axis of the first diagram is $\hat\nu = qR_0\nu/v$ (`collisions_per_transit`), not a $\nu_*$. VAFT's
several $\nu_*$ conventions share the symbol but not the value. The boundaries
$\hat\nu = \epsilon^{3/2}$ and $1$ come from `neoclassical_regime_boundaries`. The orbit scales behind
them are `transit_frequency`, `deeply_trapped_bounce_frequency`,
`trapped_particle_effective_collision_frequency` and `banana_width` in `vaft.formula.neoclassical`.

`vaft.formula.ntv` holds the exact, convention-bearing relations:
- `ntv_precession_frequency`, whose zero is the superbanana-plateau resonance. $\omega_E$ is the
  $E\times B$ frequency `omega_exb`, never the toroidal rotation, and both $\omega_E$ and $\omega_B$ are measured along the plasma current;
- `nonambipolar_torque_density`, the torque on the plasma: the $\mathbf J\times\mathbf B$ of the return current that cancels the non-ambipolar flux. Ion loss in a co-current plasma drives counter-current rotation.

The size of the flux needs a drift-kinetic code (`vaft.code`), and Shaing's connected formula is not
implemented, so the NTV regime diagram shows slopes only.

```python
vaft.diagram.neoclassical_collisionality(epsilon=0.1)
vaft.diagram.ntv_collisionality()
vaft.diagram.ntv_precession_regimes(omega_magnetic=1.0)
```

| | |
| --- | --- |
| ![lifecycle]({{ '/assets/diagrams/nbi_particle_lifecycle.svg' | relative_url }}) | ![attenuation]({{ '/assets/diagrams/nbi_neutral_attenuation.svg' | relative_url }}) |

| Diagram | Concept |
| --- | --- |
| `nbi_particle_lifecycle` | Injection, ionisation, fast-ion birth, confinement, slowing down, heating and drive, then thermalisation. Each loss branches at its own stage: shine-through while neutral, prompt orbit loss after ionisation, delayed loss after confinement |
| `nbi_neutral_attenuation` | Survival $e^{-\tau}$ and birth density $\alpha S$ along a path through a parabolic plasma (an illustrative $\alpha$). Births are drawn at equal probability steps, and the shine-through is marked at the exit |

| ![O mode]({{ '/assets/diagrams/o_mode_cutoff.svg' | relative_url }}) | ![X mode]({{ '/assets/diagrams/x_mode_dispersion.svg' | relative_url }}) |
| ![CMA]({{ '/assets/diagrams/cma_diagram.svg' | relative_url }}) | ![profile]({{ '/assets/diagrams/profile_propagation.svg' | relative_url }}) |
| ![omega-k]({{ '/assets/diagrams/wave_dispersion_omega_k.svg' | relative_url }}) | ![omega-k oblique]({{ '/assets/diagrams/wave_dispersion_omega_k_oblique.svg' | relative_url }}) |
| ![n2-X]({{ '/assets/diagrams/refractive_index_vs_X.svg' | relative_url }}) | ![n2-Y]({{ '/assets/diagrams/refractive_index_vs_Y.svg' | relative_url }}) |
| ![n2-X oblique]({{ '/assets/diagrams/refractive_index_vs_X_oblique.svg' | relative_url }}) | ![n2-Y oblique]({{ '/assets/diagrams/refractive_index_vs_Y_oblique.svg' | relative_url }}) |
| ![profile oblique]({{ '/assets/diagrams/profile_propagation_oblique.svg' | relative_url }}) | |

| Diagram | Concept |
| --- | --- |
| `o_mode_cutoff` | Evanescent below $\omega_{pe}$, propagating above; the cutoff $P = 0$ does not depend on $B$ |
| `x_mode_dispersion` | Evanescent below $\omega_L$, propagating to the upper-hybrid pole, evanescent to $\omega_R$, then propagating. Poles are masked |
| `cma_diagram` | Cutoffs (solid) and resonances (dashed) of a cold electron plasma in the CMA plane |
| `profile_propagation` | $n_O^2$ and $n_X^2$ along $R$, with strips where each mode propagates (`propagation_regime`), for an example tokamak (not a device) at the on-axis electron cyclotron frequency: O cutoffs, L and R cutoffs, the upper-hybrid layer behind the R cutoff, and the ECR. With `theta`, both oblique roots and the $A = 0$ layers |
| `wave_dispersion_omega_k` | Each branch in the $\omega$-$k$ plane ($k = n\omega/c$ where $n^2 > 0$): it starts at $k = 0$ on its cutoff ($P$, $R$ or $L = 0$) -- the oblique whistler leaves the origin instead -- runs to $k \to \infty$ at a resonance, and approaches the light line at high frequency |
| `refractive_index_vs_X` | $n^2$ against $X$ at fixed $Y$: cutoffs at $X = 1 - Y$ ($R$), $1$ ($P$), $1 + Y$ ($L$), the upper hybrid at $X = 1 - Y^2$, all located by bracketing |
| `refractive_index_vs_Y` | $n^2$ against $Y$ at fixed $X$: at $\theta = \pi/2$ the O branch does not depend on $Y$; the other has the $R$ cutoff at $Y = 1 - X$, the upper hybrid at $\sqrt{1 - X}$, and $Y = 1$ is the cyclotron layer |

| ![neoclassical]({{ '/assets/diagrams/neoclassical_collisionality.svg' | relative_url }}) | ![ntv]({{ '/assets/diagrams/ntv_collisionality.svg' | relative_url }}) |
| ![precession]({{ '/assets/diagrams/ntv_precession_regimes.svg' | relative_url }}) | |

| Diagram | Concept |
| --- | --- |
| `neoclassical_collisionality` | $D/D_\mathrm{plateau}$ against $\hat\nu$: asymptotes $\hat\nu/\epsilon^{3/2}$, 1 and $\hat\nu$ meeting at the formula's boundaries. Orderings, not phase boundaries |
| `ntv_collisionality` | Non-resonant ($1/\nu$, then $\nu$--$\sqrt\nu$) and resonant ($1/\nu$, superbanana plateau, superbanana $\nu$) branches, with Shaing's exponents. Schematic breakpoints |
| `ntv_precession_regimes` | $\nu_\mathrm{eff}$ against $\omega_E/\omega_B$: the resonance $\omega_d = 0$ and the ordering $\nu_\mathrm{eff} = |\omega_d|$ from `ntv_precession_frequency`. A schematic resonant band holds the superbanana plateau and $\nu$ regimes |

