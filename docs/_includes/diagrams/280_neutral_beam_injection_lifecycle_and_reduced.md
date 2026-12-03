## Neutral beam injection: lifecycle and reduced attenuation

A small, machine-independent NBI layer. It is not NUBEAM, ASCOT5 or BEAMS3D, and it never replaces
`vaft.code.nubeam`.
- **Formulas** (`vaft.formula.nbi`): `beam_particle_rate_from_power_energy` (per energy component, in eV),
  `neutral_beam_optical_depth`, `neutral_survival_fraction_from_optical_depth`,
  `beam_birth_probability_density` (a density along the path, not a volumetric deposition),
  `shine_through_fraction`, and `injected_toroidal_angular_momentum_rate`. The last is the ideal rate
  carried in, not the torque on the plasma.
- **Process** (`vaft.process.nbi.neutral_beam_attenuation_along_path`): composes these along a prescribed
  1-D path and adds the particle and power bookkeeping. Births are counted per path cell as
  $S_i - S_{i+1}$, so $\sum_i + f_\mathrm{shine} = 1$ and $P_\mathrm{birth} + P_\mathrm{shine} =
  P_\mathrm{injected}$ hold exactly on any grid. The "power birth profile" is where neutrals become
  fast ions, not where the plasma is heated. The process module's docstring tabulates what this layer
  answers and what needs a full solver. Not yet available: a VEST NBI description in the `nbi` IDS
  (Open: #265), a complete NUBEAM → IMAS mapping (Open: #592), and a canonical scale layer (Open: #1064).

The attenuation coefficient $\alpha = \sum_j n_j\sigma_j$ is always an input; no beam-stopping data are
built in. Orbits, trapped and passing fast ions, and $P_\phi$ are the particle-motion diagrams', and are
not redrawn here.

```python
vaft.diagram.nbi_particle_lifecycle()      # shine-through / prompt loss / delayed loss kept apart
vaft.diagram.nbi_neutral_attenuation()     # S(s), b(s), births and f_shine from vaft.formula.nbi
```

