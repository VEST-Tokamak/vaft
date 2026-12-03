## Equilibrium-aware phenomena: kink displacement and sawtooth

This layer sits between the reference diagrams and result plotting. The geometry comes from an
equilibrium (any `vaft.data.equilibrium.EquilibriumData`); the physical state is a prescribed, documented
model. The default equilibrium is the exact Solov'ev (Cerfon–Freidberg) equilibrium of
`vaft.process.equilibrium.solovev_example` with $A = 0$, where $q$ rises from about 0.8 to 3. Surfaces,
normals and the PEST angle $\theta^*$ come from `straight_field_line_map`, and $q(\rho)$ from
`calculate_q_profile_from_psi`, with $\rho = \sqrt{\psi_N}$. The mode phase uses $\theta^*$. The drawing
uses the real $(R, Z)$ surfaces.

```python
vaft.diagram.kink_mode(equilibrium=None, m=1, n=1, amplitude=0.06, radial_profile="internal")
vaft.diagram.kink_mode(m=2, n=1, radial_profile="global", harmonics={2: 1.0, 3: 0.3})
vaft.diagram.sawtooth(stage="precursor")   # "reconnection", "post_crash"
```

| | |
| --- | --- |
| ![1/1 internal]({{ '/assets/diagrams/kink_mode_1_1_internal.svg' | relative_url }}) | ![2/1 global]({{ '/assets/diagrams/kink_mode_2_1_global.svg' | relative_url }}) |

![precursor]({{ '/assets/diagrams/sawtooth_precursor.svg' | relative_url }})

| | |
| --- | --- |
| ![reconnection]({{ '/assets/diagrams/sawtooth_reconnection.svg' | relative_url }}) | ![post crash]({{ '/assets/diagrams/sawtooth_post_crash.svg' | relative_url }}) |

| Diagram | Model class | Concept |
| --- | --- | --- |
| `kink_mode` | synthetic parameterization | Each surface moves along its normal by $\xi_n = A\,a\,F(\rho)\,\mathrm{Re}\sum c_m e^{i(m\theta^* - n\phi)}$, with a named envelope. `internal` is a top hat inside $q = m/n$, `global` is $\rho^{m-1}$, and `edge` is $\rho^{4m}$. Under flux freezing this is `flux_perturbation_from_normal_displacement`, $\delta\psi = -\xi_n\lvert\nabla\psi\rvert$. It is not an eigenfunction. The cylindrical reference view is `internal_external_kink` |
| `sawtooth` | reduced model | `precursor`: the 1/1 internal kink inside $q = 1$, with nested topology kept. `reconnection`: a hot core of radius $\rho_1(1-f)$ pushed against an outer separatrix, with the X-point where they touch and the 1/1 island in the crescent between. `post_crash`: nested surfaces again, with the region inside the Kadomtsev mixing radius flattened at conserved $\int T\rho\,d\rho$ |

Two reduced Hamiltonian models extend the vocabulary of `magnetic_island` to several resonances, and to the
X-point.

```python
vaft.diagram.stochastic_layer(regime="touching")   # "isolated", "overlapping"; or overlap=, perturbations=
vaft.diagram.separatrix_lobes(perturbation=0.02, m=8, n=4)       # or separatrix_lobes(equilibrium, ...)
```

| | |
| --- | --- |
| ![isolated]({{ '/assets/diagrams/stochastic_layer_isolated.svg' | relative_url }}) | ![overlapping]({{ '/assets/diagrams/stochastic_layer_overlapping.svg' | relative_url }}) |

![touching]({{ '/assets/diagrams/stochastic_layer_touching.svg' | relative_url }})

![lobes]({{ '/assets/diagrams/separatrix_lobes.svg' | relative_url }})

| Diagram | Model class | Concept |
| --- | --- | --- |
| `stochastic_layer` | reduced Hamiltonian | A Poincaré section of $H = \int\iota\,d\psi_N - \sum_k\epsilon_k\cos(m_k\theta^* - n_k\phi)$ on the equilibrium's $q$ (default 3/2 and 2/1). Each resonance alone is the pendulum of `island_pendulum_hamiltonian`, width $4\sqrt{\epsilon/\lvert\iota'\rvert}$. The pair overlap $\sigma$ (`vaft.process.perturbation.chirikov`) is 0.5, 1 or 1.6. The inset shows where the section sits |
| `separatrix_lobes` | reduced Hamiltonian | A lower-single-null equilibrium (by default the single-null Solov'ev) plus a prescribed $\delta\psi \propto (r/r_X)^m\cos(m\vartheta - n\phi)$. The field-line map over $2\pi/n$ has a hyperbolic fixed point (Newton, multipliers $\lambda$ and $1/\lambda$). Its unstable and stable manifolds split from the unperturbed separatrix and cross each other, which makes lobes, and one strike point on the target becomes several |

In `stochastic_layer`, $x = \psi_N$ stands in for the toroidal-flux action, so $\epsilon$ is a model amplitude and area in the section is not flux. `separatrix_lobes` takes any lower-single-null `EquilibriumData`: the X-point must be a saddle of the flux on the boundary value, below the axis, and the window scales with the minor radius; a limited equilibrium is refused. Neither diagram is a GPEC, MARS or vacuum-field trace: those belong to result plotting.

The mixing radius comes from `vaft.formula.kadomtsev_mixing_radius`: the 1/1 helical flux
$\psi_* \propto \int r(1/q - 1)\,dr$ returns to its axis value there. It equals $\sqrt2\,r_1$ when
$1/q - 1$ is parabolic. Complete (Kadomtsev) reconnection is the $f \to 1$ limit, not a claim about every
crash.

### MARFE

`marfe` puts a prescribed radiation condensation on the edge of an equilibrium and shows the condition that
makes it.
- On the high-field side (`localization="hfs"`, the usual location) the band straddles the last closed
  surface. It is about 30° wide poloidally and 0.1$a$ deep, as Lipschultz (1987) reports.
- Next to the X-point (`"xpoint"`, Greenwald 2002 p. R35) the band is drawn on the closed side with the same
  sizes, which are borrowed, not measured there.
- Its $T_e$ is below about 10 eV (Greenwald p. R34), and it is toroidally symmetric: a ring.

The right panel is Drake's (1987) constant-pressure criterion in dimensionless form, computed from
`vaft.formula.sol.radiative_condensation_growth_rate`. For $k_\parallel > 0$ the boundary is
$k_\parallel^2\kappa_\parallel T/L = 2 - \partial\ln L/\partial\ln T$, so condensation does not need a
falling radiation curve. On the $k_\parallel = 0$ axis only the constant-density flute limit
(`radiative_thermal_instability_growth_rate`) applies, and it is unstable where $L$ falls with $T$.

The band is prescribed, not solved, and no cooling curve is built in. The Greenwald and Hugill limits are in
`vaft.formula.boundaries`, but MARFE onset is not tied to any density limit; separating global, edge,
sustainment and disruptive density limits is open (Open: #1068). The API names its sizes `poloidal_width_deg` and
`radial_fraction`; `localization` accepts only `"hfs"` and `"xpoint"`, so a freely `"prescribed"` location is not implemented.

```python
vaft.diagram.marfe(localization="hfs")      # or "xpoint"; poloidal_width_deg=30, radial_fraction=0.1
```

| | |
| --- | --- |
| ![marfe]({{ '/assets/diagrams/marfe.svg' | relative_url }}) | ![marfe x-point]({{ '/assets/diagrams/marfe_xpoint.svg' | relative_url }}) |



### Divertor heat-flux footprint

`divertor_heat_footprint` maps an Eich target profile onto a diverted equilibrium. The geometry comes from
the equilibrium itself: the X-point is the zero of $\nabla\psi$ next to the lowest boundary point, the
strike point is where the separatrix leg crosses a horizontal target, and the total flux expansion
$f_x = (\partial\psi/\partial R)_\mathrm{OMP} / (\partial\psi/\partial s)_\mathrm{target}$ is
evaluated on the flux, not assumed. The profile is `vaft.formula.sol.eich_target_heat_flux_profile` with
that $f_x$. $\lambda_q$ (at the outer midplane) and $S$ (at the target) are illustrative inputs: this is a
schematic, and measured IR profiles belong in `vaft.plot`. The SOL surfaces one, two and three $\lambda_q$
outside the separatrix at the midplane fan out to about $k\lambda_q f_x$ on the target. The equilibrium must be
lower single null, with an X-point on its boundary flux and legs that reach the target inside the limiter;
anything else is refused rather than drawn.

```python
vaft.diagram.divertor_heat_footprint(lambda_q=0.004, spreading=0.0015, target="outer")
```

![footprint]({{ '/assets/diagrams/divertor_heat_footprint.svg' | relative_url }})

### Divertor topology and upper/lower separatrix balance

Eight diagrams for the signed outboard-midplane separatrix separation
$dR_\mathrm{sep} = R_\mathrm{out}(\psi_{X,\mathrm{lower}}) - R_\mathrm{out}(\psi_{X,\mathrm{upper}})$, taken at the
magnetic-axis height (#2325). It is negative for a lower single null, zero for a balanced double null, and positive
for an upper single null, the DIII-D/EFIT convention. The formulas are `vaft.formula.separatrix_radial_separation`,
`xpoint_flux_imbalance` and `separatrix_separation_from_flux_imbalance`. In `vaft.formula.sol` they are
`separatrix_imbalance_to_heat_flux_width` and `secondary_separatrix_exponential_factor`.

All eight use one illustrative analytic flux map, $\psi = (R-1)^2 + Z^2 - Z^4/a^2 + sZ^3$ with $a = 0.65$ m (a flux-map parameter; the LCFS minor radius $a_\mathrm{min}$ that sets $\varepsilon_\mathrm{DN} = 0.005\,a_\mathrm{min}$ is about 0.33 m), inside an
octagonal vessel. The skew $s$ biases the two saddles: $s > 0$ gives a lower single null. It is not a VEST
reconstruction. The topology, each X-point's `role` (primary or secondary) and `branch`, and $dR_\mathrm{sep}$ with its
`quality` all come from `vaft.process.equilibrium.derive_boundary_representation`. The diagrams contour the flux and
draw that output; they do not look for saddles themselves.

Open field lines are traced by following their flux contour, which is the poloidal projection of an axisymmetric field
line, until it meets the wall. Wall edges at $|Z| \geq 0.45$ m are the divertor targets. This is axisymmetric balance.
The non-axisymmetric splitting in `separatrix_lobes` is a different effect.

```python
vaft.diagram.divertor_topology_classification()
vaft.diagram.secondary_separatrix_balance(bias=0.08)
vaft.diagram.sol_magnetic_connectivity(bias=0.15)
vaft.diagram.separatrix_balance_transport_scale(lambda_q=0.003, d_r_sep=(-0.001, -0.003, -0.009))
vaft.diagram.separatrix_balance_calculation(bias=0.01)
vaft.diagram.limited_plasma_topology()
vaft.diagram.lower_single_null_topology()
vaft.diagram.double_null_topology()
```

One topology at a time, each element named by an arrow:

![limited]({{ '/assets/diagrams/limited_plasma_topology.svg' | relative_url }})

![lower single null]({{ '/assets/diagrams/lower_single_null_topology.svg' | relative_url }})

![double null]({{ '/assets/diagrams/double_null_topology.svg' | relative_url }})

Comparisons across topologies, the transport scale and the procedure:

![topology classification]({{ '/assets/diagrams/divertor_topology_classification.svg' | relative_url }})

![secondary separatrix balance]({{ '/assets/diagrams/secondary_separatrix_balance.svg' | relative_url }})

![SOL connectivity]({{ '/assets/diagrams/sol_magnetic_connectivity.svg' | relative_url }})

![transport scale]({{ '/assets/diagrams/separatrix_balance_transport_scale.svg' | relative_url }})

![calculation]({{ '/assets/diagrams/separatrix_balance_calculation.svg' | relative_url }})

| Diagram | Kind | Concept |
| --- | --- | --- |
| `divertor_topology_classification` | concept | LIMITED, LSN, near-DN, balanced DN and USN, each captioned with the process's topology and $dR_\mathrm{sep}$. Active X-points are dark, inactive ones grey; the secondary separatrix is dashed. The limited plasma rests on an inboard limiter tip with two external nulls, so its $dR_\mathrm{sep}$ is geometric only and not a diverted balance sample. Diverted panels are classified by the signed $dR_\mathrm{sep}$ against $\varepsilon_\mathrm{DN} = 0.005\,a_\mathrm{min}$, printed under each: near-DN ($-3.0$ mm, $\varepsilon_\mathrm{DN} = 1.6$ mm) is therefore LSN. Two X-points alone do not make a double null |
| `secondary_separatrix_balance` | concept | Lower-biased, balanced and upper-biased cases in three views: R-Z with the reference line $Z = Z_\mathrm{axis}$; flux, with $\psi_N$ of both X-points and $\Delta\psi_X = \psi_L - \psi_U$; and $\psi_N(R)$ on the outboard midplane with $R_L$, $R_U$ and $dR_\mathrm{sep} = R_L - R_U$. Under (c) the rule that classified it: $|dR_\mathrm{sep}| \le \varepsilon_\mathrm{DN} = 0.005\,a_\mathrm{min}$ is DN, below $-\varepsilon_\mathrm{DN}$ LSN, above $+\varepsilon_\mathrm{DN}$ USN |
| `sol_magnetic_connectivity` | concept | Shaded regions (`region_fills`: core, primary SOL, common SOL, private flux), named by arrows, and field lines traced to the wall and coloured by the targets they reach. The primary SOL, between the two separatrices, has both ends on the primary divertor. The common SOL, outside the secondary separatrix, links lower and upper outer targets on the outboard side and lower and upper inner targets on the inboard side. The private flux regions lie beyond each X-point. In a balanced DN the primary SOL has zero width, so inboard and outboard SOL are disconnected |
| `separatrix_balance_transport_scale` | concept | The model profile $q_\parallel(x)/q_0 = e^{-x/\lambda_q}$ outside the primary separatrix, the secondary separatrix at $x = \lvert dR_\mathrm{sep}\rvert$, and $\chi = dR_\mathrm{sep}/\lambda_q$ on a signed axis. A formula box gives $\chi$ and $q(\lvert dR_\mathrm{sep}\rvert)/q_0 = e^{-\lvert\chi\rvert}$ from the formulas' own catalog entries; in this model $e^{-\lvert\chi\rvert}$ is also the common SOL's share of the upstream heat flux. Magnetic balance (geometry) is not power balance (transport): drifts, the inner/outer asymmetry, recycling, detachment and $\lambda_q$ itself move the split, so $e^{-\lvert\chi\rvert}$ is not the power fraction to the secondary divertor. The builder's docstring gives the full reading. Illustrative only |
| `separatrix_balance_calculation` | procedure | Flux map, critical points ($\det H_\psi < 0$), midplane crossings $R_L$ and $R_U$, the signed $dR_\mathrm{sep}$ with its grid uncertainty $\pm\delta_R$, then the classification: $|dR_\mathrm{sep}| \le \varepsilon_\mathrm{DN} = 0.005\,a_\mathrm{min}$ is DN, below LSN, above USN (the shaded band). $\delta_R$ never decides the class; when it exceeds $\varepsilon_\mathrm{DN}$ the result is flagged `topology_unresolved_on_grid`. Each box carries a small picture computed from a near-DN case; as a concept figure it states the rules, not the case's numbers. Four outcome boxes, the four classes LSN, DN, USN and LIMITED, each a small panel of a real case with the rule that selects it and what $dR_\mathrm{sep}$ means there: a diverted balance for LSN, DN and USN (a DN keeps its sign), geometric only for LIMITED. A missing X-point or axis gives `None` with a reason, never zero |
| `limited_plasma_topology` | concept | One limited plasma: the LCFS through the inboard limiter tip, the two external nulls and their separatrices outside it, the limiter SOL, and $R_L$, $R_U$ kept as geometric only |
| `lower_single_null_topology` | concept | One LSN: the active lower and inactive upper X-point, the LCFS as the closed part of the primary separatrix, the secondary separatrix, the primary SOL (lower divertor only), the common SOL, both private-flux regions, the strike points, and $dR_\mathrm{sep} < 0$ |
| `double_null_topology` | concept | One balanced DN: both X-points active, one LCFS through both, $R_L = R_U$, no primary SOL, the outboard and inboard SOL disconnected, two private-flux regions and four strike points |

The magnetic-balance references are Petrie et al. (DIII-D, 1999–2003) and Brunner et al., Nucl. Fusion 58 (2018) 076010
(Alcator C-Mod power sharing). `vaft.diagram.divertor_heat_footprint` covers the target heat flux of a single null.

