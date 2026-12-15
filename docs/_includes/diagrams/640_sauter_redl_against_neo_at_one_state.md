### Sauter / Redl against NEO at one state

One shared source state, two independently prepared input paths, and an end-to-end comparison against NEO as the numerical reference -- not as ground truth. The bootstrap current is compared in one definition, <J.B>/B0 with the vacuum B0 and its sign, on one grid; a plasma mismatch is refused, while differences in grid construction, trapped fraction and collisionality between the two input paths remain part of the gap.

![Sauter / Redl against NEO at one state]({{ '/assets/diagrams/neoclassical_model_comparison.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Shared source state | reconstructed | $T_s,\ n_s,\ Z_{\mathrm{eff}},\ \mathrm{impurity},\ \psi,\ q\ (\mathrm{one\ time\ slice})$ |  | `{core_profiles.profiles_1d[:], equilibrium.time_slice[:]}` |
| Analytic-model inputs (VAFT) | derived | $\rho_{\mathrm{tor},N}\ \mathrm{from\ the\ equilibrium};\ f_t\ \mathrm{from\ the\ equilibrium}, \nu^*\ (\mathrm{Sauter\ definition});\ Z_{\mathrm{eff}},\ n_i/n_e$ | `vaft.omas.neoclassical.compute_bootstrap_current` |  |
| NEO inputs (GACODE conversion) | code input | $\mathrm{input.gacode\ grid\ and\ geometry};\ f_t,\ \nu\ \mathrm{as\ NEO\ forms\ them}, \mathrm{species\ list}\ (Z_{\mathrm{eff}}\ \mathrm{from\ it})$ | `vaft.code.gacode.neo.inputs.prepare_neo_case` |  |
| Sauter closure | derived |  | `vaft.validation.neoclassical.bootstrap_models` |  |
| Redl closure | derived | $j_{\mathrm{bs}}\ \mathrm{with\ Redl's\ refitted}\ L_{31}, L_{32}, \alpha$ | `vaft.validation.neoclassical.bootstrap_models` |  |
| NEO transport solve | solver / model | $j_{\mathrm{bs}},\ \Gamma_s,\ Q_s, \mathbf{optional}\ \mathrm{external\ code}$ | `vaft.code.gacode.neo.runner.run_neo_case` |  |
| NEO conductivity solve | solver / model | $\sigma_\parallel = j_\parallel / E_\parallel, E_\parallel = 1,\ \mathrm{all\ gradients\ off}$ | `vaft.code.gacode.neo.runner.run_neo_conductivity_case` |  |
| NEO into the IMAS definition | standardized IMAS | $\langle J\cdot B\rangle/B_{\mathrm{unit}} \to \langle J\cdot B\rangle/B_0, \mathrm{signed}\ B_{\mathrm{unit}}\ (\mathrm{GACODE\ COCOS\ 2})$ | `vaft.machine_mapping.neoclassical.core_profiles_from_neo` | `core_profiles.profiles_1d[:].{j_bootstrap, conductivity_parallel}` |
| Comparison basis | model choice / convention (enters Model agreement) | $j_{\mathrm{bs}} = \langle J\cdot B\rangle/B_0,\ \mathrm{vacuum}\ B_0,\ \mathrm{signed}, \mathrm{same}\ \rho_{\mathrm{tor},N}\ \mathrm{grid};\ Z_{\mathrm{eff}},\ n_i/n_e\ \mathrm{must\ match}$ |  |  |
| Model agreement | derived | $\mathrm{reference = NEO\ (numerical,\ not\ ground\ truth)}, \mathrm{integrated,\ RMS/peak,\ peak\ differences}$ | `vaft.validation.neoclassical.model_comparison` |  |

References:

1. O. Sauter, C. Angioni and Y. R. Lin-Liu, Phys. Plasmas 6 (1999) 2834; 9 (2002) 5140 (erratum)
2. A. Redl et al., Phys. Plasmas 28 (2021) 022502
3. E. A. Belli and J. Candy, Plasma Phys. Control. Fusion 50 (2008) 095010
4. E. A. Belli and J. Candy, Plasma Phys. Control. Fusion 54 (2012) 015015

Follow-up TODOs (implementation or IMAS mapping):

- End-to-end, not like-for-like: the two input paths differ in grid construction, trapped fraction and collisionality definition, so part of any gap is the input path. The like-for-like check against NEO's own Sauter/Redl columns (agreement to 1e-7) is a test, not a product.
- A stored NEO profile on a different rho_tor_norm grid is refused, not interpolated; a run whose Z_eff or n_i/n_e differs is refused when the solver's values are passed.
- Without NEO there is no reference and no comparison; the closed-form results are not written to IMAS.

