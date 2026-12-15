### Resistively equivalent effective charge

One scalar Zeff over a time window: the effective charge a chosen parallel-conductivity model needs to reproduce the plasma resistance observed through Romero's balance. It is a model-inferred, resistively equivalent value, not a measured or radially resolved Zeff(rho).

![Resistively equivalent effective charge]({{ '/assets/diagrams/resistive_zeff_inference.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Electron profiles | measured | $T_e(\rho),\ n_e(\rho)$ |  | `core_profiles.profiles_1d[:].electrons.{temperature, density}` |
| Flux-surface geometry | reconstructed | $\langle J\!\cdot\!B\rangle,\ \langle B^2\rangle,\ V(\psi),\ f_t$ |  | `equilibrium.time_slice[:].profiles_1d.{gm5, volume, f, trapped_fraction}` |
| Observed resistive voltage | inferred | $V_R^{\mathrm{obs}}(t),\ R_p^{\mathrm{obs}}(t)\ \ (\mathrm{Romero\ balance})$ | `vaft.process.resistive_zeff.observed_resistance` |  |
| Conductivity model | model choice / convention (enters Parallel conductivity) | $\mathrm{spitzer\_nrl \mid sauter\_spitzer \mid sauter \mid redl}$ |  |  |
| Coulomb logarithm prescription | model choice / convention (enters Parallel conductivity) | $\ln\Lambda\ \mathrm{fixed\ or\ Sauter}$ |  |  |
| Parallel conductivity | derived | $\sigma_\parallel(\rho; Z)$ | `vaft.process.resistive_zeff.parallel_conductivity` |  |
| Model resistance | derived |  | `vaft.process.resistive_zeff.model_resistance` |  |
| Fit bounds and weights | model assumption / prior (enters Bounded scalar fit) | $Z_{\min} \le Z \le Z_{\max}\ (\mathrm{caller\ set}),\ \ w_t\ \mathrm{uniform}$ |  |  |
| Bounded scalar fit | derived |  | `vaft.process.resistive_zeff.infer_resistive_zeff` |  |
| Resistive Zeff (scalar) | inferred | $Z_{\mathrm{eff}}^{\mathrm{res}} \pm \sigma_Z, \mathrm{residual\ rms},\ \mathrm{bound\ hit}$ |  | **IMAS mapping TODO:** CSV/JSON product; core_profiles.zeff untouched |

Follow-up TODOs (implementation or IMAS mapping):

- The observed resistance carries no propagated uncertainty (smoothing 'none' by default); the Zeff uncertainty is the fit's sqrt(J/(n-1)/sum w (dV/dZ)^2).
- No IMAS mapping for the scalar resistive Zeff.

