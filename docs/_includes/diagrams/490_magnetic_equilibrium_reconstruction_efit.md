### Magnetic equilibrium reconstruction (EFIT)

A free-boundary Grad-Shafranov inverse problem: magnetic measurements with their uncertainties, modelled vessel currents and the machine's Green-function tables constrain a low-order p' and FF' basis. EFIT fits; it does not forward-solve.

![Magnetic equilibrium reconstruction (EFIT)]({{ '/assets/diagrams/magnetic_efit.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| PF coil currents | measured | $I_{\mathrm{PF},j}(t)$ |  | `pf_active.coil[:].current.data` |
| Magnetic diagnostics | measured | $I_p,\ B_{p,k},\ \psi_{\mathrm{FL},k},\ \Phi_{\mathrm{dia}}$ |  | `magnetics.{ip, b_field_pol_probe, flux_loop, diamagnetic_flux}` |
| Vessel circuit model | machine geometry / static data (enters Vessel eddy currents (modelled)) | $R,\ L,\ M\ \mathrm{of\ the\ passive\ loops}$ |  |  |
| Vessel eddy currents (modelled) | derived |  | `vaft.process.electromagnetics.solve_eddy_currents` | `pf_passive.loop[:].current` |
| Weights, uncertainty floor, exclusions | model assumption / prior (enters Measurement constraints) | $\sigma_k = \max(\sigma_k^{\mathrm{meas}}/s_g,\ 0.02\,\mathrm{median}\|y\|), \mathrm{diagonal\ weights}$ |  |  |
| Measurement constraints | code input | $y_k \pm \sigma_k,\ \ w_k \in \{0, 1\}$ | `vaft.code.efit.generate_constraints_ods` |  |
| Profile basis | model choice / convention (enters k-file) | $p'(\psi): 2,\ FF'(\psi): 1\ \mathrm{polynomial\ terms}, \mathrm{zero\ at\ the\ edge}$ |  |  |
| Green tables, limiter | machine geometry / static data (enters EFIT inverse solve) | $G(R,Z;R',Z'),\ \mathrm{limiter\ (free\ boundary)}$ |  |  |
| k-file | code input |  | `vaft.code.efit.prepare_efit_inputs` |  |
| EFIT inverse solve | solver / model |  | `vaft.code.efit.run_efit` |  |
| g-, a-, m-files | native result | $\psi(R,Z),\ p'(\psi),\ FF'(\psi),\ \chi^2$ | `vaft.code.efit.collect_efit_outputs` |  |
| Equilibrium | standardized IMAS | $\psi,\ q,\ p,\ \beta_p,\ l_i$ | `vaft.code.efit.gfile_to_omas` | `equilibrium.time_slice[:].{profiles_1d, profiles_2d, boundary, global_quantities}` |

Follow-up TODOs (implementation or IMAS mapping):

- Vessel currents are modelled from a circuit driven by measured PF currents and I_p filaments, not fitted (IFITVS=0 by default); no flux loop constrains them.
- Measurement weighting is diagonal; no covariance enters EFIT.
- Native k/g/a/m files are recorded only by path and hash under equilibrium.code.parameters.

