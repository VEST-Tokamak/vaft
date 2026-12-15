### Vessel eddy currents: a circuit driven by the coils and the plasma

The passive structure is a set of resistive loops driven by the changing PF and plasma currents. VAFT solves that circuit forward from rest -- it does not fit the vessel currents to the magnetics -- and checks the result against the pre-plasma flux loops and probes.

![Vessel eddy currents: a circuit driven by the coils and the plasma]({{ '/assets/diagrams/eddy_current_model.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| PF coil currents | measured | $I_{\mathrm{PF},j}(t)$ | `vaft.machine_mapping.pf_active.vfit_pf_active_dynamic` | `pf_active.coil[:].current.data` |
| Plasma current | measured | $I_p(t)$ |  | `magnetics.ip[0].data` |
| Plasma filaments | model assumption / prior (enters Circuit matrices) | $(R_k, Z_k),\ f_k\ \mathrm{set\ by\ the\ caller}, I_k = f_k I_p$ |  |  |
| Loops and mutual inductances | machine geometry / static data (enters Circuit matrices) | $R = \mathrm{diag}(R_k),\ M_{\mathrm{pp}},\ M_{\mathrm{pa}}$ | `vaft.omas.process_wrapper.ensure_em_coupling` | `{pf_passive.loop[:].resistance, em_coupling.mutual_passive_passive}` |
| Circuit matrices | derived | $M,\ R,\ L = [M_{\mathrm{pa}},\ M_{\mathrm{plasma}}], M_{\mathrm{plasma}}\ \mathrm{from\ Green's\ functions}$ | `vaft.process.electromagnetics.compute_impedance_matrices` |  |
| Forward circuit solve | solver / model |  | `vaft.process.electromagnetics.solve_eddy_currents` |  |
| Vessel loop currents | standardized IMAS | $I_{\mathrm{loop},k}(t)$ | `vaft.omas.vest_upstream.build_eddy_ods` | `pf_passive.loop[:].current` |
| Pre-plasma magnetics | measured | $\psi_{\mathrm{FL}},\ B_p\ \mathrm{before\ breakdown}$ |  | `magnetics.{flux_loop, b_field_pol_probe}` |
| Eddy improvement | derived |  | `vaft.omas.vacuum_magnetics.eddy_improvement` |  |

Follow-up TODOs (implementation or IMAS mapping):

- Vessel currents are a forward model, not fitted to the magnetics; EFIT then treats them as known (IFITVS=0).
- The plasma filaments are placed by the caller, not taken from the equilibrium.
- The circuit is constant in time and starts from zero current; the 50 us substep is coarser than the 40 us diagnostics grid (#425).
- A missing PF channel (PF5 48644-48760, PF6 48534-48537) leaves NaN currents and the stage refuses to run.

