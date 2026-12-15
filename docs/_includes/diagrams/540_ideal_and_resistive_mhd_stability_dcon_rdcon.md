### Ideal and resistive MHD stability (DCON / RDCON)

An equilibrium tested for ideal stability (DCON energy principle) and for tearing (RDCON matching at the rational surfaces); the solver-native energies and Delta-prime come before any verdict.

![Ideal and resistive MHD stability (DCON / RDCON)]({{ '/assets/diagrams/dcon_rdcon_stability.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Equilibrium | reconstructed | $\psi,\ q(\psi),\ p(\psi)$ |  | `equilibrium.time_slice[:]` |
| Toroidal modes and flux range | model choice / convention (enters DCON / RDCON inputs) | $n = 1, 2,\ \ \psi_N \in [0.01, 0.994], \Delta m = 8\ (\mathrm{RDCON}\ 16)$ |  |  |
| DCON / RDCON inputs | code input |  | `vaft.code.gpec.prepare_gpec_suite_case` |  |
| Vacuum boundary | model choice / convention (enters DCON ideal energy principle) | $\mathrm{free\ boundary,\ no\ wall\ (far\ wall)}$ |  |  |
| Resistive inner layers | derived | $\eta(T_e, Z_{\mathrm{eff}}, \ln\Lambda),\ \rho_m\ \mathrm{at}\ q = m/n$ | `vaft.code.gpec._solvers.write_rmatch_resistive_layers` |  |
| DCON ideal energy principle | solver / model |  | `vaft.code.gpec.run_gpec_suite_case` |  |
| RDCON resistive matching | solver / model |  | `vaft.code.gpec.run_gpec_suite_case` |  |
| Energy and eigenfunctions | native result | $\delta W_n = \delta W_p + \delta W_v,\ \ \xi_{m,n}(\psi)$ | `vaft.code.gpec.read_dcon_output` |  |
| Delta-prime at rational surfaces | native result | $\Delta'_{m/n}\ \mathrm{at}\ q = m/n$ | `vaft.code.gpec.read_pest3_matching_output` |  |
| Ideal mode | standardized IMAS | $n,\ \delta W_n,\ \xi_\perp$ |  | `mhd_linear.time_slice[:].toroidal_mode[:].{energy_perturbed, plasma}` |
| Tearing stability index | standardized IMAS | $\Delta'_{m/n}$ |  | `ntms.time_slice[:].mode[:].deltaw[0]` |

Follow-up TODOs (implementation or IMAS mapping):

- energy_perturbed carries the DCON-normalised total delta W, not joules; the plasma/vacuum split and the full Delta-prime matrices stay native.
- Wall position, qlow and delta_mlow/high come from the packaged templates, not from VAFT options.

