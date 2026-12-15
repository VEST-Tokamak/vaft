### Synthetic diagnostics: predicted signals from a modelled state

A synthetic diagnostic predicts what an instrument would record from a modelled or reconstructed state. VAFT has three: vacuum magnetics from the coil and vessel currents, the equilibrium's diamagnetic flux, and soft-X-ray chords through a prescribed island. Assumption-completed kinetic profiles (generate_synthetic_kinetic_profiles) are a synthetic state, not a diagnostic, and are not drawn here.

![Synthetic diagnostics: predicted signals from a modelled state]({{ '/assets/diagrams/synthetic_diagnostics.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| PF coil currents | measured | $I_{\mathrm{PF},j}(t)$ |  | `pf_active.coil[:].current.data` |
| Vessel loop currents | standardized IMAS | $I_{\mathrm{loop},k}(t)\ \mathrm{(forward\ circuit\ model)}$ |  | `pf_passive.loop[:].current` |
| Magnetic equilibrium | reconstructed | $\psi(R, Z),\ F(\psi),\ \psi_{\mathrm{axis}},\ \psi_{\mathrm{b}}$ |  | `equilibrium.time_slice[:].{profiles_2d[0].psi, profiles_1d.f, global_quantities}` |
| Diamagnetic flux | measured | $\Phi_{\mathrm{dia}}^{\mathrm{meas}}(t)$ |  | `magnetics.diamagnetic_flux[0].data` |
| Magnetic sensor positions | machine geometry / static data (enters Measured magnetics) | $(R, Z)\ \mathrm{of\ each\ selected\ channel}$ |  | `magnetics.{flux_loop[:].position, b_field_pol_probe[:].position}` |
| Measured magnetics | measured | $\psi_{\mathrm{FL}},\ B_p\ \mathrm{with\ validity}$ |  | `magnetics.{flux_loop, b_field_pol_probe}` |
| Vacuum magnetics forward model | derived | $m_{\mathrm{coil}},\ m_{\mathrm{coil+eddy}}\ \mathrm{on\ the\ PF\ time\ grid}, \mathrm{measured\ interpolated\ onto\ it,\ no\ extrapolation}$ | `vaft.omas.vacuum_magnetics.synthetic_vacuum_magnetics` |  |
| Diamagnetic flux of the equilibrium | derived |  | `vaft.omas.process_wrapper.compute_reconstructed_diamagnetic_flux` |  |
| Prescribed island | model assumption / prior (enters Island soft-X-ray forward model) | $(m, n),\ W\ \mathrm{at\ the\ outboard\ midplane},\ \mathrm{phase},\ \omega, \epsilon_0(\psi_N)\ \mathrm{background}$ |  |  |
| Island soft-X-ray forward model | derived | $\epsilon\ \mathrm{flattened\ in\ the\ island},\ \mathrm{integrated\ along\ each\ chord}$ | `vaft.process.soft_x_rays.synthetic_island_soft_x_rays` |  |
| SXR chord geometry | machine geometry / static data (enters Island soft-X-ray forward model) | $\mathrm{pencil\ chords,\ one\ poloidal\ plane\ each;\ optional\ clipping\ domain}$ |  |  |
| Synthetic vacuum magnetics | derived | $\mathrm{measured},\ m_{\mathrm{coil}},\ m_{\mathrm{coil+eddy}}\ \mathrm{per\ channel}$ |  | **IMAS mapping TODO:** returned as VacuumChannel records, not written |
| Diamagnetic constraint | standardized IMAS | $\Phi_{\mathrm{dia}}^{\mathrm{meas}}\ \mathrm{vs}\ \Phi_{\mathrm{dia}}^{\mathrm{rec}}$ | `vaft.omas.update.update_equilibrium_constraints_diamagnetic_flux` | `equilibrium.time_slice[:].constraints.diamagnetic_flux.{measured, reconstructed}` |
| Synthetic SXR brightness | derived | $b(t, \mathrm{chord})\ [\epsilon\cdot\mathrm{m}],\ \mathrm{before\ any\ detector\ response}$ |  | **IMAS mapping TODO:** returned (SyntheticSXRResult), not written to soft_x_rays |

Follow-up TODOs (implementation or IMAS mapping):

- There is no synthetic Thomson, interferometer, visible-camera or bolometer model: those measurements cannot be compared with a prediction of the reconstructed state.
- The vacuum magnetics are returned with their measured counterparts and written nowhere; EFIT's own fitted magnetics (equilibrium constraints.*.reconstructed) are the solver's native output, not a VAFT forward model.
- The vacuum forward model has no plasma current: it predicts the magnetics only before breakdown or in plasma-free windows.
- The SXR model is forward only: a rigidly rotating island of fixed width, pencil-beam chords, no filter, etendue or noise; it is comparable with a measurement only up to a per-channel calibration, and is not written to soft_x_rays.

