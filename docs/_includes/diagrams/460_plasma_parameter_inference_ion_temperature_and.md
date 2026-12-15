### Plasma parameter inference: ion temperature and species

Measured electron profiles and the equilibrium resolved into an ion temperature, a species mix and the local quantities transport codes read. Each ion-temperature branch is kept apart, and the resolved state is held in memory (ResolvedTransportState), not written back to IMAS.

![Plasma parameter inference: ion temperature and species]({{ '/assets/diagrams/plasma_parameter_inference.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Electron profiles | measured | $T_e(\rho),\ n_e(\rho)$ |  | `core_profiles.profiles_1d[:].electrons.{temperature, density_thermal}` |
| Equilibrium | reconstructed | $p_{\mathrm{eq}}(\psi),\ r(\psi)$ |  | `equilibrium.time_slice[:].profiles_1d.{pressure, r_inboard, r_outboard}` |
| Measured ion temperature (CX) | measured | $T_i^{\mathrm{CX}}(\rho)$ |  | `core_profiles.profiles_1d[:].ion[:].temperature` |
| Pressure-partition ion temperature | inferred |  | `vaft.process.kinetic_closure.infer_ti_pressure_partition` |  |
| Temperature ratio | model assumption / prior |  | `vaft.machine_mapping.core_profiles.vest_core_profiles_policy` |  |
| Ion-temperature branch selection | derived | $\mathrm{measured} \succ \mathrm{pressure\ partition} \succ \mathrm{ratio}$ | `vaft.process.transport_state.resolve_transport_state` |  |
| Zeff and one impurity species | model assumption / prior (enters Species resolution) | $Z_{\mathrm{eff}},\ Z_I\ (\mathrm{default\ C})$ |  | `core_profiles.profiles_1d[:].zeff` |
| Species resolution | derived |  | `vaft.code.gacode.inputs.impurity_fractions` |  |
| Normalized gradients | derived |  | `vaft.code.gacode.tglf.prepare_tglf_input` |  |
| Electron collision rate | derived |  | `vaft.code.gacode.tglf.prepare_tglf_input` |  |
| Resolved local state | derived | $T_e,\ T_i,\ n_e,\ n_H,\ n_I,\ a/L_{T,n},\ \hat\nu_{ee}$ | `vaft.process.transport_state.resolve_transport_state` | **IMAS mapping TODO:** in memory only; not written to core_profiles |

Follow-up TODOs (implementation or IMAS mapping):

- The resolved state (T_i choice, n_H, n_I) is not written back to core_profiles.
- Normalized gradients and the GACODE collision rate are computed inside the TGLF input projection, not as vaft.formula definitions.

