### Local turbulent transport: quasilinear and gyrokinetic

One local gyrokinetic state projected into TGLF (quasilinear) and CGYRO (local delta-f, linear or nonlinear); their outputs are different physical objects and are kept apart.

![Local turbulent transport: quasilinear and gyrokinetic]({{ '/assets/diagrams/tglf_cgyro_local_transport.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Equilibrium | reconstructed | $q,\ r,\ R,\ \kappa,\ \delta$ |  | `equilibrium.time_slice[:].profiles_1d` |
| Kinetic profiles | measured | $T_s,\ n_s,\ Z_{\mathrm{eff}}$ |  | `core_profiles.profiles_1d[:]` |
| Resolved local gyrokinetic state | derived | $n_s, T_s, Z_s, m_s,\ a/L_{n_s}, a/L_{T_s},\ T_i/T_e, Z_{\mathrm{eff}},\ \hat\nu_{ee},\ \beta_e,\ q,\ \hat s,\ \kappa, s_\kappa,\ \delta, s_\delta$ | `vaft.process.transport_state.resolve_transport_state` |  |
| Rotation and ExB shear | model assumption / prior (enters Resolved local gyrokinetic state) | $\gamma_E = 0,\ M = 0\ (\mathrm{not\ derived})$ |  |  |
| input.tglf | code input |  | `vaft.code.gacode.tglf.prepare_tglf_input` |  |
| input.cgyro | code input |  | `vaft.code.gacode.cgyro.prepare_cgyro_input` |  |
| TGLF model choices | model choice / convention (enters TGLF quasilinear model) | $\mathrm{SAT\_RULE},\ \delta B_\perp, \delta B_\parallel, \mathrm{XNU\_MODEL},\ k_y\ \mathrm{grid}$ |  |  |
| TGLF quasilinear model | solver / model |  | `vaft.code.gacode.tglf.run_tglf` |  |
| CGYRO local delta-f | solver / model |  | `vaft.code.gacode.cgyro.run_cgyro` |  |
| CGYRO model choices | model choice / convention (enters CGYRO local delta-f) | $\mathrm{linear \mid nonlinear},\ N_{\mathrm{field}}, \mathrm{Sugama\ collisions},\ \mathrm{Miller\ geometry}$ |  |  |
| Quasilinear fluxes and spectrum | native result | $Q_s,\ \Gamma_s;\ \gamma(k_y),\ \omega(k_y)$ | `vaft.code.gacode.tglf.collect_tglf_outputs` |  |
| Linear eigenmodes | native result | $\gamma,\ \omega,\ \phi(\theta)$ | `vaft.code.gacode.cgyro.collect_cgyro_outputs` |  |
| Saturated fluxes (nonlinear) | native result | $\langle Q_s\rangle_t,\ \langle\Gamma_s\rangle_t$ | `vaft.code.gacode.cgyro.collect_cgyro_outputs` |  |
| Turbulent transport (TGLF) | standardized IMAS | $Q_s,\ \Gamma_s\ \mathrm{(quasilinear)}$ | `vaft.machine_mapping.turbulence.core_transport_from_tglf` | `core_transport.model[:]`; **IMAS mapping TODO:** gyrokinetics_local (via gyrokinetics_local_from_tglf) not stored by any stage (#1128/#1129) |
| Gyrokinetic run (CGYRO) | standardized IMAS | $\gamma,\ \omega;\ \langle Q_s\rangle_t,\ \langle\Gamma_s\rangle_t$ | `vaft.machine_mapping.gyrokinetics.gyrokinetics_local_from_cgyro` | `gyrokinetics_local.{linear.wavevector[:].eigenmode[:], non_linear.fluxes_1d}`; **IMAS mapping TODO:** gyrokinetics_local not stored by any stage (#1128/#1129) |

Follow-up TODOs (implementation or IMAS mapping):

- Rotation and ExB shear are zero in both projections (TGLF VEXB_SHEAR, CGYRO GAMMA_E, MACH): their derivation from data is not implemented (#553).
- Squareness zeta enters as 0 (VEST equilibria carry no squareness); Z_EFF is not written to input.cgyro by design: CGYRO recomputes it from the species list (Z_EFF_METHOD=2).
- No implemented local-gyrokinetic validity criterion (rho*): compare_with_oracle checks only the input translation against CGYRO's own projection.
- gyrokinetics_local_from_tglf and gyrokinetics_local_from_cgyro write gyrokinetics_local, but no pipeline stage stores that IDS: turbulent_transport owns core_transport only, and one occurrence per flux surface awaits the #1128/#1129 occurrence model (#2020).

