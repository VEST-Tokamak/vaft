### Kinetically constrained equilibrium reconstruction

The magnetic constraints plus a kinetic pressure profile: Thomson T_e, n_e and a measured or ratio-assumed T_i give pressure points with propagated uncertainty, placed in real space so EFIT maps them to psi on its own solution.

![Kinetically constrained equilibrium reconstruction]({{ '/assets/diagrams/kinetic_efit.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Thomson scattering | measured | $T_e \pm \sigma_{T_e},\ n_e \pm \sigma_{n_e}\ \mathrm{at}\ R_k$ |  | `thomson_scattering.channel[:].{t_e, n_e, position.r}` |
| Ion temperature | measured | $T_i \pm \sigma_{T_i}, \mathrm{or}\ T_i = rT_e,\ r \pm \sigma_r\ \mathrm{from\ machine\ policy}$ |  | `charge_exchange.channel[:].ion[0].t_i` |
| Major radius to normalized flux | derived | $\psi_N(R, Z{=}0)\ \mathrm{for\ the}\ T_i\ \mathrm{fit}$ |  | `equilibrium.time_slice[:].profiles_2d[0].psi` |
| Kinetic pressure points | derived |  | `vaft.code.efit.kinetic_pressure_points` |  |
| Minimum pressure uncertainty | model assumption / prior (enters Kinetic pressure points) | $\sigma_p \ge 0.05\,p$ |  |  |
| Magnetic constraints | code input | $y_k \pm \sigma_k$ | `vaft.code.efit.generate_constraints_ods` |  |
| k-file with pressure block | code input | $\mathrm{KPRFIT}=1:\ (R_k, 0, p_k, \sigma_{p,k}), \mathrm{separatrix}\ p = 0 \pm 0.05\,p_{\max}$ | `vaft.code.efit.inject_pressure_constraint` |  |
| EFIT inverse solve | solver / model |  | `vaft.code.efit.run_kinetic_efit` |  |
| Kinetic equilibrium | standardized IMAS | $\psi,\ p(\psi),\ q$ | `vaft.code.efit.run_kinetic_chain` | `equilibrium.time_slice[:].{profiles_1d.pressure, profiles_2d}` |

Follow-up TODOs (implementation or IMAS mapping):

- Pressure assumes one ion species with n_i = n_e: no impurity dilution or Zeff enters p_kin.
- The pressure points and the Ip scale run_kinetic_efit settles on are not stored in IMAS (manifest only); the work directory with the k-file is deleted.
- Single pass against the magnetic equilibrium: no kinetic <-> equilibrium iteration.

