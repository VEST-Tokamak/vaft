### Plasma resistance from Romero's transformer balance

The reconstructed boundary flux, plasma current and internal inductance close Romero's voltage balance; what the inductive part does not explain is the resistive voltage, from which the plasma resistance follows.

![Plasma resistance from Romero's transformer balance]({{ '/assets/diagrams/romero_transformer_balance.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Reconstructed equilibrium | reconstructed | $I_p(t),\ \psi_B(t),\ l_{i,3}(t)$ |  | `equilibrium.time_slice[:].global_quantities.{ip, psi_boundary, psi_axis, li_3}` |
| Romero convention: full flux | model choice / convention (enters Loop voltages) | $V = -\dot\psi,\ \psi\ \mathrm{in\ Wb}, \mathrm{sign\ from}\ (\psi_a - \psi_B)I_p$ |  |  |
| Internal inductance and equilibrium flux | derived |  | `vaft.omas.process_wrapper.compute_romero_flux_balance_ods` |  |
| Loop voltages | derived |  | `vaft.process.equilibrium.romero_flux_balance` |  |
| Non-inductive current | model assumption / prior (enters Plasma resistance) | $I_{\mathrm{ni}}\ (0\ \mathrm{stated\ for\ Ohmic})$ |  |  |
| Resistive voltage | derived | $V_R = V_B - V_I$ |  |  |
| Plasma resistance | inferred | $R_p = V_R/(I_p - I_{\mathrm{ni}})$ | `vaft.omas.process_wrapper.compute_romero_flux_balance_ods` | **IMAS mapping TODO:** returned dict only; no IDS path |

Follow-up TODOs (implementation or IMAS mapping):

- psi_C is formed as psi_B + L_i I_p from li_3; the current-weighted integral (transformer.current_weighted_flux_from_psi_j_dS) exists but is not used here.
- No IMAS storage for V_B, V_I, V_R or R_p (e.g. summary.global_quantities.v_loop).

