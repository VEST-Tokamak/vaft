### Power balance and confinement: experimental and modelled

Two power balances answer different questions. The experimental Ohmic chain splits the measured loop voltage with l_i3 and takes the stored energy of the equilibrium; the modelled budget uses Spitzer heating and modelled radiation. Neither writes to the summary IDS; the experimental chain is tabulated in the database summary sheet.

![Power balance and confinement: experimental and modelled]({{ '/assets/diagrams/power_balance_confinement.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Plasma current | measured | $I_p(t),\ dI_p/dt$ |  | `magnetics.ip[0].{data, time}` |
| Loop voltage | measured | $V_{\mathrm{loop}}\ \mathrm{(inboard\ midplane\ loop,\ off\ the\ boundary)}$ | `vaft.omas.discharge_timing.inboard_midplane_loop` | `magnetics.flux_loop[:].{voltage, flux}` |
| Magnetic equilibrium | reconstructed | $l_{i,3},\ W = \tfrac32\int p_{\mathrm{EFIT}}\,dV\ \mathrm{(grid\ quadrature)}$ |  | `equilibrium.time_slice[:].{global_quantities.li_3, profiles_1d.pressure, profiles_2d[0].psi}` |
| Kinetic profiles | standardized IMAS | $n_e(\rho),\ T_e(\rho)$ |  | `core_profiles.profiles_1d[:].electrons` |
| Stored-energy source | model choice / convention (enters Ohmic power balance) | $\mathrm{efit\_pressure\ (default)\ \|\ core\_profiles\_thermal}$ |  |  |
| Resistive loop voltage | derived | $V_{\mathrm{res}} = V_{\mathrm{loop}} - V_{\mathrm{ind}},\ L_i = \mu_0 R_0 l_{i,3}/2$ | `vaft.process.confinement.resistive_loop_voltage` |  |
| Ohmic power balance | derived | $P_{\mathrm{net}} = P_{\mathrm{OH}} - dW/dt\ (\mathrm{DB5\ PLTH}), P_{\mathrm{transport}}\ \mathrm{needs\ a\ measured}\ P_{\mathrm{rad}}:\ \mathrm{NaN}$ | `vaft.process.confinement.confinement_power_balance` |  |
| Confinement time | derived | $\tau_E\ \mathrm{per\ slice\ the\ caller\ passes\ (default\ every\ slice)}$ | `vaft.omas.confinement.ohmic_confinement_ods` | **IMAS mapping TODO:** not written to the summary IDS; tabulated in the database summary sheet |
| Slice evidence | derived | $\mathrm{rates\ and\ ratios\ per\ slice;\ thresholds\ are\ the\ caller's}$ | `vaft.process.confinement.confinement_slice_evidence` |  |
| Confinement scaling fit | inferred |  | `vaft.process.confinement.fit_confinement_scaling` |  |
| Impurity policy | model assumption / prior (enters Modelled radiation) | $\mathrm{C,\ O\ at}\ n_I/n_e = 1/86,\ Z_{\mathrm{eff}} = 2\ (\mathrm{assumed})$ | `vaft.machine_mapping.core_profiles.vest_core_profiles_policy` |  |
| Spitzer Ohmic dissipation | derived |  | `vaft.omas.process_wrapper.compute_ohmic_heating_power_from_core_profiles` |  |
| Modelled radiation | derived | $P_{\mathrm{line}} = \int n_e n_I L_Z\,dV\ \mathrm{(ADF11)}$ | `vaft.process.atomic.compute_line_radiation_power_series` |  |
| Modelled power budget | derived | $P_{\mathrm{rad}} = P_{\mathrm{line}} + P_{\mathrm{sync}} + P_{\mathrm{Br}},\ P_{\mathrm{heat}} = P_{\mathrm{ohm,diss}}, W\ \mathrm{from\ core\_profiles}\ (T_i = T_e),\ V\ \mathrm{and}\ I_p\ \mathrm{from\ the\ equilibrium}, dW/dt = 0\ \mathrm{for\ one\ slice}$ | `vaft.omas.formula_wrapper.compute_power_balance` | **IMAS mapping TODO:** returned as a dict (plots only), not written to the summary IDS |

Follow-up TODOs (implementation or IMAS mapping):

- Neither power balance nor the confinement time is written to the summary IDS. The experimental chain's v_res, P_OH, P_net, W and tau_E,net are tabulated in the database summary sheet (vaft.database); the modelled budget feeds plots only.
- VEST has no bolometer, so no measured P_rad enters: the experimental chain's transport loss power is NaN and its default is p_net (DB5 PLTH); the modelled budget always subtracts a modelled P_rad, which is a sensitivity study, not a measurement.
- The experimental chain pairs the measured current with EFIT's l_i3 (a hybrid), and its flux loop is not on the plasma boundary; both are recorded assumptions.
- The stored energy is reconstruction-derived (efit_pressure) or assumes T_i = T_e (core_profiles_thermal); neither is a global energy (#1713).

