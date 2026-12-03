### Neoclassical transport: closed-form fits and drift-kinetic solution

One equilibrium and profile set, read directly by the Sauter and Redl fits and, through the resolved local state, by the drift-kinetic solver NEO. Only NEO's result is written to IMAS; the fits are returned for comparison.

![Neoclassical transport: closed-form fits and drift-kinetic solution]({{ '/assets/diagrams/neo_neoclassical.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Equilibrium and profiles | reconstructed | $\psi,\ q,\ F,\ B_0;\ n_e,\ T_e,\ T_i$ |  | `{equilibrium.time_slice[:], equilibrium.vacuum_toroidal_field, core_profiles.profiles_1d[:]}` |
| Resolved local state | derived | $T_s,\ n_s,\ Z_s,\ q,\ \kappa,\ \delta$ | `vaft.process.transport_state.resolve_transport_state` |  |
| Sauter / Redl fits | derived |  | `vaft.omas.neoclassical.compute_bootstrap_current` |  |
| NEO input | code input |  | `vaft.code.gacode.neo.prepare_neo_case` |  |
| NEO drift-kinetic solve | solver / model |  | `vaft.code.gacode.neo.run_neo` |  |
| Fluxes, bootstrap current | native result | $\Gamma_s,\ Q_s,\ \langle j_{\mathrm{bs}}B\rangle$ | `vaft.code.gacode.neo.collect_neo_outputs` |  |
| Neoclassical transport | standardized IMAS | $\Gamma_s,\ Q_s\ (\mathrm{core\_transport});\ j_{\mathrm{bs}}\ (\mathrm{core\_profiles})$ |  | `core_transport.model[:].profiles_1d[:]; core_profiles.profiles_1d[:].j_bootstrap` |

Follow-up TODOs (implementation or IMAS mapping):

- The Sauter / Redl fits have no IMAS writer: they are returned, and vaft.validation.neoclassical.bootstrap_models compares them with the stored core_profiles j_bootstrap (see the Sauter / Redl against NEO diagram).
- The two routes do not see identical inputs: the fits need a stored ion temperature and assume n_i = n_e unless an impurity is given, while the resolved state can fill T_i from the Ti/Te policy and defaults to Z_eff = 2 with carbon.

