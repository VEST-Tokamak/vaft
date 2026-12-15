### Free-boundary equilibrium (TokaMaker)

Machine geometry, measured coil currents and power-law profile shapes solved at free boundary on a finite-element mesh; the plasma boundary is part of the solution.

![Free-boundary equilibrium (TokaMaker)]({{ '/assets/diagrams/tokamaker_coupling.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Coil currents | measured | $I_{\mathrm{PF},j}$ |  | `pf_active.coil[:].current.data` |
| Plasma current and vacuum field | measured | $I_p,\ F_0 = R_0 B_0$ |  | `{equilibrium | magnetics}.ip; tf` |
| Wall, coils, vessel | machine geometry / static data (enters TokaMaker inputs) |  |  | `{wall, pf_active.coil, pf_passive.loop}` |
| TokaMaker inputs | code input |  | `vaft.code.tokamaker.prepare_tokamaker_inputs` |  |
| Finite-element mesh | code input |  | `vaft.code.tokamaker.build_tokamaker_mesh` |  |
| Profile shape | model assumption / prior (enters TokaMaker free-boundary solve) | $p',\ FF' \propto (1-\hat\psi^{\alpha_a})^{\alpha_b},\ \ p_{\mathrm{ax}},\ I_{FF'}/I_{p'}$ |  |  |
| TokaMaker free-boundary solve | solver / model |  | `vaft.code.tokamaker.run_tokamaker` |  |
| Flux, boundary, statistics | native result | $\psi(R,Z),\ R_b,\ Z_b$ | `vaft.code.tokamaker.collect_tokamaker_outputs` |  |
| Equilibrium | standardized IMAS | $\psi,\ q,\ \beta_p$ |  | `equilibrium.time_slice[:].{profiles_1d, profiles_2d, boundary}` |

