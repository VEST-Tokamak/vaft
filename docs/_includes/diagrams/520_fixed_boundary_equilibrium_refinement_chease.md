### Fixed-boundary equilibrium refinement (CHEASE)

A reconstructed boundary and profiles re-solved at fixed boundary; the COCOS transform into and out of CHEASE is explicit.

![Fixed-boundary equilibrium refinement (CHEASE)]({{ '/assets/diagrams/chease_coupling.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Reconstructed equilibrium | reconstructed | $R_b,\ Z_b,\ p'(\psi),\ FF'(\psi)$ |  | `equilibrium.time_slice[:].{boundary.outline, profiles_1d}` |
| COCOS transform | model choice / convention (enters EXPEQ, namelist) | $\mathrm{COCOS}\ 11 \to 2 \to 11$ |  |  |
| EXPEQ, namelist | code input |  | `vaft.code.chease.prepare_chease_inputs` |  |
| CHEASE fixed-boundary solve | solver / model |  | `vaft.code.chease.run_chease` |  |
| EQDSK, output files | native result | $\psi(R,Z),\ q(\psi)$ | `vaft.code.chease.collect_chease_outputs` |  |
| Refined equilibrium | standardized IMAS | $\psi,\ q,\ \langle\cdot\rangle_\psi$ | `vaft.code.chease.refine_equilibrium` | `equilibrium.time_slice[:].{profiles_1d, profiles_2d}` |

