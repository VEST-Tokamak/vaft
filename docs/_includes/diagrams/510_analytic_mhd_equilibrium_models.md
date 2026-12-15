### Analytic MHD equilibrium models

Two uses of closed-form Grad-Shafranov solutions. Forward generation builds an equilibrium from shape parameters and a profile class; fitting projects a reconstructed equilibrium onto a Solov'ev basis and reports how well it is represented.

![Analytic MHD equilibrium models]({{ '/assets/diagrams/analytic_mhd_equilibrium.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Shape and topology | model assumption / prior | $R_0,\ a,\ \kappa,\ \delta,\ \mathrm{limited\ /\ single\ /\ double\ null}$ |  |  |
| Reconstructed equilibrium | reconstructed | $\psi(R,Z)\ \mathrm{inside\ the\ LCFS}$ |  | `equilibrium.time_slice[:].profiles_2d[0].psi` |
| Solov'ev / Cerfon-Freidberg | solver / model |  | `vaft.process.solve_solovev_constraints` |  |
| Guazzotto-Freidberg | solver / model |  | `vaft.process.solve_guazzotto_freidberg` |  |
| Solov'ev basis | model choice / convention (enters Least-squares projection) | $\mathrm{classic}\ 5 \mid \mathrm{CF\ even}\ 7, \mathrm{CF}\ 12\ \mathrm{terms}$ |  |  |
| Least-squares projection | derived |  | `vaft.process.fit_solovev` |  |
| Analytic flux | native result | $\psi(R,Z),\ c_k$ |  |  |
| Fit fidelity | native result | $\psi_{\mathrm{rms}},\ \mathrm{boundary\ rms},\ \mathrm{topology\ match}$ |  |  |
| Equilibrium | standardized IMAS | $\psi,\ q,\ p$ | `vaft.data.eqdsk.to_omas` | `equilibrium.time_slice[:].{profiles_1d, profiles_2d}` |

Follow-up TODOs (implementation or IMAS mapping):

- No direct ODS writer: forward results reach IMAS through EquilibriumData -> GEQDSK -> to_omas.
- Fit results (SolovevFit) are not written to IMAS.

