### Inferred quantities depend on inferred quantities

Provenance propagates: a composition assumption fixes the ion densities, which set the pressure-partition T_i, whose gradients reach the gyrokinetic input beside an assumed zero ExB shear. Every link below the measurements carries the assumptions above it.

![Inferred quantities depend on inferred quantities]({{ '/assets/diagrams/parameter_inference_dependency_graph.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Electron profiles | measured | $T_e(\rho),\ n_e(\rho)$ |  | `core_profiles.profiles_1d[:].electrons.{temperature, density_thermal}` |
| Equilibrium pressure | reconstructed | $p_{\mathrm{eq}}(\psi)\ \ (\mathrm{independent\ lineage})$ |  | `equilibrium.time_slice[:].profiles_1d.pressure` |
| Impurity source | model assumption / prior (enters Ion densities) | $\mathrm{measured} \succ \mathrm{explicit} \succ \mathrm{derived} \succ \mathrm{assumed}$ |  |  |
| Ion densities | derived |  | `vaft.process.impurity.resolve_impurity_composition` |  |
| Pressure-partition ion temperature | inferred |  | `vaft.process.kinetic_closure.infer_ti_pressure_partition` |  |
| Ion pressure | derived | $p_i(\rho),\ dp_i/dr$ |  |  |
| Normalized gradients | derived | $a/L_{T_i},\ a/L_{n_i},\ T_i/T_e$ | `vaft.code.gacode.tglf.prepare_tglf_input` |  |
| ExB shear | model assumption / prior (enters Gyrokinetic input) | $\gamma_E = 0\ \ (\mathrm{assumed})$ |  |  |
| Gyrokinetic input | code input | $\mathrm{local\ state\ with\ origins}$ | `vaft.code.gacode.cgyro.prepare_cgyro_input` |  |

References:

1. L. L. Lao et al., Nucl. Fusion 25 (1985) 1611
2. J. Wesson, *Tokamaks*, 4th ed., Oxford University Press (2011), Sec. 4.25

Follow-up TODOs (implementation or IMAS mapping):

- E_r, rotation and gamma_E are not inferred from data (#553): gamma_E = 0 enters the gyrokinetic input as an assumption, and force balance is future scope.

