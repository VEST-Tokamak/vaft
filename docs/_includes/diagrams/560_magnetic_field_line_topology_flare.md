### Magnetic field-line topology (FLARE)

Field lines traced through the axisymmetric background plus the 3-D perturbation: Poincare maps, connection lengths and strike-point footprints are the native products; a heat load needs an explicit model, here a relative proxy.

![Magnetic field-line topology (FLARE)]({{ '/assets/diagrams/flare_field_line_topology.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Axisymmetric background field | reconstructed | $\mathbf B_0(R,Z)$ |  | `equilibrium.time_slice[:]` |
| 3-D perturbation from GPEC | native result | $\delta\mathbf B(R,Z,\phi)$ | `vaft.code.flare.write_helicity_flipped_field` |  |
| Field-direction convention | model choice / convention (enters FLARE field-line tracing) | $\mathrm{scale}_{I_p},\ \mathrm{scale}_{B_t}\ \mathrm{from\ COCOS}$ | `vaft.code.flare.flare_equilibrium_scales` |  |
| Wall and target geometry | machine geometry / static data (enters FLARE field-line tracing) | $\mathrm{in\ the\ FLARE\ control\ file}$ |  |  |
| Tracing configuration | model choice / convention (enters FLARE field-line tracing) | $\mathrm{in\ the\ FLARE\ control\ file}$ |  |  |
| FLARE field-line tracing | solver / model |  | `vaft.code.flare.run_flare` |  |
| Poincare map | native result | $(R, Z)\ \mathrm{crossings\ at\ fixed}\ \phi$ | `vaft.data.flare_products.read_flare_product` | **IMAS mapping TODO:** no IMAS path |
| Connection length | native result | $L_c(R,Z)$ |  | `plasma_initiation.b_field_lines` |
| Strike-point footprint | native result | $\psi_{\min},\ \alpha\ \mathrm{at\ the\ target}$ |  |  |
| Relative heat-load proxy | derived |  | `vaft.process.field_line_topology.footprint_heat_load_proxy` |  |
| Incident power fractions | standardized IMAS | $f_{\mathrm{inc}}$ |  | `divertors[:].target[:].power_incident_fraction` |

Follow-up TODOs (implementation or IMAS mapping):

- Wall/target geometry and tracing settings live in the user's FLARE control file, not in VAFT.
- No island width or stochasticity metric is computed from FLARE output (GPEC's Chirikov K is the only one in VAFT).
- The heat load is a relative proxy; no parallel-transport or q_perp model is implemented.

