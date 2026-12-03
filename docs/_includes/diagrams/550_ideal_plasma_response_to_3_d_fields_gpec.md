### Ideal plasma response to 3-D fields (GPEC)

An applied non-axisymmetric coil field and the plasma's ideal response to it: coil geometry is machine data, the excitation is prescribed, and the total, plasma and resonant fields are kept apart.

![Ideal plasma response to 3-D fields (GPEC)]({{ '/assets/diagrams/gpec_plasma_response.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Equilibrium | reconstructed | $\psi,\ q,\ p,\ F$ |  | `equilibrium.time_slice[:]` |
| 3-D coil geometry | machine geometry / static data (enters GPEC inputs) | $\mathrm{VEST\ UP/MID/LOW\ coils,\ coil.in}$ |  |  |
| Coil current and phasing | model assumption / prior (enters GPEC inputs) |  | `vaft.machine_mapping.coils_non_axisymmetric_geometry.CoilExcitation.from_mode` |  |
| GPEC inputs | code input |  | `vaft.code.gpec.prepare_gpec_suite_case` |  |
| Response model | model choice / convention (enters GPEC ideal response) | $\mathrm{ideal,\ static}\ (\omega = 0), \mathrm{no\ rotation,\ no\ kinetic\ terms}$ |  |  |
| GPEC ideal response | solver / model |  | `vaft.code.gpec.run_gpec_suite_case` |  |
| Perturbed fields | native result | $\delta\mathbf B_{\mathrm{total}} = \delta\mathbf B_{\mathrm{vac}} + \delta\mathbf B_{\mathrm{plasma}}$ | `vaft.code.gpec.read_gpec_netcdf` |  |
| Resonant response | native result | $\Phi_{\mathrm{res}},\ w_{\mathrm{isl}}, K_{\mathrm{Chirikov}},\ \delta W$ | `vaft.code.gpec.read_gpec_netcdf` |  |
| Perturbed normal field | standardized IMAS | $\delta\mathbf B\cdot\nabla\psi$ |  | `mhd_linear.time_slice[:].toroidal_mode[:].plasma.b_field_perturbed`; **IMAS mapping TODO:** dB(R,Z,phi), its vacuum part and resonant quantities |

Follow-up TODOs (implementation or IMAS mapping):

- GPEC returns total and plasma fields; the vacuum part (total minus plasma) is not computed by any mapping.
- No frequency, rotation or kinetic response inputs: the response is ideal and static.
- Energies go to code.parameters; resonant quantities and cylindrical fields are not mapped.

