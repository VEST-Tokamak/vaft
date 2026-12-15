### Coordinates and COCOS: one transform per layer

Two COCOS transforms, at two layers: the ODS is normalized in place to weber (COCOS 1-8 and per-radian files become 11; a declared 11-18 is left as it is), and an in-memory equilibrium record is converted to any target COCOS. The ODS coordinate writers resolve the flux storage of each slice themselves (as_equilibrium), so they also run on an unnormalized ODS; the record-level radii and angle are COCOS-independent and returned.

![Coordinates and COCOS: one transform per layer]({{ '/assets/diagrams/coordinate_cocos_conversions.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Equilibrium as stored | reconstructed | $\psi\ [\mathrm{Wb\ or\ Wb/rad}],\ I_p,\ B_0,\ q,\ F$ |  | `equilibrium.time_slice[:].{profiles_1d.psi, profiles_2d[0].psi, global_quantities}` |
| Declared COCOS | model choice / convention (enters ODS normalization to weber) | $\mathrm{trusted\ as\ provenance;\ absent\ before}\ \#236$ |  | `{equilibrium.ids_properties.cocos, equilibrium.code.parameters.cocos}` |
| ODS normalization to weber | derived | $\mathrm{declared\ 1\text{-}8}:\ \mathrm{OMAS\ cocos\_transform\ to\ 11}, \mathrm{declared\ 11\text{-}18:\ unchanged}, \mathrm{undeclared:\ storage\ probed,\ Wb/rad\ taken\ as\ COCOS\ 1}, \mathrm{equilibrium\ and\ core\_profiles\ leaves}$ | `vaft.omas.general.equilibrium_psi_to_weber` |  |
| Equilibrium in weber (COCOS 11-18) | standardized IMAS | $\psi\ [\mathrm{Wb}];\ \mathrm{declared}\ 11\ \mathrm{only\ after\ a\ transform}, \mathrm{constraints\ untouched}$ | `vaft.omas.general.set_ods_cocos` | `{equilibrium.time_slice[:], core_profiles.profiles_1d[:], equilibrium.code.parameters.cocos}` |
| Normalized poloidal flux | standardized IMAS | $\psi_N\ [-]$ | `vaft.omas.update.update_equilibrium_profiles_1d_normalized_psi` | `equilibrium.time_slice[:].profiles_1d.psi_norm` |
| Toroidal flux coordinate | standardized IMAS | $\rho_{\mathrm{tor}} = \sqrt{\|\Phi\|/(\pi \|B_0\|)}$ | `vaft.omas.update.update_equilibrium_profiles_1d_toroidal_flux` | `equilibrium.time_slice[:].profiles_1d.{phi, rho_tor, rho_tor_norm}` |
| Flux-surface grid | standardized IMAS | $(\psi_N, \theta)\ \mathrm{grid},\ \mathrm{surfaces\ =\ scaled\ LCFS}$ | `vaft.omas.update.update_equilibrium_profiles_2d_sfl_coordinates` | `equilibrium.time_slice[:].profiles_2d[1].{grid.dim1, grid.dim2, grid_type, r, z, psi, theta}`; **IMAS mapping TODO:** stored as grid_type 11 (straight field line), though theta is geometric |
| Equilibrium record | derived | $\mathrm{Wb\ vs\ Wb/rad\ from\ Amp\grave{e}re's\ law\ round\ the\ LCFS}, \mathrm{COCOS\ declared,\ or\ candidates\ from\ the\ signs\ of}\ B_0, I_p, q$ | `vaft.process.equilibrium.as_equilibrium` |  |
| Target COCOS | model choice / convention (enters Record conversion) | $1\text{-}18\ (\mathrm{no}\ 9, 10),\ \mathrm{chosen\ by\ the\ caller}$ |  |  |
| Record conversion | derived | $\psi,\ F,\ q,\ p',\ FF',\ I_p,\ B_0\ \times\ \mathrm{their\ cocos\_transform\ factors}, p\ \mathrm{and\ the\ axis\ untouched;\ ambiguous\ source\ refused}, \mathrm{returns\ a\ copy\ in\ the\ target\ COCOS,\ in\ memory}$ | `vaft.process.equilibrium.convert_cocos` |  |
| Normalized radii | derived | $\psi_N,\ \rho_{\mathrm{pol},N} = \sqrt{\psi_N},\ \rho_{\mathrm{tor},N}, \mathrm{COCOS\text{-}independent;\ unavailable\ with\ a\ reason}$ | `vaft.process.equilibrium.derive_radial_coordinates` |  |
| Straight-field-line angle | derived | $\theta^*\ (\mathrm{PEST})\ \mathrm{at\ any}\ (R, Z)$ | `vaft.process.equilibrium.straight_field_line_map` |  |

Follow-up TODOs (implementation or IMAS mapping):

- The ODS writer of the 2-D flux-surface grid uses a geometric approximation (the boundary scaled by sqrt(psi_N) about the axis, the geometric angle) for every requested convention, yet labels it grid_type 11; the true PEST angle exists only in memory (vaft.process.equilibrium.straight_field_line_map).
- equilibrium_psi_to_weber leaves equilibrium.time_slice[:].constraints untouched: VAFT copies them from the DD-conformant magnetics and pf_active IDSs.
- rho_tor integrates q from the axis, so EFIT's often outlying q[0] moves rho_tor_norm by up to about 0.04 on the innermost surfaces; packaged samples older than #192 still hold the sqrt(psi_N) proxy.

