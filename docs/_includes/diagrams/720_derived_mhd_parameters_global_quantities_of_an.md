### Derived MHD parameters: global quantities of an equilibrium

Global quantities computed from a reconstructed equilibrium. The DD-defined betas, l_i3 and W_MHD are written to equilibrium.global_quantities; the descriptor set and the edge-q proxies are returned with their derivation records. Two poloidal betas exist on purpose: the DD leaf and the circumference form EFIT reports.

![Derived MHD parameters: global quantities of an equilibrium]({{ '/assets/diagrams/derived_mhd_parameters.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Magnetic equilibrium | reconstructed | $p(\psi),\ V(\psi),\ \psi(R, Z),\ I_p$ |  | `equilibrium.time_slice[:].{profiles_1d.{pressure, volume}, profiles_2d, boundary}` |
| Plasma current | measured | $I_p(t)$ |  | `magnetics.ip[0].data` |
| Toroidal field | measured | $R_0 B_0\ [\mathrm{T\,m}]$ |  | `tf.b_field_tor_vacuum_r.data` |
| Reference radius and field | model choice / convention (enters Volume and surface integrals) | $R_0:\ \mathtt{tf.r0}\ \mathrm{when\ the\ stored}\ r_0\ \mathrm{is\ corrupt},\ B_0 = \mathtt{b0}$ | `vaft.omas.update.resolve_reference_major_radius` | `{equilibrium.vacuum_toroidal_field.r0, equilibrium.vacuum_toroidal_field.b0, tf.r0}` |
| Volume and surface integrals | derived | $\int p\,dV\ \mathrm{(trapezoid\ over}\ V(\psi)), \int B_p^2\,dV,\ L_{\mathrm{pol}}\ \mathrm{from\ the\ surface\ traces}$ | `vaft.process.equilibrium.flux_surface_quantities` |  |
| Global descriptors | derived | $\kappa,\ \delta,\ V,\ \beta_t,\ \beta_N,\ q_{95},\ \mathrm{virial}\ l_i, \mathrm{each\ a\ DerivedValue\ with\ its\ record}$ | `vaft.process.equilibrium.derive_global_descriptors` | **IMAS mapping TODO:** returned, not written |
| Edge safety-factor proxies | derived | $q_{95}^{\mathrm{est}},\ q^*_{\mathrm{Menard}},\ q^*_{\mathrm{Freidberg}},\ I_N, \mathrm{source:\ equilibrium\ \|\ magnetics}$ | `vaft.omas.edge_q.edge_q_estimate` | **IMAS mapping TODO:** returned (EdgeQEstimate), not written |
| Machine default shape | model assumption / prior (enters Edge safety-factor proxies) | $a,\ R_0,\ \kappa,\ \delta\ \mathrm{from\ vest.yaml\ without\ an\ equilibrium}$ | `vaft.machine_mapping.edge_q_estimate.vest_edge_q_estimate_policy` |  |
| Poloidal beta (DD) | standardized IMAS |  | `vaft.omas.update.update_equilibrium_global_quantities_beta_li` | `equilibrium.time_slice[:].global_quantities.beta_pol` |
| Toroidal beta | standardized IMAS |  | `vaft.omas.update.update_equilibrium_global_quantities_beta_li` | `equilibrium.time_slice[:].global_quantities.beta_tor` |
| Internal inductance | standardized IMAS |  | `vaft.omas.update.update_equilibrium_global_quantities_beta_li` | `equilibrium.time_slice[:].global_quantities.li_3` |
| Normalized beta | standardized IMAS | $\beta_N\ [-]$ | `vaft.omas.update.update_equilibrium_global_quantities_beta_li` | `equilibrium.time_slice[:].global_quantities.beta_normal` |
| Stored energy | standardized IMAS | $W_{\mathrm{MHD}}\ [\mathrm{J}]\ \mathrm{from\ the\ reconstructed}\ p$ | `vaft.omas.update.update_equilibrium_stored_energy` | `equilibrium.time_slice[:].global_quantities.energy_mhd` |

Follow-up TODOs (implementation or IMAS mapping):

- beta_pol holds the DD definition; EFIT normalizes by the LCFS-circumference field instead and differs by 26% on the packaged reference (#318). derive_global_descriptors reports the boundary-average form as beta_p_boundary_average; the DD leaf is not matched to OMFIT.
- equilibrium.vacuum_toroidal_field.r0 is corrupt on the VEST database and b0 drifts within a shot (#325); R_0 is replaced by tf.r0, loudly, and b0 is used as stored.
- beta_tor with the stored b0 does not reproduce the OMFIT reference (ratio 1.041); the reference field is unidentified (#238).
- li_3 is the ITER/Jackson third definition: the DD documents no formula for it.
- energy_mhd is (3/2) int p dV of the reconstructed pressure: a reconstruction-derived energy, not a kinetic measurement.
- The global descriptors and the edge-q proxies are returned, not written to equilibrium or summary.
- edge_q_estimate's equilibrium source takes R_0 B_0 from the stored vacuum_toroidal_field.r0 * b0, not from resolve_reference_major_radius; the magnetics source takes it from tf.

