### Vacuum fields and startup proxies: coils and vessel, no plasma

The field of the PF coils and the vessel currents alone, evaluated from geometric Green's functions on a grid or at a point, and the breakdown proxies read from it. Everything is returned to the caller; nothing is written to an IDS except the vessel currents the evaluators solve when the ODS has none.

![Vacuum fields and startup proxies: coils and vessel, no plasma]({{ '/assets/diagrams/vacuum_field_proxies.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| PF coil currents | measured | $I_{\mathrm{PF},j}(t)$ |  | `pf_active.coil[:].current.data` |
| Toroidal field | measured | $R_0 B_0\ [\mathrm{T\,m}]$ |  | `tf.b_field_tor_vacuum_r.data` |
| Prefill pressure | measured | $p\ [\mathrm{Pa}],\ \mathrm{median\ over\ 20\ ms\ before\ the\ onset}$ | `vaft.omas.process_wrapper.compute_prefill_pressure_ods` | `barometry.gauge[:].pressure.data` |
| Launched EC power | measured | $P_{\mathrm{EC}}\ \mathrm{at\ the\ onset} \pm 1\ \mathrm{ms}$ |  | `ec_launchers.beam[0].power_launched.data` |
| Vessel loop currents | standardized IMAS | $I_{\mathrm{loop},k}(t), \mathrm{solved\ and\ written\ when}\ \mathtt{pf\_passive}\ \mathrm{has\ no\ time}$ | `vaft.omas.process_wrapper.compute_eddy_currents` | `pf_passive.{time, loop[:].current}` |
| Conductor and limiter geometry | machine geometry / static data (enters Vacuum field) | $(R, Z)\ \mathrm{of\ every\ filament},\ \mathrm{limiter\ unit\ 0}$ |  | `{pf_active.coil[:].element, pf_passive.loop[:].element, wall.description_2d[0].limiter}` |
| Vacuum field | derived | $\psi\ [\mathrm{Wb,\ not\ Wb/rad}],\ B_R,\ B_Z,\ \partial\psi/\partial t\ \mathrm{on}\ (R, Z), \mathrm{time\ snapped\ to\ a\ PF\ sample}$ | `vaft.omas.process_wrapper.compute_vacuum_field_map` |  |
| Point proxies | derived |  | `vaft.omas.process_wrapper.compute_startup_proxies_ods` |  |
| Connection length | derived | $L\ \mathrm{to\ the\ limiter,\ both\ directions},\ \le 150\ \mathrm{m\ each}$ | `vaft.omas.process_wrapper.compute_connection_length_map_ods` |  |
| Lloyd figure of merit | derived | $\|E_\phi\| = \|\partial\psi/\partial t\|/(2\pi R),\ B_\phi = R_0 B_0/R$ | `vaft.omas.process_wrapper.compute_vacuum_midplane_profiles_ods` |  |
| Lloyd breakdown margin | derived | $E_{BD}(p, L)\ \mathrm{(Lloyd)};\ \mathrm{NaN\ where}\ A p L \le 1$ | `vaft.omas.process_wrapper.compute_vacuum_midplane_profiles_ods` |  |
| Startup summary | derived | $\mathrm{point\ proxies;\ null\ area\ and\ Lloyd\ margin\ fraction\ of\ the\ map}, R_{\mathrm{ECR}}\ \mathrm{from\ the\ toroidal\ field},\ P_{\mathrm{EC}}, \mathrm{one\ flat\ dict;\ evaluated\ on\ a\ private\ copy}$ | `vaft.omas.startup_summary.startup_summary` | **IMAS mapping TODO:** maps, profiles and proxies are returned, never written to an IDS |

Follow-up TODOs (implementation or IMAS mapping):

- No vacuum field, map, proxy or breakdown margin is written to an IDS: every evaluator returns a dict, and the startup summary is a dict too.
- compute_vacuum_field_map and compute_startup_proxies_ods solve the vessel currents and store them in the caller's pf_passive when it has no time base; startup_summary avoids that by evaluating on a private copy.
- Only vacuum sources contribute (coils and vessel, no plasma); above roughly 10 kA of plasma current the map no longer describes the machine.
- The loop voltage is a model quantity from the coil and vessel flux; it is to be compared with the measured flux-loop voltage, not substituted for it.
- No empirical threshold is applied to the Lloyd figure of merit, and the startup summary does not report it: the summary counts the null area and the Lloyd margin on the 2-D map itself.
- The point proxies come from their own point response (compute_point_response_matrices_ods), not from the grid map; the two agree to about 1e-7 relative.

