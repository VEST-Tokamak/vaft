### Machine model and shot history: one shot number selects the machine

The shot number is the only key. It selects the machine era (PF and wall geometry), each diagnostic's revision (wiring, gains, baseline windows) and the shot-log record; the static machine description is built once per era and the processing era is reported per diagnostic.

![Machine model and shot history: one shot number selects the machine]({{ '/assets/diagrams/machine_model_history.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Shot number | measured | $s$ |  | `dataset_description.data_entry.pulse` |
| Machine era | machine geometry / static data | $\mathrm{PF\ 1906\ /\ 2507},\ \mathrm{wall\ 1512\ /\ 2409}$ | `vaft.omas.vest_upstream.machine_era_for_shot` |  |
| Diagnostic revisions | machine geometry / static data | $\mathrm{from\_shot} \le s \le \mathrm{to\_shot}, \mathrm{wiring,\ gain,\ baseline}$ | `vaft.machine_mapping.utils.resolve_vest_diagnostic` |  |
| Shot log | measured | $\mathrm{set\ points,\ gas,\ timing}$ | `vaft.machine_mapping.pulse_schedule.mapping.pulse_schedule` | `pulse_schedule` |
| IMAS sign and angle conventions | model choice / convention (enters Static machine description) | $\phi = (-30^\circ\,h) \bmod 360^\circ, \mathrm{discharge\ sign\ contract}$ | `vaft.machine_mapping.registry.port_phi` |  |
| Static machine description | standardized IMAS | $\mathrm{geometry},\ M_{ij},\ \mathrm{sensor\ positions}$ | `vaft.omas.vest_upstream.build_static_ods` | `{wall | pf_active | pf_passive | em_coupling | magnetics | tf}` |
| Processing era per diagnostic | derived | $\mathrm{calibration\ lineage}$ | `vaft.machine_mapping.provenance.vest_processing_provenance` | **IMAS mapping TODO:** returned as a dict; not written to an IDS |

Follow-up TODOs (implementation or IMAS mapping):

- The VEST COCOS index is not resolved yet (vaft.machine_mapping.conventions.equilibrium_orientation_is_resolved); the discharge sign contract stands in for it.
- The shot-log mapper writes pulse_schedule when called (vaft shotlog CLI) but build_diagnostics_ods does not call it.
- Wall and limiter history is the era table only; there is no per-component calibration lineage.
- There is no single shot-to-machine object: era, revisions and provenance are separate lookups.
- The static description is built per era, not per shot: PF, passive structure and coupling at the era's reference shot, magnetics and TF as the un-gated inventory. Per-shot wiring and revisions apply when the diagnostics IDS is built.

