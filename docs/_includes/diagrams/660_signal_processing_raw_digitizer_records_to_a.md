### Signal processing: raw digitizer records to a diagnostic IDS

A representative chain, in the order the magnetic probes use it: anti-alias low-pass on the native grid, calibration, time integration of the inductive voltage, a linear baseline over the era's leading samples, then interpolation onto the analysis grid. Other diagnostics reorder or skip steps.

![Signal processing: raw digitizer records to a diagnostic IDS]({{ '/assets/diagrams/signal_processing.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Raw digitizer record | measured | $V(t)\ \mathrm{per\ DAQ\ field}$ | `vaft.database.raw.load` |  |
| DAQ field codes | machine geometry / static data (enters Raw digitizer record) | $(\mathrm{diagnostic},\ s) \rightarrow \mathrm{field\ codes}$ | `vaft.machine_mapping.raw_daq_sources.raw_sources` |  |
| Anti-alias low-pass | derived | $\mathrm{FIR\ on\ the\ native\ fast\ grid}$ | `vaft.process.signal_processing.apply_fir_filter` |  |
| Calibration | derived |  | `vaft.machine_mapping.utils.calibrate_vest_signal` |  |
| Calibration revision | machine geometry / static data (enters Calibration) | $c,\ \mathrm{sign},\ \mathrm{baseline\ window}$ | `vaft.machine_mapping.utils.resolve_vest_diagnostic` |  |
| Time integration | derived |  | `vaft.process.magnetics.b_field_pol_probe_field` |  |
| Baseline subtraction | derived | $\mathrm{linear\ fit\ over\ the\ era's\ leading\ samples}$ | `vaft.process.signal_processing.subtract_baseline` |  |
| Resampling | derived | $t_k = t_{\mathrm{start}} + k\,\Delta t$ | `vaft.process.signal_processing.resample_to_time` |  |
| Analysis time grid | model choice / convention (enters Resampling) | $t_{\mathrm{start}},\ t_{\mathrm{end}},\ \Delta t$ | `vaft.machine_mapping.utils.resolve_diagnostics_time_policies` |  |
| Diagnostic IDS | standardized IMAS | $\psi_{\mathrm{FL}},\ B_p,\ I_p,\ I_{\mathrm{PF}}$ | `vaft.omas.vest_upstream.build_diagnostics_ods` | `{magnetics | pf_active | tf | spectrometer_uv | barometry}` |

Follow-up TODOs (implementation or IMAS mapping):

- The order is per diagnostic: PF coils subtract a baseline mean, filter, scale and align; H-alpha shifts in time and resamples with an anti-aliased resampler; flux loops integrate per radian.
- There is no drift-correction stage separate from the baseline fit, and no cross-DAQ synchronization module: each mapper applies its own time shift and interpolation.
- Integration is inline in each mapper; vaft.process has no shared integration helper.
- Thomson scattering and the interferometer read post-processed files, so this chain does not apply to them.

