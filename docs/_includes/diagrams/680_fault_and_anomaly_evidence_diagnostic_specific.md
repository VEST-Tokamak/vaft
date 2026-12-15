### Fault and anomaly evidence: diagnostic-specific checks

There is no single anomaly model: each diagnostic has its own checks. Magnetics separate hard faults from soft flags and honour the recorded fault list; the Rogowski coil has a square-wave test; clipped PF, diamagnetic and TF records are repaired over the clipped interval; H-alpha channels are screened before they time the plasma.

![Fault and anomaly evidence: diagnostic-specific checks]({{ '/assets/diagrams/fault_anomaly_detection.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Processed channels | measured | $x_i(t)$ |  | `{magnetics | pf_active | tf | spectrometer_uv}` |
| Recorded faults | machine geometry / static data (enters Magnetics channel checks) | $(\mathrm{kind},\ i) \rightarrow \mathrm{reason}$ | `vaft.machine_mapping.magnetics.known_magnetics_faults` |  |
| Magnetics channel checks | derived | $\mathrm{hard:\ non\text{-}finite,\ flatline,\ magnitude,\ outlier},\mathrm{soft:\ spike,\ offset\ jump,\ drift,\ noise}$ | `vaft.validation.magnetics.validate_magnetics_signals` |  |
| Rogowski square-wave test | derived | $I_p(t)\ \mathrm{shape}$ | `vaft.validation.plasma_current.assess_plasma_rogowski` |  |
| Clipping detection | derived | $\mathrm{PF,\ diamagnetic,\ TF}$ | `vaft.process.signal_processing.detect_clipped_samples` |  |
| H-alpha usability | derived | $\mathrm{finite,\ not\ railed,\ live\ baseline}$ | `vaft.omas.plasma_timing.halpha_usability` |  |
| Channel validity | standardized IMAS | $0,\ 1,\ -2$ | `vaft.validation.magnetics.project_validity` | `magnetics.{flux_loop[:].flux | b_field_pol_probe[:].field | ip[:]}.validity_timed` |
| Plasma-current Rogowski validity | standardized IMAS | $\mathrm{one\ value\ per\ record}$ |  | `magnetics.rogowski_coil[0].current.validity` |
| Repaired interval | derived | $x_i(t)\ \mathrm{across\ the\ clipped\ samples}$ | `vaft.process.signal_processing.repair_clipped_interval` |  |
| Light sources for timing | derived | $\mathrm{usable}\ H_\alpha\ \mathrm{channels}$ | `vaft.omas.plasma_timing.plasma_timing` |  |

Follow-up TODOs (implementation or IMAS mapping):

- No general anomaly model runs in the pipeline: vaft.process.ml provides the framework (PCA autoencoder, k-NN, one-class SVM) but no trained model ships with the package.
- The spectrometer and barometry fault registry (known_diagnostic_faults) has no pipeline consumer.
- Missing raw data marks the component unavailable or partial; it is not a per-channel fault flag.

