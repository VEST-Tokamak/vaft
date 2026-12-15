### Shot classification: rules over derived features

A shot class is a rule applied to derived features -- the plasma window, the gauge-pressure response, the peak current -- under stated thresholds, and it records which rule decided. It is not a measurement. A separate pre-run check classifies DAQ completeness, and equilibrium slices get a phase label from their own rule.

![Shot classification: rules over derived features]({{ '/assets/diagrams/shot_classification.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Raw field inventory | measured | $\mathrm{field\ codes\ in\ the\ DAQ\ database}$ |  |  |
| Gauge pressure | measured | $p(t)$ |  | `barometry.gauge[0].pressure.data` |
| Plasma current and H-alpha | measured | $I_p(t),\ H_\alpha(t)$ |  | `magnetics.ip[0].data; spectrometer_uv` |
| Equilibrium slices | reconstructed | $I_p(t_k)$ |  | `equilibrium.time_slice[:].global_quantities.ip` |
| DAQ completeness | derived | $\mathrm{daq\_missing\ /\ raw\_incomplete}$ | `vaft.database.worker.classify.RawFieldClassifier` |  |
| Pressure response | derived | $\Delta p\ \mathrm{during\ the\ shot}$ | `vaft.omas.shot_class.pressure_response` |  |
| Plasma window | derived | $t_{\mathrm{start}},\ t_{\mathrm{end}}$ | `vaft.omas.plasma_timing.plasma_timing` |  |
| Slice phase | derived | $\mathrm{ramp\text{-}up\ /\ flat\ /\ ramp\text{-}down}:\ \mathrm{level}\ 0.9\,\|I_p\|_{\max}$ | `vaft.validation.equilibrium_regime.classify_equilibrium_regimes` |  |
| Shot class | derived | $\mathrm{Plasma\ /\ BD\ failure\ /\ Vacuum},\ \mathrm{decided\ by}$ | `vaft.omas.shot_class.shot_class` | **IMAS mapping TODO:** optionally kept in the database worker record (record_shot_class), not in an IDS |
| Default thresholds | model choice / convention (enters Shot class) | $p_{\mathrm{th}} = 10^{-2},\ I_{p,\min} = 2\ \mathrm{kA}$ |  |  |

Follow-up TODOs (implementation or IMAS mapping):

- The four-way physics class of #57 is not implemented; the class is Plasma, BD failure or Vacuum.
- There are no disruption labels and no label-provenance store; vaft.process.ml datasets take targets from the caller.
- Events passed to the slice classifier (VDE, IRE, disruption) are caller annotations, not detections.

