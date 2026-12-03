### Quality and validation: measurements against references to evidence

Three separate kinds of evidence: per-sample source validity (written to the IDS validity nodes), agreement with the vacuum model before the plasma (a report), and equilibrium fit quality turned into a slice class. Model disagreement never sets a channel's validity.

![Quality and validation: measurements against references to evidence]({{ '/assets/diagrams/quality_validation.svg' | relative_url }})

| Node | Kind | Variables | API | IDS |
| --- | --- | --- | --- | --- |
| Processed magnetics | measured | $m_i(t)$ |  | `magnetics.{flux_loop, b_field_pol_probe, ip}` |
| Synthetic vacuum magnetics | derived | $\hat m_i = m_{\mathrm{coil}} + m_{\mathrm{eddy}}$ | `vaft.omas.vacuum_magnetics.synthetic_vacuum_magnetics` |  |
| Magnetic equilibrium | reconstructed | $\psi(R, Z),\ \chi^2$ |  | `equilibrium.time_slice[:]` |
| Source validity checks | derived | $\mathrm{per\ sample,\ per\ channel}$ | `vaft.validation.magnetics.validate_magnetics_signals` |  |
| Residual metrics | derived | $m_i - \hat m_i:\ \mathrm{RMS},\ \mathrm{correlation}$ | `vaft.omas.vacuum_magnetics.vacuum_magnetics_metrics` |  |
| Fit and convergence quality | derived | $\chi^2_\nu,\ \mathrm{residual\ bias},\ \mathrm{convergence}$ | `vaft.omas.efit_quality.efit_quality_metrics` |  |
| Channel validity | standardized IMAS | $0\ \mathrm{valid},\ 1\ \mathrm{flagged},\ -2\ \mathrm{rejected}$ | `vaft.validation.imas.write_validity` | `magnetics.{flux_loop[:].flux | b_field_pol_probe[:].field | ip[:]}.validity_timed` |
| Vacuum-model quality gate | derived | $\mathrm{pass\ /\ fail\ per\ sensor\ group}$ | `vaft.omas.vacuum_magnetics.quality_gate` | **IMAS mapping TODO:** a report; not written to an IDS |
| Slice quality class | derived | $\mathrm{good\ /\ admissible\ /\ unreconstructible}$ | `vaft.validation.equilibrium_quality.equilibrium_quality_table` | **IMAS mapping TODO:** a table; not written to an IDS |
| Acceptance criteria | model choice / convention (enters Slice quality class) | $\mathrm{versioned\ thresholds}$ |  |  |

Follow-up TODOs (implementation or IMAS mapping):

- Only source validity reaches IMAS; model-agreement and fit-quality metrics are returned as dicts and tables in the stage manifests.
- Flux-loop agreement with the vacuum model is report-only by default; only source validity can reject a loop.
- The vacuum check covers the pre-plasma window only; there is no plasma-phase synthetic magnetics check outside the EFIT residuals.

