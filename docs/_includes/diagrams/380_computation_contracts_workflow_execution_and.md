## Computation contracts, workflow execution and provenance

How one computation, one workflow and one run are recorded. These figures sit one level below
`scientific_workflow`, `scientific_provenance_chain`, `scientific_credibility` and `external_code_integration`,
which stay the higher-level references. They share one grammar: a solid arrow carries scientific data, a dashed
arrow configuration or metadata, a dotted arrow a provenance or evidence reference, and a dashed box is planned.
Each edge's meaning is recorded in `Diagram.model["edges"]`; each node records its implementation status
(`model["status"]`), and each node that stands for code cites the source it was drawn from (`model["evidence"]`, a
qualified name in a Python source, a line in a Snakefile), while generic placeholders are listed in `model["generic"]`. A test
resolves every citation by name, so a renamed or removed definition fails it.

```python
vaft.diagram.scientific_computation_contract()
vaft.diagram.workflow_specification_and_run()
vaft.diagram.computation_record_layers()
vaft.diagram.imas_scientific_workflow_example()
```

| Diagram | Concept |
| --- | --- |
| `scientific_computation_contract` | One computation's scientific inputs (IDS or ODS, or typed data such as arrays, GEQDSK and k-files) and outputs: a standardized IDS or ODS subset beside the native and typed results that keep the solver-specific science. The scientific configuration (assumptions, model and numerical choices, units and conventions: what changes the result) and the execution settings (executable, backend and resources, timeout: what does not) arrive separately; the configuration may travel as the IDS `code.parameters` string. Execution settings stay out of the configuration hash; the code version is recorded beside it, as part of the run's identity. The execution record is separate metadata, kept per adapter today. Not every Process or Code reads or writes IDS |
| `workflow_specification_and_run` | One specification (identity and version, components and dependencies, I/O expectations, parameter definitions) instantiated by an orchestrator (Snakemake or Python) into many runs. Each run leaves scientific outputs (scientific data) and, as part of its record, logs and structured provenance: three different artifact classes. No record yet links a run to the workflow definition's identity (replication records carry only the VAFT package version), so that reference is drawn fainter as planned (`model["planned_edges"]`) |
| `computation_record_layers` | What one run leaves behind, in three layers kept apart: scientific identity (input and content digests, code version, configuration, conventions; each digest states its scope; partial, since some adapters hash their configuration (EFIT, GACODE, TokaMaker, MITIM) and others do not), observed execution (backend, job ID, runtime and resources, exit status as the execution-success precondition, logs; nondeterministic and kept out of the identity; recorded per adapter, not yet persisted uniformly (Open: #1019, uniform execution-record persistence)) and scientific assessment (convergence, uncertainty, physical checks, advisory applicability, validation: separate axes, not one score) |
| `imas_scientific_workflow_example` | The routine pipeline's EFIT → CHEASE → MHD-stability chain as implemented. Mapping and processing (diagnostics, eddy currents) give the input IDSs: magnetics, pf_active and the vacuum toroidal field, pf_passive from the eddy stage, the diamagnetic flux when present. The constraints stage reads them into `equilibrium.constraints`, and k-files are written from those with the EFIT scientific configuration; EFIT reads the k-files (geometry through the Green table, recorded apart from the scientific SHA-256), writes native g-files, and an equilibrium IDS is built from its outputs. CHEASE reads the native g-files, not the IDS; the stability codes read the refined g-files, and each IDS product is built from native files (`mhd_linear`, with `ntms` when RDCON or STRIDE fill it and `coils_non_axisymmetric` from ideal GPEC). The recorded digests (EFIT g-file SHA-256, CHEASE input/output SHA-256, stability `input_equilibrium_sha256`) feed `verify_chain`, a library check not yet wired into the pipeline. Each stage also leaves sidecar records that are not scientific IDS |

There is no separate single-run qualification figure:
`scientific_credibility(organization="integrated")` already draws independent assessment axes ending in a
profile rather than one score, and the assessment layer of `computation_record_layers` carries the single-run
view.

![Scientific computation contract]({{ '/assets/diagrams/scientific_computation_contract.svg' | relative_url }})
![Workflow specification and runs]({{ '/assets/diagrams/workflow_specification_and_run.svg' | relative_url }})
![Computation record layers]({{ '/assets/diagrams/computation_record_layers.svg' | relative_url }})
![IMAS/VAFT scientific workflow example]({{ '/assets/diagrams/imas_scientific_workflow_example.svg' | relative_url }})

