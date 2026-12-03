## Physics workflows: derivation, inference and solver coupling

The level-2 view below the platform overview. Each figure is drawn from one declarative
`WorkflowSpec` (`vaft.diagram._workflow`); the same record produces the figure and the table under it, and
the tests require every API and equation it names to exist on this tree. The figures follow the current
implementation: where VAFT does not yet implement the physically complete step, or has no IMAS mapping, the
node carries a red *IMAS mapping TODO* and the workflow lists its follow-up TODOs instead of drawing an
unsupported capability. Node style says how a quantity was obtained:

| Kind | Legend symbol | Meaning |
| --- | --- | --- |
| measured | `signal` | experimentally observed |
| reconstructed | `reconstruction` | the solution of an inverse problem |
| derived | `calculation` | computed deterministically from existing state |
| inferred | `inference` | estimated with a model, prior or closure |
| synthetic (assumption-completed) | `synthetic` | completed from an equilibrium and explicit assumptions with no kinetic data; never a measurement |
| model assumption / prior | `parameters` | an assumed value or prior the result depends on; drawn entering from the side |
| model choice / convention | `coordinates` | a model choice or convention (basis, sign, conductivity model, mode numbers); drawn from the side |
| machine geometry / static data | `tokamak` | static machine data: geometry, Green tables, circuits; drawn from the side |
| code input | `input_file` | a code-specific projection of the canonical state |
| solver / model | `computation` | an external or internal physical model |
| native result | `output_file` | the solver's own output, before any mapping |
| standardized IMAS | `standardized` | the IMAS / OMAS representation VAFT stores |

Each legend entry draws the kind's [semantic pictogram](#semantic-pictograms) inside its colour swatch,
followed by its label. The swatch and label stay authoritative, and the symbol never encodes implementation
status: a `computation` symbol on *solver / model* does not mean the solver runs, and `standardized`
does not mean a product passed validation. The symbols appear only in the legend, not inside the nodes.
Node-level icons were compared on `magnetic_efit`, `kinetic_efit`, `plasma_parameter_inference`,
`tokamaker_coupling` and `tglf_cgyro_local_transport`: they crowded the bold titles and equations
(*Measurement constraints*, the side inputs) and repeated what the node's style already says, so they
were not adopted.

Inputs and outputs carry their representative variables under the label, and standardized nodes their
IMAS path. A step's equation is drawn inside it: the `vaft.formula` catalog definition (`formula_equation`)
where one exists, otherwise a relation restating the expression the named API implements.

```python
vaft.diagram.plasma_parameter_inference()
vaft.diagram.romero_transformer_balance()
vaft.diagram.resistive_zeff_inference()
vaft.diagram.magnetic_efit()
vaft.diagram.kinetic_efit()
vaft.diagram.analytic_mhd_equilibrium()
vaft.diagram.chease_coupling()
vaft.diagram.tokamaker_coupling()
vaft.diagram.dcon_rdcon_stability()
vaft.diagram.gpec_plasma_response()
vaft.diagram.flare_field_line_topology()
vaft.diagram.neo_neoclassical()
vaft.diagram.tglf_cgyro_local_transport()
vaft.diagram.parameter_inference_overview()
vaft.diagram.parameter_inference_dependency_graph()
vaft.diagram.eddy_current_model()
vaft.diagram.kinetic_profile_fitting()
vaft.diagram.transport_hierarchy()
vaft.diagram.neoclassical_model_comparison()
vaft.diagram.machine_model_history()
vaft.diagram.signal_processing()
vaft.diagram.quality_validation()
vaft.diagram.fault_anomaly_detection()
vaft.diagram.shot_classification()
vaft.diagram.event_detection()
vaft.diagram.vacuum_field_proxies()
vaft.diagram.derived_mhd_parameters()
vaft.diagram.synthetic_diagnostics()
vaft.diagram.coordinate_cocos_conversions()
vaft.diagram.power_balance_confinement()
vaft.diagram.cross_domain_scientific_architecture()
vaft.diagram.cross_domain_scientific_workflows()
```

