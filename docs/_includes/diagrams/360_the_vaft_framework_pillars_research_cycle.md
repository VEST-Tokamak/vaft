## The VAFT framework: pillars, research cycle, managed pipeline, provenance

These diagrams describe what VAFT is and how scientific data moves through it. They work at the level of
scientific capabilities, not deployment: no storage backend, endpoint, path or module name appears in them, and
a test enforces this. The README uses the four pillars, the research cycle and the managed pipeline.
The [Design principles and methodological foundations]({{ '/reference/design-principles/' | relative_url }})
guide extends the compact scientific-infrastructure principles diagram with two
documentation-level Mermaid diagrams: an expanded overview and a distinct, explicitly
qualified intellectual-lineage map. It also links each principle to source-level evidence.
The versioned SVG below is intentionally retained as the compact canonical API diagram.

```python
vaft.diagram.vaft_four_pillars()
vaft.diagram.fusion_science_knowledge_lifecycle()
vaft.diagram.scientific_workflow()
vaft.diagram.interoperability_layers()
vaft.diagram.scientific_provenance_chain()
vaft.diagram.plasma_state_provenance()
vaft.diagram.scientific_infrastructure_principles()
vaft.diagram.machine_agnostic_architecture()
vaft.diagram.experiment_modeling_theory_data_network()   # "point_to_point", "common_model", "equilibrium"
vaft.diagram.integrated_scientific_framework()           # domain=None or "equilibrium"
vaft.diagram.integration_paradigms_lineage()
vaft.diagram.human_ai_interface()
vaft.diagram.machine_research_archive()
```

| Diagram | Concept |
| --- | --- |
| `vaft_four_pillars` | Four capabilities at one level: the Standardized Data Interface, the Traceable & Reproducible Pipeline, the FAIR Scientific Data Repository and the Machine Knowledge Archive. They sit under the purpose (integrate fusion experiment, modelling, data and knowledge, so that plasma states are findable, comparable, reproducible and testable) and stand on the shared design principles. VEST is labelled as the reference implementation, not the foundation |
| `fusion_science_knowledge_lifecycle` | A research-learning cycle: Experiment → Machine Description & Raw Data → Data Processing & Qualification → Modelling & Analysis → Physical Interpretation → Comparison & Synthesis → Discovery & New Questions → Experiment. New questions return only to the experiment |
| `scientific_workflow` | A managed pipeline. Heterogeneous machine and experimental sources feed ingestion and orchestration, then diagnostic processing → equilibrium reconstruction and profile fitting → interpretive simulation, all reading and writing the standardized scientific state held in the Common Data Model (IMAS). Configuration and description, provenance and versioning, and V&V with quality assessment cut across it, and V&V feeds back to the configurations. The product is qualified, analysis-ready data |
| `interoperability_layers` | From machine to scientific workflows in both directions, through the native representation, validation/standardization, the Common Data Model (IMAS) and the IMAS database. Native artifacts are stored alongside the standard (the dashed path) |
| `scientific_provenance_chain` | An example tokamak analysis chain: raw signal → processed data → equilibrium reconstruction and profile fitting → derived physics quantities → analysis and visualization. Versioned inputs and configurations are kept apart from the cross-cutting quality metadata |
| `plasma_state_provenance` | The information layers of one plasma state (Tutorial 03): measured quantities ($I_p$, magnetics, diamagnetic flux, Thomson and charge-exchange profiles) and assumed priors (profile model, weights and uncertainties, $Z_\mathrm{eff}$, boundary conditions) both enter the reconstruction or fit, whose fields and profiles feed the derived descriptors ($\kappa$, $\delta$, $q_{95}$, $\beta$, $\ell_i$, pressures, $\nu^*$, $\rho^*$, $a/L_T$). A derived number is never itself a measurement |
| `scientific_infrastructure_principles` | Compact foundations diagram: FAIR, W3C PROV and TRUST beside fusion-community V&V, integrated modelling and multi-machine requirements, with no one-to-one ancestry or compliance claim. The [expanded principles and lineage diagrams]({{ '/reference/design-principles/' | relative_url }}) additionally explain FAIR4RS, workflow FAIRness, semantic interoperability, born-readable findings and knowledge stewardship without overloading this API figure |
| `machine_agnostic_architecture` | Theory, experiment, modelling and simulation, and data-driven methods share one scientific framework and one Common Data Model (IMAS), which holds design, experimental and simulation data and is stored in the IMAS database. Machine-specific data access and mapping absorbs device differences, so the same architecture serves existing fusion experiments and future devices and reactor concepts. No device is named |
| `experiment_modeling_theory_data_network` | A three-step argument for a common data model. Point to point needs $N(N-1)/2$ pairwise adapters, and a new mode needs $N-1$ more. The Common Data Model (IMAS) needs $N$ adapters, and a new mode needs one. The IMAS equilibrium IDS, a standardized equilibrium representation, then serves as a tokamak example with representative routes and references |
| `integrated_scientific_framework` | The common-model network one level up. The same four research modes and Common Data Model (IMAS), placed exactly as in the network, sit inside an Integrated Framework boundary, and the shared state feeds one Analysis node. The Common Data Model is the shared representation; the framework connects, runs, compares and reproduces research through it; analysis is the scientific use. With `domain="equilibrium"` the routes and the IMAS equilibrium IDS return, and the analysis reads MHD parameters, plasma shape and operational space. These are equilibrium-derived descriptors; stability codes such as DCON and RDCON are downstream models and stay out |
| `integration_paradigms_lineage` | Steps 1–3 of the progression below in one row: pairwise coupling of the four research modes ($N(N-1)/2$ possible undirected interfaces, OMFIT as a representative conceptual precedent rather than its literal software topology), the same modes around the Common Data Model (IMAS), with the IMAS Data Dictionary as the precedent for a shared semantic representation, and `integrated_scientific_framework()` unchanged. The panels are the three figures reused, so the modes stand on one row. It compares paradigms; it does not claim that OMFIT evolved into IMAS or VAFT, and no arrow joins the panels |
| `human_ai_interface` | Three layers: actors, shared access interfaces and one backend. Human researchers and AI agents collaborate through the Python API, CLI, GUI, repository and docs, and MCP (planned). The interface layer reaches the framework and the IMAS database through one common connection |
| `machine_research_archive` | VEST's institutional and scientific memory since 2012: machine history, research on VEST and research knowledge feed one living archive, which new analyses and research build on. No dates are drawn beyond the start of operation |

![The four pillars of VAFT]({{ '/assets/diagrams/vaft_four_pillars.svg' | relative_url }})

The four pillars, the research cycle, the managed pipeline and the human-AI interface carry
[semantic pictograms](#semantic-pictograms), one symbol per concept:

| Figure | Concept → symbol |
| --- | --- |
| `vaft_four_pillars` | interface → `interface`, pipeline → `workflow`, repository → `database`, archive → `archive` (a common row above each title) |
| `human_ai_interface` | human researchers → `researcher`, AI agents → `ai_agent`, Python API → `code`, CLI → `terminal`, GUI → `monitor`, repository & docs → `repository`, MCP → `integration`, muted and dashed because it is planned |
| `fusion_science_knowledge_lifecycle` | seven distinct symbols: `experiment`, `signal`, `processing`, `computation`, `analysis`, `comparison`, `discovery` |
| `scientific_workflow` | machine sources → `tokamak`; diagnostic processing → `processing`, reconstruction → `reconstruction`, interpretive simulation → `computation`, V&V → `validation` |

The symbols name a kind of activity or component only. They do not mark anything as implemented or
validated, and the labels stay authoritative.

![Research-learning cycle]({{ '/assets/diagrams/fusion_science_knowledge_lifecycle.svg' | relative_url }})
![Managed scientific processing pipeline]({{ '/assets/diagrams/scientific_workflow.svg' | relative_url }})
![Interoperability layers]({{ '/assets/diagrams/interoperability_layers.svg' | relative_url }})
![Scientific provenance chain]({{ '/assets/diagrams/scientific_provenance_chain.svg' | relative_url }})
![Plasma state provenance]({{ '/assets/diagrams/plasma_state_provenance.svg' | relative_url }})
![Principles for scientific infrastructure]({{ '/assets/diagrams/scientific_infrastructure_principles.svg' | relative_url }})

For the expanded principles map, the new intellectual-lineage diagram, and the
implementation-evidence matrix, see [Methodological foundations]({{ '/reference/design-principles/' | relative_url }}).

![Machine-agnostic architecture]({{ '/assets/diagrams/machine_agnostic_architecture.svg' | relative_url }})
![Without a common model]({{ '/assets/diagrams/experiment_modeling_theory_data_network_point_to_point.svg' | relative_url }})
![With a common model]({{ '/assets/diagrams/experiment_modeling_theory_data_network.svg' | relative_url }})
![The IMAS equilibrium as a common model]({{ '/assets/diagrams/experiment_modeling_theory_data_network_equilibrium.svg' | relative_url }})
![Integrated scientific framework]({{ '/assets/diagrams/integrated_scientific_framework.svg' | relative_url }})
![Integrated scientific framework: equilibrium]({{ '/assets/diagrams/integrated_scientific_framework_equilibrium.svg' | relative_url }})
![Integration paradigms: pairwise, common data model, integrated framework]({{ '/assets/diagrams/integration_paradigms_lineage.svg' | relative_url }})
![Human-AI collaborative access]({{ '/assets/diagrams/human_ai_interface.svg' | relative_url }})
![Machine and research archive]({{ '/assets/diagrams/machine_research_archive.svg' | relative_url }})

The interoperability figures read as one progression, from data interoperability through scientific
integration to infrastructure and implementation. The four nodes of the network and framework figures are
research modes, not physics domains;
[Research domains]({{ '/reference/research-domains/' | relative_url }}) sets out how the two classifications
cross:

1. pairwise interfaces, `experiment_modeling_theory_data_network("point_to_point")`;
2. a shared scientific representation, `experiment_modeling_theory_data_network("common_model")`;
3. an integrated scientific framework, `integrated_scientific_framework()`, and its equilibrium example,
   `integrated_scientific_framework(domain="equilibrium")`. Steps 1–3 side by side are
   `integration_paradigms_lineage()`;
4. the broader research infrastructure, `experimental_research_infrastructure()`;
5. the managed workflow, `scientific_workflow()`;
6. the VEST implementation, `vest_data_platform()`.

The pillar names are the four README sections.
The diagrams are built from the concept primitives in `vaft.diagram._concept`: `box`, `connector`, `band`,
and `database`, a drum drawn as polylines. They use the `concept …` and `connector …` styles of the template.

