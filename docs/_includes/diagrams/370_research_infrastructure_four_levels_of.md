## Research infrastructure: four levels of integration, the community and ownership

Why VAFT is built the way it is, in four levels. Each level is a pair of figures
from one builder: `organization="fragmented"` draws the problem and `organization="integrated"` the
architecture that answers it. The pair grammar is shared:

- the fragmented figure draws research paths as dashed silos, joined only by red, dashed ad-hoc links (level 3
  is one chain of steps instead, with the evidence each step loses beneath it);
- the integrated figure draws the same entities around the shared layer that replaces those links;
- both carry the level tag at the top left and numbered notes at the bottom, set as columns of text. The
  fragmented figure lists what goes wrong, each in plain words with its technical term and, where there is
  one, a reference: ^n plain words *(technical term)* [reference]. The integrated figure lists what answers
  each one, under the same number;
- the numbers are cited like footnotes, as a grey superscript after the text they belong to. In the figure
  they mark where a symptom arises and which part of the architecture answers it, and they run in the order
  the problem figure cites them.

```python
vaft.diagram.scientific_representation("fragmented")             # level 1
vaft.diagram.scientific_representation()                         # "integrated" is the default
vaft.diagram.experimental_research_infrastructure("fragmented")  # level 2
vaft.diagram.scientific_credibility("fragmented")                # level 3
vaft.diagram.research_modality_architecture("fragmented")        # level 4
vaft.diagram.fusion_research_ecosystem()                         # "full" or "presentation"
vaft.diagram.scientific_ownership_architecture()                 # scientific ownership
```

Read in order, the figures make one argument. A Common Data Model answers the representation problem
(`experiment_modeling_theory_data_network`). It is not enough on its own: a research infrastructure also
needs a FAIR repository and a research framework. Reproducibility is not enough either: a result also needs
traceable justification. The same science must then serve every researcher, interface and environment. The
managed pipeline is `scientific_workflow`, and the VEST implementation is `vest_data_platform`.

| Level | Question | Without | With |
| --- | --- | --- | --- |
| 1 Representation | What does this information mean? | One quantity held five ways, and each of four layers fragments on its own: the spoken term ("Ip", "plasma current"), the stored name (a DAQ channel, a NetCDF variable, a struct field), the structure and the encoding. Stored names are mapped pairwise by hand | Format and structure mappings feed the Common Data Model (IMAS), which owns meaning. Taxonomy, strict aliases and discovery connect researchers and agents to it. Storage and access (local or remote; eager, lazy, partial, cached) sit beside it |
| 2 Infrastructure | How is a state produced, stored and reused? | Five silos, each running source → ad-hoc step → activity with private calibration copies; the reconstruction is copied by hand into other paths | Sources and activities meet only in three complementary capabilities: the Common Data Model, the FAIR Scientific Data Repository and the Research Framework |
| 3 Credibility | Why should this result be trusted for this use? | Locally reasonable steps lose evidence, ending in an apparently precise result. Twelve losses, each with a plain label and the literature term (parametric entanglement, fortuitous agreement, primacy hierarchy, domain of applicability, ...) | Provenance, uncertainty and assumptions feed one credibility and traceability structure, which verification, validation and sensitivity examine. The assessment is a profile, not a score, and yields a qualified scientific state |
| 4 Modality & portability | Can every researcher, language and environment use the same science? | The science is copied into a GUI, a notebook, a MATLAB workflow and HPC scripts, and AI gets no capability interface | Sibling interfaces (Python, Jupyter, CLI, GUI, documentation, MCP for agents) sit over shared public APIs and one modular core. Below it are language and runtime interoperability (MATLAB and Julia bindings marked as future) and portable execution. The versioned lifecycle runs beside them |

The figures keep several distinctions visible, and the tests check them:

- HDF5 is a serialization format, not the scientific model. The level-1 figure shows it only as one
  encoding beside NetCDF, MATLAB files and native outputs, and names no storage service;
- provenance is not validity, numerical verification is not physical applicability, and a surrogate's
  training domain is checked apart from its physics model;
- GUI, CLI and MCP are interfaces, never part of the core;
- external solvers keep their own platform limits.

`fusion_research_ecosystem` asks a different question: who does fusion research, what they do, and which
shared scientific states connect it. The `"full"` figure shows research roles a person may combine,
with graduate researchers and learners across every activity. Planning leads to a planned shot and a planned
simulation run. Experiment and simulation are parallel, epistemically distinct producers. Comparison,
validation and synthesis yield qualified states and feed new questions back to planning. Knowledge is
preserved and transferred, and the states serve generic research contexts; only the reference
implementation, VEST, is named. The `"presentation"` figure is a one-slide projection of the same model,
with shared scientific states feeding experimental planning and operation, physics interpretation and
discovery, and modelling, prediction and validation. Curved arrows show exchange between neighbouring uses;
they do not prescribe a fixed sequence. A test checks that its roles, verbs, states and uses map back to
the detailed figure's roles, activities and states.

`scientific_ownership_architecture` shows where scientific logic lives as research software matures.
Research groups Studies by membership, not by execution order, and neither executes anything. A workflow or
notebook composes computation and matures reusable logic out of itself. Data and the database, and Formula,
Process, Code and learned models, produce results and evidence. Validation interprets that evidence, and an
optional use policy decides what a workflow does about it. The Actor contract is an optional overlay, off
every edge. The graduation rule promotes matured logic by meaning. [Computational
layers]({{ '/reference/computational-layers/' | relative_url }}) is the zoomed view of the computation band, and
[Scientific architecture]({{ '/reference/scientific-architecture/' | relative_url }}) uses this figure as VAFT's
normative architecture.

Some elements these figures draw are architecture, not yet code: the Study and Research units (Open: #1165,
#1170), the optional Actor overlay (Open: #1077), and production publication of versioned learned models
(Open: #669).

References for the terminology in the level-3 and community figures:

- R. Fischer and A. Dinklage, Integrated data analysis of fusion diagnostics by means of the Bayesian
  probability theory, Rev. Sci. Instrum. 75, 4237 (2004): data inconsistency, parametric entanglement,
  diagnostic interdependencies, complex error propagation.
- P. W. Terry et al., Validation in fusion research: towards guidelines and best practices, Phys. Plasmas 15,
  062503 (2008): qualification, fortuitous agreement, primacy hierarchy.
- M. Greenwald, Verification and validation for magnetic fusion, Phys. Plasmas 17, 058101 (2010).
- W3C, PROV-DM: the PROV data model, W3C Recommendation (2013).
- M. D. Wilkinson et al., The FAIR guiding principles for scientific data management and stewardship,
  Sci. Data 3, 160018 (2016).
- D. Lin et al., The TRUST principles for digital repositories, Sci. Data 7, 144 (2020).
- F. Imbeaux et al., Design and first applications of the ITER integrated modelling & analysis suite,
  Nucl. Fusion 55, 123006 (2015).
- ITER Organization, ITER Research Plan within the Staged Approach, ITR-18-03 (2018).
- ITER Physics Basis, Nucl. Fusion 39, 2137 (1999); Progress in the ITER Physics Basis, Nucl. Fusion 47, S1 (2007).

![Fragmented scientific representation]({{ '/assets/diagrams/scientific_representation_fragmented.svg' | relative_url }})
![One scientific meaning, many representations and names]({{ '/assets/diagrams/scientific_representation.svg' | relative_url }})
![Fragmented experimental research]({{ '/assets/diagrams/experimental_research_infrastructure_fragmented.svg' | relative_url }})
![Integrated research infrastructure]({{ '/assets/diagrams/experimental_research_infrastructure.svg' | relative_url }})

Both infrastructure figures mark each source with the same [semantic pictogram](#semantic-pictograms):
DAQ signals → `signal`, machine database → `database`, diagnostic files → `file`,
machine geometry → `tokamak`, operation & maintenance records → `history`, calibration &
configuration → `parameters`. Only the integrated figure has the last one as a source, because the
fragmented figure keeps calibration as private copies.

![Unqualified scientific inference]({{ '/assets/diagrams/scientific_credibility_fragmented.svg' | relative_url }})
![Qualified scientific state]({{ '/assets/diagrams/scientific_credibility.svg' | relative_url }})
![Locked-in research software]({{ '/assets/diagrams/research_modality_architecture_fragmented.svg' | relative_url }})
![One modular scientific core, many ways to research]({{ '/assets/diagrams/research_modality_architecture.svg' | relative_url }})
![The fusion-research ecosystem]({{ '/assets/diagrams/fusion_research_ecosystem.svg' | relative_url }})
![Connecting the activities of fusion research]({{ '/assets/diagrams/fusion_research_ecosystem_presentation.svg' | relative_url }})

The four concept figures embedded in the README and guides carry a few
[semantic pictograms](#semantic-pictograms), placed where they help a reader tell kinds of
things apart and left out elsewhere:

| Figure | Concept → symbol | Deliberately without |
| --- | --- | --- |
| `fusion_research_ecosystem(detail="presentation")` | experiment & engineering → `tokamak`, theory & modelling → `model`, data, AI & software → `computation` | the `full` rendering, the activities, states and uses |
| `scientific_provenance_chain` | raw signal → `signal`, processed data → `processing`, reconstruction & profile fitting → `reconstruction`, derived quantities → `calculation`, analysis → `analysis` | quality and versioned metadata: provenance is not validation |
| `external_code_integration` | upstream project → `source_code`, installation → `package`, adapter → `adapter`, local → `laptop`, Slurm → `cluster`, native result → `output_file`, standardized state → `standardized` | obtain, provenance, environment resolution, mapping |
| `machine_research_archive` | machine history → `tokamak`, research on VEST → `experiment`, research knowledge → `library` | individual entries |

A symbol never claims that a capability is implemented or a product is validated. The upstream
versus VAFT ownership brackets, the execution routes and the mapping step keep their labels.

![Scientific ownership and maturation]({{ '/assets/diagrams/scientific_ownership_architecture.svg' | relative_url }})

The content is the data at the top of each section of `vaft.diagram._research_concepts` (`INFRA_*`,
`CREDIBILITY_*`, `MODALITY_*`, `REPRESENTATION_*`, `ECOSYSTEM_*`, `PRESENTATION_*`, `OWNERSHIP_*`), so a
figure is changed by editing data.

