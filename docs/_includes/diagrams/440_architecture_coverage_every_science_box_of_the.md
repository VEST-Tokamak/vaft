### Architecture coverage: every science box of the platform figure

Each science box of the platform figure (`vest_data_platform`) maps to the workflow diagrams that
draw it, or to a tracked gap. The table is generated from `vaft.diagram._architecture_coverage`, which reads
the boxes from `vaft.diagram._platform`; a test keeps it equal to the figure and requires every named diagram
to exist.

| Area | Box | Detailed diagram | Tracked gaps |
| --- | --- | --- | --- |
| Experimental data processing | Machine Model & History | `machine_model_history` | no single shot-to-machine object; VEST COCOS index unresolved |
| Experimental data processing | Signal Processing | `signal_processing` | no shared drift-correction, synchronization or integration stage |
| Experimental data processing | Quality & Validation | `quality_validation` | only source validity reaches IMAS |
| Experimental data processing | Fault & Anomaly Detection | `fault_anomaly_detection` | no general anomaly model runs in the pipeline |
| Experimental data processing | Shot Classification | `shot_classification` | the four-way physics class is not implemented (#57); no disruption labels |
| Experimental data processing | Event Detection | `event_detection` | no breakdown, flat-top, IRE, sawtooth or disruption detector |
| Reconstruction | Eddy Current Model | `eddy_current_model` | -- |
| Reconstruction | Magnetic EFIT | `magnetic_efit` | -- |
| Reconstruction | Profile Fitting | `kinetic_profile_fitting` | no joint multi-diagnostic fit (#1096) |
| Reconstruction | Plasma Parameter Inference | `plasma_parameter_inference`, `parameter_inference_overview`, `parameter_inference_dependency_graph`, `romero_transformer_balance`, `resistive_zeff_inference` | E_r and gamma_E not inferred: gamma_E = 0 is an assumption |
| Reconstruction | Kinetic EFIT | `kinetic_efit` | -- |
| Derived physics | Vacuum Field Proxies | `vacuum_field_proxies` | vacuum products are returned, not written to IMAS (no issue yet) |
| Derived physics | MHD Parameters | `derived_mhd_parameters` | two poloidal-beta definitions (#318); corrupt vacuum_toroidal_field.r0 (#325) |
| Derived physics | Synthetic Diagnostics | `synthetic_diagnostics` | no synthetic Thomson, interferometer or camera (#2046); no IMAS storage of synthetic signals (#2053) |
| Derived physics | Coordinate Conversion | `coordinate_cocos_conversions` | the stored flux-surface grid is geometric, not straight-field-line (#472) |
| Derived physics | Power Balance | `power_balance_confinement` | no measured P_rad (no bolometer); nothing written to the summary IDS (#1060, #1905) |
| Simulation | Equilibrium: Fixed Boundary (CHEASE) | `chease_coupling` | -- |
| Simulation | Equilibrium: Free Boundary (TokaMaker) | `tokamaker_coupling` | -- |
| Simulation | Equilibrium: Analytic GS (Solov'ev · Guazzotto & Freidberg) | `analytic_mhd_equilibrium` | -- |
| Simulation | Stability: Ideal (DCON) | `dcon_rdcon_stability` | -- |
| Simulation | Stability: Resistive (RDCON) | `dcon_rdcon_stability` | -- |
| Simulation | 3D Response & Topology: Plasma Response (GPEC) | `gpec_plasma_response` | -- |
| Simulation | 3D Response & Topology: Field-Line Following (FLARE) | `flare_field_line_topology` | -- |
| Simulation | Transport: Classical (Braginskii) | `transport_hierarchy` | classical transport has a private identifier.index |
| Simulation | Transport: Neoclassical (NEO / Sauter & Redl) | `transport_hierarchy`, `neo_neoclassical`, `neoclassical_model_comparison` | Sauter / Redl results have no core_transport writer |
| Simulation | Transport: Turbulent (TGLF / CGYRO) | `transport_hierarchy`, `tglf_cgyro_local_transport` | the TGLF-NN surrogate has no IMAS writer |

