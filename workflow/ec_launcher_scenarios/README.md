# VEST EC launcher scenarios for GENRAY

These cases let a study select an installation hypothesis explicitly. The
production VEST mapping continues to use its shot-resolved launcher data.
The cases live in `scenarios.yaml` beside this note and are read by
`scenarios.py` in this workflow; nothing in the installed library reads them.
The fixed 6 kW geometry they extend comes from the CAD study in
`vaft/validation/studies/ec_launcher_cad_266`.
`ec_scenario_catalog()` exposes each value's evidence status and source.
`documented` describes a value stated in a source, `derived` denotes a
conversion of a documented value, and `assumed` denotes a study choice.
Shot bounds are selection bounds. They provide no shot-by-shot RF activity
mask or absolute calibration.

| Scenario | Study shots | Selection and geometry |
| --- | --- | --- |
| `mid_6kw_relocation` | 23107–29499 | Assumed application of the later 5ML10 aperture and nominal X-mode between the relocation test and the existing provisional boundary. |
| `klystron_4mu10` | 25297–33162 | 7.875 GHz, generic CF10 inner cut (0.800 m, +0.360 m, 240°), horizontal inward ray, O or X. |
| `upper_10kw_2024` | 44261–44304 | 2.45 GHz, nominal X-mode, published height +0.980 m, generic inner wall R = 0.600 m. Select an upper CF6 port explicitly to set the nominal azimuth. |
| `klystron_7mm12_2014` | 10306–10331 | October 20, 2014 port-table snapshot, nominal 7.9 GHz and X-mode, generic middle-vessel wall aperture. |
| `pulsed_3kw_early_upper` | 2867–2946 | Upper 2.45 GHz trial, select 5U6 or 7U6 and O or X. |
| `pulsed_3kw_early_lower` | 2867–2946 | Lower 2.45 GHz trial, select 5L6 or 7L6 and O or X. |

The preparation function returns a copy of the supplied ODS and an updated
configuration. It replaces launcher data within that copy and requires an
explicit aperture power. A different or unidentified plasma pulse requires
a `plasma_reference` identifying the substitute equilibrium and profiles.
Pass the reference for a same-pulse substitute as well. Its output is
marked `sensitivity`. A matching pulse without substitution is marked
`assumed_launcher`. The full record is stored in GENRAY's input JSON,
the run result, and `waves.code.parameters`.

## First 4MU10 O/X comparison

```python
from pathlib import Path

from vaft.code.genray import GENRAYConfig, run
from workflow.ec_launcher_scenarios.scenarios import prepare_vest_ec_scenario
from vaft.data import sample
from vaft.omas import load

plasma = load(sample(48224))
for mode in ("O", "X"):
    settings = GENRAYConfig(
        mode=mode, time=0.300, power_w=1000, zeff=2.0, minimum_temperature_ev=1.0
    )
    case, settings = prepare_vest_ec_scenario(
        plasma,
        settings,
        scenario="klystron_4mu10",
        shot=28942,
        plasma_reference="VEST packaged sample 48224 at 300 ms",
    )
    result = run(case, settings, workdir=Path("4mu10-sensitivity") / mode)
    if not result.ok:
        raise RuntimeError(result.stderr or str(result.parsed))
```

GENRAY produced one ray per mode. Both entered near
(R, Z, phi) = (0.55337 m, +0.35999 m, 240°). With the default one-reflection
limit, the solver stopped each ray when it reached that limit.

| Mode | Traced arc length inside the plasma | Electron power absorbed |
| --- | ---: | ---: |
| O | 9.86 cm | 0 W |
| X | 6.47 cm | 0 W |

These are sensitivity results for the #48224 equilibrium and profiles,
with assumed 1 kW at the #28942-era aperture. The wall/guide alignment and
O/X hypotheses remain unverified for the historical shot.
[Installation and input evidence in #2618](https://github.com/VEST-Tokamak/vaft/issues/2618#issuecomment-7441217099).

## Upper 10 kW CF6 port comparison

Run `python -m workflow.ec_launcher_scenarios.upper_cf6_sensitivity OUTPUT_DIR` from the checkout root
with GENRAY installed. The study requests the #44261 launcher scenario
for each of the seven operational-register CF6 candidates and uses one
common axisymmetric plasma. No same-shot equilibrium and profiles were
available in the inspected HSDS sources. The substitute uses sample
#48224 at 300 ms, with the equilibrium and GEQDSK limiter translated
+0.62 m in Z and the original flux-surface electron profiles. Launch is
horizontal and radially inward at R = 0.600 m and Z = +0.980 m,
2.45 GHz nominal X-mode, with 4 kW assumed at the aperture.

| Port | Nominal IMAS azimuth |
| --- | ---: |
| 1U6 | 330° |
| 4U6 | 240° |
| 5U6 | 210° |
| 7U6 | 150° |
| 8U6 | 120° |
| 11U6 | 30° |
| 12U6 | 0° |

All seven rays entered at (R, Z) ≈ (0.55337, 0.97999) m, traced
2.926 cm and stopped at the reflection limit. At matched ray points
the largest R or Z spread was under 8e-15 m. Toroidal displacement
relative to each port was about −0.195°, and all seven power histories
remained at 4 kW. Changing the nominal port rotated the X–Y trajectory
with the launch azimuth. Azimuth alone leaves the local ray unchanged
in this axisymmetric comparison. Port-specific aperture, steering,
polarization, obstructions and non-axisymmetric fields would be
additional physics inputs.

The default GENRAY profile writer evaluates a Z=0 chord and failed for
the translated equilibrium. This sweep uses `GENRAYConfig(ray_only=True)`,
which disables that aggregate/profile writer and preserves complete ray
and stop output. Integrated absorption and deposition remain absent
in this mode. Each run retains its `sensitivity` provenance in the
NetCDF sidecar and in `waves`. The summary and the comparison plot are
written under `OUTPUT_DIR`. [Upper launcher evidence in #2615](https://github.com/VEST-Tokamak/vaft/issues/2615#issuecomment-7440893727).

## Plotting mapped waves

Load the ODS saved by the run and pass it to `vaft.omas.plot_waves_*`.
These adapters read the mapped `waves` IDS and return `(figure, axes)`.
Use `vaft.omas.extract_waves_*` to collect the view model for a renderer in
`vaft.plot`, or `vaft.omas.dd_waves_*` to inspect the paths the plot reads.

```python
from vaft import omas, plot

ods = omas.load("OUTPUT_DIR/4U6/waves_with_inputs.json")
fig, ax = omas.plot_waves_geometry_poloidal(ods)
fig, ax = omas.plot_waves_geometry_topview(ods)
fig, ax = omas.plot_waves_geometry3d(ods)
fig, ax = omas.plot_waves_profile_wavevector(ods, component="n_parallel")
fig, ax = omas.plot_waves_overview_power_budget(ods)

model = omas.extract_waves_geometry_topview(ods)
fig, ax = plot.waves_geometry_topview(model)
```

Ray profiles use arc length inside the plasma. Use
`plot_waves_profile_electron_absorption(ods)` when the selected beams
store cumulative electron absorption. Budget bars show the sum of the
selected traced beams' initial powers and any stored global absorption
totals. The CF6 ray-only output has the traced input available.
Use zero-based `wave_index` and `tracing_index` to select the wave and
tracing, and `global_index` for the budget's global quantities.
