# VEST EC launcher scenarios for GENRAY

These cases let a study select an installation hypothesis explicitly. The
production VEST mapping continues to use its shot-resolved launcher data.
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
from vaft.code.genray.vest import prepare_vest_ec_scenario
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
