# Native TokaMaker targets in OFT 26.9

In the direct OFT tests, fixed-boundary solves with flat sources meet
`Ip` with **either** `pax` **or** `R0`. Forward solves with VSC meet the hard
vertical target. The inverse isoflux fit **converges but misses `Z0`**.

## Evidence by mode

The synthetic two-coil free-boundary cases in #2721 use `opoint_target_weight = -1`
and require `Ip = 100 kA` within 0.05 A on every successful solve.

| Mode | Requests and controls | Regression checks |
| --- | --- | --- |
| Fixed | `Ip + pax` (nominal, 0.8× pax or 1.1× Ip) | Ip error ≤ 1e-6 A, pax error ≤ 0.01 Pa |
| Fixed | Nominal `Ip` with `R0` of 0.997 or 1.003 m | Ip error ≤ 1e-6 A, R error ≤ 1 µm |
| Forward with VSC | `Z0` of ±5 mm and a centered control | Z error ≤ 1 µm, up/down separation 10 mm ± 2 µm |
| Forward alias with VSC | `V0 = +5 mm` alone, or `V0 = 0` with `Z0 = +5 mm` | Matches respective +5 mm or zero control within 1 µm in Z and 0.05 A per coil |
| Forward without VSC | `Z0 = +5 mm` | Expected `ValueError` with `Error in solve: Matrix solve failed for targets` |
| Inverse isoflux with VSC | `Z0 = ±5 mm`, symmetric eight-point ellipse | Within 10 µm of midplane, Z error ≥ 4.99 mm. Fits differ by ≤ 1 µm in Z and ≤ 1 A per coil |

Inverse peak-to-peak ψ must fall below 1/20 of the matching shifted forward
spread. Normalized by the absolute ψ span, it must fall below 1/5 of the
centered forward ratio.

## Check the solved equilibrium

1. Record requests separately. Use `Z0` alone. Deprecated `V0` overrides
   forward `Z0` even when zero.
2. Check convergence (`nl_tol = 1e-10`) with a successful
   `eq, iterations = gs.solve(return_its=True)` and `0 < iterations <= gs.settings.maxits`.
3. Check finite **achieved minus requested** residuals against the absolute
   limits above. Read Ip from `eq.get_globals()[0]`, (R, Z) from `eq.o_point`
   and axis pressure from `eq.get_profiles(psi=np.array([0.0]))[3][0]`
   (ψ convention 0).

The 1e-9 A consistency check compares only raw OFT equilibrium outputs from
`eq.get_coil_currents()`. Each coil current already includes VSC and must
match regional ampere-turns divided by turns within that tolerance. Neither fixture
exercises VAFT's `commanded_currents` or `materialized_currents` bookkeeping.

From −2500 A per coil, forward increments (+1/−1 gains) sum to zero
within 1e-9 A. Each magnitude exceeds 10 A for ±5 mm and stays below
10 A for zero. For displaced forward solves in this fixture only, achieved
Z has the same sign as the effective vertical target (`V0` if supplied,
otherwise `Z0`), and the upper coil increment has the opposite sign.

The inverse fit bounds each coil current between −4000 and −1000 A and
applies a regularization weight of `1e-5` to `(I - I_initial) / (1000 A)`.
With these controls, each current rises by >200 A and stays strictly
inside the bounds.

## Pressure normalization in VAFT

For power-law profiles, keep at most one active hard target for the
pressure scale. `R0`, `pax` and `estore` count when positive. `Dflux` and
`Ip_ratio` count when greater than `-1e98`, including zero. `Ip` is separate.
VAFT rejects conflicts before solving.

For `explicit` and `equilibrium` tables, omit the `R0` and `Ip_ratio` keys.
Keep at most one active `pax`, `estore` or `Dflux` using the same thresholds.
With nonzero `pprime`, a missing `pax` defaults to the table's relative
axis pressure (`axis_pressure_Pa`).
To use `estore` or `Dflux` instead, set `inputs.targets["pax"] = None`
directly. Setting `TokaMakerConfig.pax` to `None` leaves the key absent
during target resolution, so the table default still applies.

Zero `pprime` rules out all three active targets. Zero `ffprime` removes
`Ip` from the prescription. Active `Dflux` requires both source profiles
to be nonzero and a finite positive prescribed `Ip`. These structural
checks do not guarantee convergence.

Use a finite, strictly increasing axis-to-edge `psi_n` grid. The endpoints
must be within `1e-10` of 0 and 1. The grid must remain strictly increasing
after VAFT snaps them to 0 and 1.

## VAFT runner pressure checks with optimized and frozen PF currents

The [VAFT runner](https://github.com/VEST-Tokamak/vaft/blob/49ab10a31ba0ce4f64fb5231289f295c4542cd00/vaft/code/tokamaker/runner.py)
uses isoflux constraints for shape refinement. Before setup it rejects
refinement with VSC or a hard vertical target above `-1e98`. A non-`None`
`V0` takes precedence over `Z0`, even at zero. This rules out the direct
OFT inverse case above for VAFT refinement.

In the #2716 fixture, the primary solve optimizes two PF currents
without VSC or a vertical target.
With `verify_refinement=True`, the runner clears the shape constraints
and solves again with the optimized currents frozen. Check `result.ok`
and `result.verified_free.ok` separately. The frozen solve can report
`gs_converged = true` yet fail verification (`converged = false`) if the
measured circuit set changes or any current drifts by more than 1e-6 A.
Both coils stayed within that limit in this fixture.

Read `target_diagnostics` separately in the primary `tokamaker_result.json`
and in `verified_free/tokamaker_result.json`.

- In this fixture, `requested` contains only `Ip` (100000 A). `prescribed` also includes
  `pax` (500 or 600 Pa) from the explicit profile's `axis_pressure_Pa`.
  `target_atol` selects both `Ip` and `pax`.
- Read `evidence[name].achieved` for each target. `Ip` comes from `stats.Ip`.
  After each successful solve, the runner samples axis pressure from
  `get_profiles.P` (`psi_n = 0` here) only if `target_atol` selects `pax`
  and its prescribed value is positive and finite.
  The padded `stats.P_ax` samples `psi_n = 0.001`.
  `evidence[name].residual` is signed **achieved minus prescribed**.
- Check `converged` separately from `acceptance` in each file. All four solves
  reported `acceptance = pass` with both `checks` marked `within` at empirical
  absolute limits of 0.05 A for `Ip` and 0.001 Pa for `pax`.
- `acceptance` covers only selected checks and stays `unassessed` if none
  are selected. Missing evidence for a selected check makes `acceptance`
  `unavailable` unless any selected check is `outside`. An `outside` check
  always sets `acceptance` to `fail` without changing run success.
  `native_enforcement` remains `unassessed`.

## Reproduce the OFT 26.9 checks

Run all three commands from the repository root at
[VAFT `49ab10a31`](https://github.com/VEST-Tokamak/vaft/tree/49ab10a31ba0ce4f64fb5231289f295c4542cd00).
Install OFT 26.9 in the pytest environment because `python -I` ignores
`PYTHONPATH` and user site packages. Confirm the fixed-pair test prints
`26.9`. The free-boundary test skips other versions.

```sh
VAFT_RUN_OFT_TARGET_PAIRS=1 python -B -m pytest -qs test/packages/code/tokamaker/test_tokamaker_native_target_pairs.py
VAFT_RUN_OFT_VSC=1 python -B -m pytest -qs test/packages/code/tokamaker/test_tokamaker_native_vsc.py
VAFT_OFFLINE=1 VAFT_RUN_OFT_RUNNER_PRESSURE=1 python -B -m pytest -q test/packages/code/tokamaker/test_tokamaker_native_runner_pressure.py
```

The test files at this revision match the original fixtures for
[#2717 fixed pairs](https://github.com/VEST-Tokamak/vaft/blob/468f6c8f351040cd9544620b6ebee222e2366b18/test/test_tokamaker_native_target_pairs.py),
[#2721 free boundary](https://github.com/VEST-Tokamak/vaft/blob/78ef5d82404fe824dd1807b14c607c619a5495fd/test/test_tokamaker_native_vsc.py)
and [#2716 runner pressure](https://github.com/VEST-Tokamak/vaft/blob/538cdc38630b48ac542ec89349750672cdfeeead/test/test_tokamaker_native_runner_pressure.py).

These synthetic regression limits are mesh-specific. The tests do not qualify
simultaneous `Ip + pax + R0` or `Ip + pax + Z0`, arbitrary profiles, frozen
PF currents beyond the #2716 fixture, other OFT versions or any device data,
including MAST-U.

## Comparison with one upstream `main` build (26.9.dev126)

Local runs used the [macOS arm64 wheel](https://github.com/OpenFUSIONToolkit/OpenFUSIONToolkit/actions/runs/49536534756/job/152514195221)
from [OFT commit `40872333539979a24e74dcb52c0f393fe60246aa`](https://github.com/OpenFUSIONToolkit/OpenFUSIONToolkit/commit/40872333539979a24e74dcb52c0f393fe60246aa).
Record the full `OpenFUSIONToolkit.__version__` (`26.9.dev126` here, `26.9` for
the baseline). The runner's `_oft.oft_version()` reports `(26, 9)` for both.
These observations cover only this build and the synthetic cases below.

- **Fixed boundary (#2717).** All five target pairs passed on the same fixture
  as in 26.9.
- **Free boundary (#2721).** The 26.9-only test skips other builds, so a
  separate local driver used its 15 mm setup. Forward solves with VSC met
  both ±5 mm targets within 1 µm. Both inverse isoflux solves warned that
  `Z0` was ignored and converged at Z = +2.71 µm in 25 iterations, missing
  both requested heights.
- **Runner pressure (#2716).** The dev run used the [pressure test at VAFT `8a86bfe`](https://github.com/VEST-Tokamak/vaft/blob/8a86bfe31962a8460b19d51b09aac865c9025843/test/test_tokamaker_native_runner_pressure.py).
  At 500 and 600 Pa, both primary and frozen solves passed the original
  0.05 A and 0.001 Pa limits. Additional local trials changed only the
  pressure tolerance to 5e-6 Pa. All four solves converged with unchanged
  measurements, but both primary solves failed pressure acceptance while
  both frozen solves passed. This threshold was chosen from the observed
  residuals to exercise that distinction and is not a recommended tolerance.
