# Inner Rogowski: raw field 275 vs integrated field 109 (#2516)

Production `magnetics.ip` is built from field 109 (RC03), the inner Rogowski
coil after an analog integrator. On high-current shots it ends with a
**negative tail**: the current reads about −10 kA after the plasma is gone.
VEST operations say SQL field 275 holds the same Rogowski signal *before*
integration. This directory asks, read-only, what 275 can tell us about that
tail:

1. **WP1 survey**: on which shots does 275 exist, and on which of them does it
   behave like the input of the chain whose output is 109?
2. **Tail physics**: how large is the 109 tail, and what does it scale with?
3. **Tail correction**: a leak-inversion + step-removal correction, validated
   on held-out shots with time–Ip plots.
4. **Hybrid 109+275**: each phase takes the channel that is reliable there.
   Answers Q1 (does digitally integrating unsaturated 275 remove the tail?) and
   Q2 (does the 275 clipping size correlate with the 109 step size?).

**Short answer.** The tail is not an integrator drift that grows with time. It
is a **near-constant step created around the current quench**, and its size
follows **how many samples 275 spent on its positive rail** in the quench
(Spearman −0.69) better than it follows peak current (−0.48). On the 28
shots where 275 never reaches a rail, the hybrid has no tail (median
0.00 kA, against −0.69 kA in 109), but all 28 are below 150 kA, so 275
cannot test the −10 kA step where it matters. On clipped shots the hybrid
inherits most of the step, i.e. the step is already in 109 by the end of
the 275 record and sits where the hybrid has to borrow 109. A bound test on
single-rail clipped stretches finds 13 where 109 changes at least 5 kA (plus
3σ) less than the clipped 275 record allows: candidates for the 109 chain
limiting harder than the ADC, not proof, because the test's systematic error
is a few kA. The physical cause of the step is not identified. The
step-removal correction flattens the tail but relies on the assumption that
the current is zero after the discharge. No production path changes.

| script | question | test (no SQL) |
| --- | --- | --- |
| `survey_field_275.py` | WP1 coverage and pairing | `test/test_rogowski_integrator_survey.py` |
| `correct_ip_tail.py` | tail correction and its held-out validation | `test/test_rogowski_integrator_tail_correction.py` |
| `hybrid_ip.py` | hybrid reconstruction, Q1, Q2, cluster bound test | `test/test_rogowski_integrator_hybrid.py` |

All three need live VEST SQL access. Each is resumable through `--cache` (or
`--from-json`), and disjoint `--shots` ranges can run in parallel into
separate caches that are then concatenated.

```bash
PYTHONPATH=$PWD python workflow/rogowski_integrator/survey_field_275.py \
    --shots 41000-49289 --cache /tmp/f275.jsonl \
    --table workflow/rogowski_integrator/field_275_survey.csv \
    --meta  workflow/rogowski_integrator/field_275_survey_meta.json
PYTHONPATH=$PWD python workflow/rogowski_integrator/correct_ip_tail.py \
    --shots 44795-49289 --cache /tmp/ipt.json \
    --summary workflow/rogowski_integrator/ip_tail_summary.json \
    --figures workflow/rogowski_integrator/figures
PYTHONPATH=$PWD python workflow/rogowski_integrator/hybrid_ip.py \
    --shots 44795-49289 --out /tmp/hyb.json \
    --summary workflow/rogowski_integrator/hybrid_summary.json \
    --population-figure workflow/rogowski_integrator/figures/hybrid_population.png
```

## Provenance of what is known

| statement | source | status here |
| --- | --- | --- |
| 275 is the Rogowski signal before integration; 109 is after | VEST operations / user, 2026-12-02 | **consistent with the data** on consistent shots: 109 is a fixed multiple of the running integral of 275 (below). Consistency is not proof of the wiring |
| `shotDataField` labels 275 `HI_PlasmaCurrent`, unit `A` | SQL | **wrong label** (user, 2026-12-02). No script reads a meaning or unit from it. The meta file records it only as provenance |
| the first 275 record is in the 44000s | user, as a search seed | rows exist from **41751**; the first record consistent with 109 is **44795** |
| shots up to 42746 (2024-06) are out of scope | user, 2026-12-02 | followed: they are surveyed but not analysed |
| V/F input/output pair used, Amp./LPF ports unused; two LTC1050CN8 on a custom PCB | photographs / user | not testable from the database (WP5) |

## 1. WP1 survey: does 275 pair with 109?

### How a shot is judged

Each 275 record gets one status:

| `status_275` | means |
| --- | --- |
| `missing_shot` / `missing_field` | no shot row, or a shot with no 275 row in either waveform table |
| `placeholder` / `nonfinite` / `load_failed` | a row with fewer than 3 samples, non-finite values, or a read that returned nothing |
| `flat` | peak-to-peak below 50 quantization steps, i.e. a DC level with ADC noise |
| `active` | anything else |

`active` is **not** the same as usable. Every active 275 record that has an
active 109 record is fitted:

$$
v_{109}(t) = a + K \int_{t_0}^{t-\delta} \bigl[v_{275}(t') - \bar v_{275}^{\,\mathrm{quiet}}\bigr]\,dt' + d\,(t-t_0)
$$

over 0.26–0.36 s, the overlap of the two records. The integral is taken on
the 2 MHz grid of 275 and only then sampled at the 109 times. Both sides are
then averaged over the same 1 ms bins (see the pickup finding below). The lag
$\delta$ is searched over ±200 µs in 5 µs steps.

The baseline $\bar v_{275}^{\,\mathrm{quiet}}$ comes from 0.260–0.270 s,
**minus** any sample within 0.2 ms of an excursion above 12σ. On some shots
an event at about 0.2675 s sat inside the fixed window and produced a fake
drift of 15 V/s. `quiet_end_275_s` records where the usable window ended.

The fit gives the verdict, checked in this order:

| `pair_verdict` | rule |
| --- | --- |
| `small_signal` | the 109 excursion is below 0.1 V: noise and pickup dominate, so a low $R^2$ says nothing about the chain |
| `consistent` | $R^2 \ge 0.9$ and $-600 < K < -380\ \mathrm{s^{-1}}$ |
| `inconsistent` | neither of the above |

The gain band is a coverage criterion, not a calibration. It is wide around
the population median so that it admits the clipping bias (below) and rejects
records that are some other signal, which have $K$ of either sign from
$10^2$ to $10^7\ \mathrm{s^{-1}}$. The gain statistics below use only
consistent, 2 V-range records whose lag is not at the edge of the search
window.

This fit tests whether the two channels look like one chain. It is **not** an
absolute calibration, since the 275 front-end gain is uncharacterized, and it
is **not** WP3's transfer-function identification.

### Availability and coverage (verified from SQL)

| shots | what field 275 holds |
| --- | --- |
| 41000–41750 | no 275 row |
| 41751–44794 | rows exist (in `_2` from 41751, in `_3` from 42669), but **no record is consistent with 109**: mostly flat DC levels, plus active records that are some other signal (42675–42746, 2024-06, 2–4 µs sampling; 44170–44343, 10–50 mV while 109 shows full discharges). **Out of scope**, as the user directed for this early period |
| **44795** (2024-11-28 17:10) onward | the paired era; 44794, 14 minutes earlier, is flat |
| 44795–49289 | 4,495 shots: 3,885 active, 193 flat, 416 without a 275 row, 1 load failure. 3,868 fitted against 109: **2,020 consistent**, the rest `small_signal` or `inconsistent` |

Over the whole range (8,286 shots): 6,045 stored 275 records (4,127 active,
1,914 flat, 4 load failures), 2,241 shots without a 275 row, no read errors.
A recurring pattern after 44795: large discharges whose 275 record is only
about 0.2 V peak-to-peak (e.g. 45665–45676) fail the fit, while their
neighbours clip normally and are consistent.

In the paired era, a 275 record is **intermittent shot by shot**. It is not
bounded by eras. Flat runs and runs with no 275 row interleave with good
records, and most flat records are real discharges: "flat" means the channel
did not record, not that the shot had no plasma. Every judgement, including
missing and unjudged shots, is a row of `field_275_survey.csv`.

### Timebase and acquisition

* **275 is a fast-DAQ record and 109 is a slow-DAQ record.** 275 has 200,000
  samples over 0.26–0.36 s (0.5 µs) after the loader's fast-trigger offset.
  109 has 25,000 samples over 0–1 s (40 µs).
* **275 was recorded on two ADC ranges**, told apart by the quantization step:

  | `adc_range_275` | step | saturation | records |
  | --- | --- | --- | --- |
  | `2V` | about 62 µV | hard ADC rails at −2.04717 / +2.04769 V (observed) | 3,910 active |
  | `5V` | about 156 µV | the front end saturates at 4.5–4.65 V, below the ADC rail; the scripts use ±4.4 V | 217 active, mostly 44813–45035 |

  A record of unknown range is never called clipped.
* The stored time strings carry 7 significant digits, so the survey takes
  dt = span / (n − 1).

### 275 behaves like the input of the 109 chain

Gain population: consistent, 2 V range, lag not at the search edge
(1,768 records; 97 consistent records with the lag at the edge are left
out). $K$ in $\mathrm{s^{-1}}$:

| era | 275 clipped? | n | $K$ median | $K$ IQR | drift $d$ median [V/s] |
| --- | --- | --- | --- | --- | --- |
| 44795–47113 (pre-carbon) | no | 292 | **−478.0** | −478.5 … −477.2 | 0.039 |
| 44795–47113 | yes | 621 | −480.4 | −484.7 … −478.5 | 0.262 |
| 47114– (carbon, #214/#216) | no | 42 | −486.2 | −510.3 … −480.0 | 0.078 |
| 47114– | yes | 813 | −491.3 | −511.9 … −482.3 | 0.864 |
| 5 V range, all eras | — | 155 | −490.9 | −496.6 … −484.9 | 0.133 |

* **The unclipped pre-carbon gain is stable to about 0.3 %** (IQR) across
  292 shots. Its sign is negative: 109 is the inverted integral of 275.
  In the carbon era almost every consistent shot clips (only 42 do not), so
  its unclipped gain is poorly determined.
* **Clipping biases $|K|$ upward, as predicted.** A clipped input loses area,
  so the fit raises the gain to make up for it, and the drift term grows at
  the same time. Clipped shots must not be used to estimate the gain.
* The 5 V range has a $|K|$ about 2.7 % larger than the unclipped 2 V
  value, as a different front-end gain would give (part of it may be its
  own saturation near 4.6 V).
* The carbon-era unclipped median is 1.7 % larger in $|K|$ than pre-carbon,
  on 42 shots with a wide IQR. This survey does not say whether it is
  electronics, a gain change or residual pickup.

### A high-frequency pickup the slow 109 DAQ aliases (representative shots)

46497 and 46500 show a 630–645 kHz band in 275 after about 0.31 s. In 109 it
appears as a 10 kHz line (635 − 25 × 25 kHz) of 0.1–0.3 V. An ideal
integrator with $K \approx 480\ \mathrm{s^{-1}}$ would leave about
$5\times10^{-5}$ V of it, so the 109 path carries this band some other way
(pickup after the integrator, or op-amp feedthrough), and the slow DAQ
samples it without visible anti-aliasing. This is checked on three shots,
not on the population. It is why the fit uses 1 ms bins: unbinned, $R^2$
measures the alias. The test file pins this effect.

### Open observations

* **Low-current and PF-dominated shots.** Many `inconsistent` records have
  $K > 0$ and a 109 excursion of a few tenths of a volt (e.g. 44900, 44917).
  The breakdown spike integrates with the right sign, but the slow PF-driven
  part of 109 is in antiphase with $K\int v_{275}$. A plain polarity swap
  would keep $R^2$ high, so this is not one.
* **47114–47117** are vacuum/commissioning shots, and 47118–47120 have no 275
  row, so the carbon change (47114) and the legacy processing switch (47117)
  cannot be told apart on 275.

## 2. The 109 tail: what it is

*Exploratory: the numbers in this section come from scratch scripts run
during the analysis, not from the committed scripts, and are not
regenerated by them.* The committed, reproducible view of the same tail is
the held-out table in section 3 (`ip_tail_summary.json`).

On 1,732 production shots from 44795 onward (tail = mean of `magnetics.ip`
30–80 ms after the discharge end):

| peak Ip | tail / peak (median) |
| --- | --- |
| below 150 kA | about 0 |
| 150–200 kA | −2.2 % |
| 200–250 kA | −4.7 % (−10.5 kA) |

* It does **not** scale with $\int I\,dt$, ramp rate or peak inside a current
  bin ($R^2 < 0.04$ each). A leaky integrator would make it scale with
  $\int I\,dt$.
* It is a **step**, not a ramp: the tail at +50 ms is 1.0× the tail at +5 ms,
  and at +300 ms still 0.92×.
* After the step, the 109 output decays back toward zero with
  $\tau = $ 1.73 s (IQR 1.40–2.21 s, 137 resolved fits on even
  shots; 59 further fits saw no decay and hit the fit bound).
* **Unresolved.** Fitting a leak term during the discharge, on 28 unsaturated
  consistent shots, against the 275 integral, gives
  $\lambda = 1.31 \pm 0.03\ \mathrm{s^{-1}}$ ($\tau \approx 0.76$ s), robust to
  adding a drift term. The post-step decay is about twice as slow. A
  single-pole leaky integrator cannot produce both, so the integrator model
  is incomplete (WP3).

## 3. Correction of the tail (`correct_ip_tail.py`)

The correction acts on calibration-only 109 (`vest_plasma_rogowski_current`)
in two steps:

1. **Leak inversion** from $t_0 = 0.20$ s:
   $y_c = y + \tau^{-1}\int_{t_0}^{t} y\,dt'$, with $\tau$ the median post-step
   decay fitted on **even** shots only.
2. **Step removal**: $S$ = mean of $y_c$ 30–80 ms after the discharge end
   (Ip below 5 % of peak). $S$ is subtracted from the end onward. Nothing
   before the end changes except through the leak term.

Validation is on **odd** shots, in a window the step was not fitted on:
from +80 ms to the end of the record minus 10 ms. A wrong $\tau$ leaves a
slope there (the test file pins this). Numbers are in `ip_tail_summary.json`.

Held-out odd shots (n = 1,239), medians by peak current, kA:

| peak Ip | n | tail 30–80 ms, production | fitted step $S$ | flat-window mean, calibration-only | flat-window mean, corrected | flat-window RMS, calibration-only → corrected |
| --- | --- | --- | --- | --- | --- | --- |
| 30–100 kA | 613 | −0.06 | −0.10 | −0.92 | −0.78 | 1.65 → 1.74 |
| 100–150 kA | 241 | −0.26 | −0.11 | −1.90 | −1.55 | 2.03 → 1.82 |
| 150–200 kA | 211 | −3.83 | −3.40 | −4.66 | **−1.08** | 6.72 → **1.42** |
| 200–250 kA | 105 | −8.98 | −7.37 | −7.77 | **−0.60** | 10.82 → **1.17** |
| ≥ 250 kA | 69 | −0.49 | −0.20 | −5.81 | −0.83 | 14.2 → 1.53 |

On the shots that have a tail (≥ 150 kA) the correction brings the
disjoint window from −5…−8 kA to within about 1 kA of zero, and its RMS
from 7–14 kA to 1.2–1.5 kA. Below 150 kA it changes little, as it should.
A residual of about −1 to −1.5 kA remains in every bin; the leak inversion
alone does not remove it, and it is the size of the open τ question. Before
the discharge end the correction changes Ip only through the leak term;
the per-shot maximum change has a median of 0.5–1.3 kA in the bins at or
above 100 kA. About 50–60 glitched records (a spike read as the peak, e.g.
48767 at "699 kA") fall outside the plotted range. They are in the medians,
and they likely dominate the ≥ 250 kA row: on consistent shots in the same
bin the 109 tail is −11 kA (section 4), not −0.5 kA. Read that row as
contaminated, not as physics.

![held-out shots](figures/ip_tail_shots.png)
![held-out population](figures/ip_tail_population.png)

**Limitation.** Step removal assumes the true current is zero after the
discharge. That is the expected physics, but it is the same assumption that
defines the tail, so flatness cannot prove the step was an artefact. A
current that really persists after the end would be erased too. The
correction is therefore an analysis tool, not a replacement for
`magnetics.ip`. A transient about 13 ms after the end (visible in 45869) is
not identified.

## 4. Hybrid 109+275 reconstruction (`hybrid_ip.py`)

| phase | 109 | 275 | hybrid uses |
| --- | --- | --- | --- |
| before the discharge | baseline | baseline, quiet window | 275 integral (starts at 0) |
| ramp-up, flat-top | analog integral, aliased pickup | dI/dt at 2 MHz, unsaturated | 275 integral × fitted gain |
| quench, 275 on its rail | analog integral | clipped (a lower bound on area) | jump of 109 across the stretch |
| after the 275 record (0.36 s) | the only record | none | 109 + offset at handover |

* $J = G\int (v_{275} - b)$ over unsaturated samples only. Saturated samples
  (at a rail of the record's ADC range) are widened by 5 µs, and stretches
  closer than 1 ms merge into one cluster.
* $G$ is fitted per shot to leak-corrected 109 on clean 1 ms bins between
  the quiet window and the peak. Median $G$ = 4.777e7 A/(V·s) on the 2 V
  range, 4.851e7 on 5 V.
* Across each cluster the hybrid takes the change of $(109 - J)$, from means
  over ±0.5 ms windows on either side.

Population: 929 reconstructed consistent shots with a 109 excursion of at
least 1 V (50 more failed). Numbers are in `hybrid_summary.json`.

![hybrid population](figures/hybrid_population.png)
![hybrid shots](figures/hybrid_shots.png)

### Q1: where 275 never saturates, does its digital integral remove the tail?

**Yes, but only where there was little tail to remove.** 28 consistent
shots have no rail sample anywhere in the 275 record, all between 100 and
150 kA. On them the hybrid is the 275 integral with no 109 jump up to the
handover (0.349–0.354 s), and 109 plus that offset afterwards. The tail
window (30–80 ms after the end) lies partly after the handover, so Q1
compares 109 with 109 corrected by what 275 says happened up to 0.354 s.

| peak Ip | n | 109 tail (leak-corrected) | hybrid tail (275 integral) |
| --- | --- | --- | --- |
| 100–150 kA | 28 | −0.69 kA (IQR −0.93 … −0.31) | **0.00 kA** (IQR −0.05 … +0.31) |
| ≥ 150 kA | 0 | — | — |

The small sub-kA tail of 109 is absent once 275 is used. But **no
unsaturated shot exists at 150 kA or above**, and the −10 kA step lives at
200 kA and above, so 275 cannot test the large step directly. For
contrast, on clipped shots the 109 tail is +0.15 kA at 100–150 kA (n=334)
and −5.0 kA at 150–200 kA (n=322).

### Q2: does the 275 clipping size correlate with the 109 step?

**Yes, and more strongly than with peak current.** Spearman correlation of
the 109 tail with:

| subset | n | positive-rail samples | saturation duration | negative-rail samples | peak Ip |
| --- | --- | --- | --- | --- | --- |
| all | 929 | **−0.69** | −0.65 | −0.57 | −0.48 |
| 100–150 kA, clipped | 334 | −0.61 | −0.41 | −0.38 | |
| 150–200 kA, clipped | 322 | −0.62 | **−0.71** | −0.71 | |
| ≥ 200 kA, clipped | 245 | −0.16 | −0.17 | −0.17 | |

All saturation measures count samples within 2 ms of the peak and the
discharge end.

The correlation holds at fixed current up to 200 kA. Above 200 kA almost
every shot saturates for hundreds of samples, so the clipping measure has no
range left (a ceiling effect), and the weak correlation there is not
evidence against the link. Correlation is not mechanism: a harder quench
both clips 275 longer and may drive whatever produces the step.

### Where the step forms, and the cluster bound test

On clipped shots the hybrid tail is close to the 109 tail (−10.5 vs
−11.7 kA at 200–250 kA, n=164; the hybrid is about 1.3 kA less negative at
≥ 200 kA). Before the handover the hybrid follows 275 except across
clusters, where it copies the change of 109. So the part of the step that
is in 109 by 0.354 s formed **inside the clipped stretches**, where 275
cannot check it. A step forming in 109 after 0.354 s would be inherited
through the handover offset too, and this test cannot see it; the
exploratory finding that the tail is already full 5 ms after the end
(section 2) argues against a late step, but that is not a committed
result.

A clipped sample is a lower bound on $|v|$. For a cluster whose clipping is
all on the positive rail, the true change of current must be at least
$G\int v_{275}$ over the cluster with the clipped samples kept, and
analogously for the negative rail. If 109 changes by less than that bound,
109 lost more area than the clipped 275 record did. A 109 chain that clips
at the same rail as 275 sits exactly on the bound.

σ is statistical only (the scatter in the ±0.5 ms bracket windows). The
test assumes zero relative lag between 109 and 275 and the fitted gain.
The survey's consistent shots have lags of −150 … +100 µs (5–95 %), and
during a quench (about 1e8 A/s) tens of µs already mean kA. So the count
is shown against an added systematic margin $m$ (violation: excess below
$-(3\sigma + m)$ on the bound's side):

| margin $m$ | violated (both kinds) | one-sided clusters as far on the allowed side |
| --- | --- | --- |
| 0 | 61 (51 positive, 10 negative) | 250 |
| 2 kA | 34 | 130 |
| 5 kA | **13** (all positive) | 55 |
| 10 kA | 0 | 30 |

Without a margin: 367 positive-only and 437 negative-only clusters satisfy
the bound, and 1104 clipped on both rails bound nothing. The allowed side
is physically allowed (the true change may exceed the bound), so it is a
scale, not a null. The 13 clusters that violate by more than 5 kA (e.g.
44823, excess −8.8 kA at σ 0.5 kA) are **candidates** for the 109 chain
limiting or losing signal harder than 275's ADC. They are not proof until
the lag and gain errors are propagated per cluster. The bound cannot be
checked on the mixed clusters, where most of the step probably forms. 47517 (498 kA,
5 clusters) is an exception: the 109 tail is −8.6 kA, the hybrid's −0.1 kA.

## Representative shots

Chosen before any model fit, as WP1 requires:

| shot | role |
| --- | --- |
| 46495, 46497 | pre-carbon, unclipped, consistent |
| 46502, 46504 | pre-carbon, clipped, consistent |
| 47122, 47125 | carbon era, unclipped, consistent |
| 48088, 48090 | carbon era, clipped, consistent (clipping bias visible in $K$) |
| 47110–47113 → 47114–47117 | across the carbon change |
| 44350 | discharge with 275 flat (channel not recording) |
| 45670 | large discharge, 275 only about 0.2 V, inconsistent |
| 44900, 44917 | low current / PF-dominated, antiphase slow component |
| 45869 | no rail in the quench, consistent: no tail in 109 or the hybrid |
| 44825 | 5 V range, 277 kA, positive-rail cluster below the bound |
| 47517 | 498 kA: the hybrid removes the step |

## What this does not change

No production path reads anything here. `magnetics.ip`, the FL10 shot eras,
`vest.yaml` and the EFIT/VFIT inputs are unchanged. No 275 mapping is added,
and no shot boundary is written into configuration.

## Open questions and next steps (#2516)

* **Two time constants.** 0.76 s during the discharge against about 1.7 s
  after the step. WP3 should fit a two-pole (or leak + dielectric
  absorption) model at full time resolution on unsaturated shots.
* **What loses area in the quench.** The candidate clusters suggest the 109
  chain limits harder than 275; propagating the lag and gain errors per
  cluster would settle it. Candidates are integrator op-amp slew or
  output limiting, and the V/F stage; WP5 (bench) can tell them apart.
* **Mixed clusters.** Most clipped stretches hit both rails, where the
  bound test says nothing.
* **A tail-free reference above 200 kA** needs 275 on a wider range (the
  5 V range still saturates at about 4.6 V) or an independent current
  measurement (e.g. EFIT Ip from the outer magnetics).
