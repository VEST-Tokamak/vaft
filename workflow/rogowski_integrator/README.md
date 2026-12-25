# Inner Rogowski: raw field 275 vs integrated field 109 (#2516)

Production `magnetics.ip` is built from field 109 (RC03), the inner Rogowski
coil after an analog integrator. In the original study, some high-current
shots showed a **negative tail** of about −10 kA after the detected end.
VEST operations say SQL field 275 holds the same Rogowski signal *before*
integration. This directory asks, read-only, what 275 can tell us about that
tail:

1. **WP1 survey**: on which shots does 275 exist, and on which of them does it
   behave like the input of the chain whose output is 109?
2. **Tail physics**: how large is the 109 tail, and what does it scale with?
3. **Tail correction**: how flat is the corrected trace in a later window
   on shots held out of the decay fit?
4. **Hybrid 109+275**: integrate 275 and use 109 to bridge clipped stretches.
   Answers Q1 (does digitally integrating unsaturated 275 remove the tail?) and
   Q2 (does the 275 clipping size correlate with the 109 step size?).

**Short answer.** Exploratory timing measurements suggest a step near the
quench followed by slow decay. Across 929 reconstructions, the leak-corrected
109 tail correlates more strongly with positive-rail sample count in 275
(Spearman −0.69) than with peak current (−0.48). The 28 unclipped shots have
a median hybrid tail of 0.00 kA versus −0.69 kA in 109. All 28 are below
150 kA, so they cannot test the large high-current tail. The hybrid borrows
109 across clipping and after the 275 record ends. Neither the timing nor
the physical cause of the step can be established from that comparison.
Step removal assumes zero post-discharge current.

## Reproducing the analysis

| script | question | test (no SQL) |
| --- | --- | --- |
| `survey_field_275.py` | WP1 coverage and pairing | `test/domains/workflow/rogowski_integrator/test_rogowski_integrator_survey.py` |
| `correct_ip_tail.py` | tail correction and its held-out validation | `test/domains/workflow/rogowski_integrator/test_rogowski_integrator_tail_correction.py` |
| `hybrid_ip.py` | hybrid reconstruction, Q1, Q2, cluster bound test | `test/domains/workflow/rogowski_integrator/test_rogowski_integrator_hybrid.py` |

For offline review, use the committed WP1 survey CSV and metadata, the two
aggregate summaries and the figures. The following **live VEST SQL** examples
run from the repository root and write to a fresh directory. They illustrate
the current scripts. The hybrid example uses **`--tau 1.73`** in seconds,
the rounded post-step estimate in `ip_tail_summary.json`. The committed
`hybrid_summary.json` does not record the original run's tau or command line.

```bash
run=$(mktemp -d)
PYTHONPATH=$PWD python workflow/rogowski_integrator/survey_field_275.py \
    --shots 41000-49289 --cache "$run/f275.jsonl" \
    --table "$run/field_275_survey.csv" --meta "$run/field_275_survey_meta.json"
PYTHONPATH=$PWD python workflow/rogowski_integrator/correct_ip_tail.py \
    --shots 44795-49289 --survey "$run/field_275_survey.csv" \
    --cache "$run/ipt.json" --summary "$run/ip_tail_summary.json" --figures "$run"
PYTHONPATH=$PWD python workflow/rogowski_integrator/hybrid_ip.py \
    --shots 44795-49289 --tau 1.73 --survey "$run/field_275_survey.csv" \
    --out "$run/hyb.json" --summary "$run/hybrid_summary.json" \
    --population-figure "$run/hybrid_population.png"
```

To resume a cached run, reuse the same directory and settings. Keep each
population together. Splitting the tail fit can change the median used on all
shots. Do not concatenate JSON files.

* **Survey** appends one JSONL row per shot to `--cache`. It skips saved
  shots (including errors) but still queries SQL for dates and inventory.
* **Tail correction** saves a single JSON object after each pass. It reuses
  cached decay fits, recomputes the median for the selected range and clears
  cached correction rows if that median changes. It still initializes SQL.
  Use a fresh cache for changed inputs or thresholds.
* **Hybrid** writes a JSON array of per-shot metrics and errors with `--out`
  after reconstruction. It has no restart cache. A range selects consistent
  survey rows with `peak_abs_109_v >= 1`. An explicit shot list bypasses that
  filter. The default minimum reconstructed peak is 100 kA.

For **offline hybrid replay**, use an existing `--out` array such as the one
above. Neither committed summary contains those rows. The parser still
requires `--shots` and `--tau`, but replay summarizes all saved rows without
filtering by those arguments, refitting or accessing SQL.

```bash
PYTHONPATH=$PWD python workflow/rogowski_integrator/hybrid_ip.py \
    --shots 44795-49289 --tau 1.73 --from-json "$run/hyb.json" \
    --summary "$run/replay.json" --population-figure "$run/replay.png"
```

The examples generate population plots. For individual traces, supply
`--plot-shots` with a comma-separated list during a live run, together with
`--figures` for the tail study (use odd shots) or `--figure` for the hybrid.
The original plot selections are not encoded in the aggregate summaries.

The tables preserve the study's production comparison. A fresh run calls
the current `vfit_plasma_current`, which can already apply its own guarded
correction under `vest.yaml`. Its production values may therefore differ.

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
A recurring pattern after 44795: large discharges whose 275 extrema are
near ±0.2 V (e.g. 45665–45676) fail the fit, while their
neighbours clip normally and are consistent.

In the paired era, a 275 record is **intermittent shot by shot**. It is not
bounded by eras. Flat runs and runs with no 275 row interleave with good
records. A flat 275 trace can coincide with an active 109 trace and does
not establish whether plasma was present. Every judgement, including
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

### Exploratory pickup observations

46497 and 46500 show a 630–645 kHz band in 275 after about 0.31 s. In 109 it
appears as a 10 kHz line (635 − 25 × 25 kHz) of 0.1–0.3 V. An ideal
integrator with $K \approx 480\ \mathrm{s^{-1}}$ would leave about
$5\times10^{-5}$ V of it. Pickup after the integrator or op-amp feedthrough
could explain the larger line. The original check covered three shots.
The WP1 CSV does not contain spectra. This observation motivated the
1 ms bins used to reduce the effect of aliasing on $R^2$.

### Open observations

* **Low-current and PF-dominated shots.** Many `inconsistent` records have
  $K > 0$ and a 109 excursion of a few tenths of a volt (e.g. 44900, 44917).
  Exploratory waveform inspection suggested a breakdown spike with the
  expected sign but a slow component in antiphase with $K\int v_{275}$.
  A simple polarity swap alone would not explain the low $R^2$.
* **47114–47117** are vacuum/commissioning shots, and 47118–47120 have no 275
  row, so the carbon change (47114) and the legacy processing switch (47117)
  cannot be told apart on 275.

## 2. The 109 tail and two estimates of the decay time

**Exploratory observations.** The production ratios, scaling checks, timing
and in-pulse fit below come from scratch analyses. The committed scripts
do not regenerate them. Section 3 reports a separate held-out sample.

On 1,732 production shots from 44795 onward (tail = mean of `magnetics.ip`
30–80 ms after the discharge end):

| peak Ip | tail / peak (median) |
| --- | --- |
| below 150 kA | about 0 |
| 150–200 kA | −2.2 % |
| 200–250 kA | −4.7 % (−10.5 kA) |

* Within a current bin, $\int I\,dt$, ramp rate and peak each explained
  little of the variation ($R^2 < 0.04$). This weakens a simple leakage-only
  explanation but does not exclude a leak contribution.
* The tail at +50 ms was 1.0× the tail at +5 ms and at +300 ms still 0.92×.
  That timing suggests a step followed by slow decay.
* An independent **in-pulse** fit against the 275 integral on 28 unsaturated
  consistent shots gave $\lambda = 1.31 \pm 0.03\ \mathrm{s^{-1}}$
  ($\tau \approx 0.76$ s), similar with an added drift term.

**Committed post-step estimate.** In `ip_tail_summary.json`, a zero-asymptote
exponential fitted to calibration-only 109 after the discharge gave a median
$\tau = 1.73$ s (IQR 1.40–2.21 s) over 137 resolved even-shot fits. Another
59 fits approached the upper bound and did not resolve a decay time.
The two estimates use different signals, windows and selection criteria.
Their discrepancy calls a common single-pole model into question. Neither
estimate establishes the circuit's RC constant or the origin of the step.

## 3. Correction of the tail (`correct_ip_tail.py`)

The correction acts on calibration-only 109 (`vest_plasma_rogowski_current`)
in two steps:

1. **Leak inversion** under a provisional single-pole model from $t_0 = 0.20$ s:
   $y_c = y + \tau^{-1}\int_{t_0}^{t} y\,dt'$, with $\tau$ the median post-step
   decay fitted on **even** shots only.
2. **Step removal**: $S$ = mean of $y_c$ 30–80 ms after the discharge end
   (Ip below 5 % of peak). $S$ is subtracted from the end onward. Nothing
   before the end changes except through the leak term.

**Odd** shots are held out of the decay fit only. Each supplies its own
$S$. The later window runs from +80 ms to 10 ms before the record ends.
Mean and RMS about zero there measure residuals after both operations.
Numbers are in `ip_tail_summary.json`.

Held-out odd shots (n = 1,239), medians by peak current, kA:

| peak Ip | n | tail 30–80 ms, production | fitted step $S$ | flat-window mean, calibration-only | flat-window mean, corrected | flat-window RMS, calibration-only → corrected |
| --- | --- | --- | --- | --- | --- | --- |
| 30–100 kA | 613 | −0.06 | −0.10 | −0.92 | −0.78 | 1.65 → 1.74 |
| 100–150 kA | 241 | −0.26 | −0.11 | −1.90 | −1.55 | 2.03 → 1.82 |
| 150–200 kA | 211 | −3.83 | −3.40 | −4.66 | **−1.08** | 6.72 → **1.42** |
| 200–250 kA | 105 | −8.98 | −7.37 | −7.77 | **−0.60** | 10.82 → **1.17** |
| ≥ 250 kA | 69 | −0.49 | −0.20 | −5.81 | −0.83 | 14.2 → 1.53 |

In the bins above 150 kA the median later-window mean moves from
−5…−8 kA to within about 1 kA of zero, and the median RMS falls
from 7–14 kA to 1.2–1.5 kA. In the lowest bin RMS rises slightly.
The remaining negative medians do not isolate an error in $\tau$. Before
the discharge end the correction changes Ip only through the leak term;
the per-shot maximum change has a median of 0.5–1.3 kA in the bins at or
above 100 kA. The original exploratory review flagged about 50–60 possible
peak glitches outside the plotted range (e.g. a spike reported as 699 kA
on 48767). They were retained in the medians. Treat the ≥ 250 kA bin
with caution. Section 4 uses a different selection and a leak-corrected
109 trace, so its −11 kA median cannot establish how much glitches
affected the production median here.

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
| before the discharge | baseline | baseline, quiet window | leak-corrected 109 before 275 starts, then 275 integral anchored to the quiet mean of 109 |
| ramp-up, flat-top | analog integral, aliased pickup | dI/dt at 2 MHz, unsaturated | 275 integral × fitted gain |
| quench, 275 on its rail | analog integral | clipped | jump of leak-corrected 109 relative to $J$ |
| after the 275 record (0.36 s) | the only record | none | leak-corrected 109 + offset at handover |

* $J = G\int (v_{275} - b)$ over unsaturated samples only. Saturated samples
  (at a rail of the record's ADC range) are widened by 5 µs, and stretches
  closer than 1 ms merge into one cluster.
* $G$ is fitted per shot to leak-corrected 109 on clean 1 ms bins between
  the quiet window and the peak. Median $G$ = 4.777e7 A/(V·s) on the 2 V
  range, 4.851e7 on 5 V.
* Across each cluster the hybrid takes the change of $(109 - J)$, from means
  over ±0.5 ms windows on either side.

The original study reports a survey selection of consistent shots with
`peak_abs_109_v >= 1`. The aggregate `hybrid_summary.json` records 929
reconstructions and 50 failures. It does not list individual shots.

**Archival figure** [Hybrid population](figures/hybrid_population.png).
The right-hand panel title offers an unverified interpretation. The comparison
does not establish the timing or mechanism of the step.

![hybrid shots](figures/hybrid_shots.png)

### Q1: where 275 never saturates, does its digital integral remove the tail?

**The median hybrid tail is close to zero in the unclipped subset.** All
28 shots with no detected rail sample fall between 100 and 150 kA. During
the 275 record the hybrid uses its integral without a 109 jump. The script
estimates the offset 8–3 ms before that record ends and uses 109 plus the
offset afterwards. The original notes quote 0.349–0.354 s for the offset
window. Use the record-relative rule above for the current script.
The 30–80 ms tail window can therefore include 109.

| peak Ip | n | 109 tail (leak-corrected) | hybrid tail |
| --- | --- | --- | --- |
| 100–150 kA | 28 | −0.69 kA (IQR −0.93 … −0.31) | **0.00 kA** (IQR −0.05 … +0.31) |
| ≥ 150 kA | 0 | — | — |

There are **no unclipped shots at 150 kA or above in this sample**.
The comparison cannot test the large step directly. For
contrast, on clipped shots the 109 tail is +0.15 kA at 100–150 kA (n=334)
and −5.0 kA at 150–200 kA (n=322).

### Q2: does the 275 clipping size correlate with the 109 step?

The step proxy here is the mean leak-corrected 109 tail, distinct from
the measured cluster jumps. Its Spearman correlations are given below.

| subset | n | positive-rail samples | saturation duration | negative-rail samples | peak Ip |
| --- | --- | --- | --- | --- | --- |
| all | 929 | **−0.69** | −0.65 | −0.57 | −0.48 |
| 100–150 kA, clipped | 334 | −0.61 | −0.41 | −0.38 | |
| 150–200 kA, clipped | 322 | −0.62 | **−0.71** | −0.71 | |
| ≥ 200 kA, clipped | 245 | −0.16 | −0.17 | −0.17 | |

The counting window runs from 2 ms before the peak to 2 ms after the
discharge end. Duration uses the widened mask, while rail counts use
the original samples.

The association persists within the two lower current bins and weakens
above 200 kA. A ceiling effect is possible. Quench severity could affect
both signals, so the correlations alone cannot identify a mechanism.

### What the cluster bound test can resolve

On clipped shots the median hybrid tail is close to the median 109 tail
(−10.5 vs −11.7 kA at 200–250 kA, n=164). The original notes report about
1.3 kA less negative overall above 200 kA, while the summary gives separate
bins. The hybrid could inherit a step
across a clipped cluster or through its later reliance on 109. Agreement
cannot locate the step. The exploratory +5 ms observation in section 2
argues for early onset but does not resolve individual clusters.

Assuming hard clipping and a valid positive gain, a clipped sample gives
a lower bound on $|v|$. Keeping those samples in $G\int (v_{275}-b)\,dt$
gives a lower bound on the current change for positive-only clipping and
an upper bound for negative-only clipping. A violation could indicate
additional signal loss in 109.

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
| 5 kA | **13** | 55 |
| 10 kA | 0 | 30 |

Without a margin: 367 positive-only and 437 negative-only clusters satisfy
the bound, and 1104 clipped on both rails bound nothing. The allowed side
is physically allowed (the true change may exceed the bound), so it is a
scale, not a null. The 13 clusters beyond 3σ plus 5 kA are candidates
for further checks of lag and gain. The original notes describe all 13
as positive-only. The summary gives the count at this margin without a
polarity breakdown or shot IDs. Mixed clusters give no one-sided bound.

## Shot examples and evidence

### WP1 survey examples

`field_275_survey.csv` records channel status, rail counts, gain and pair
verdict per shot. Labels such as `consistent` and `inconsistent` come from
the WP1 fit. They describe outcomes and provide no independent evidence
that the examples were selected before fitting.

| shot | role |
| --- | --- |
| 46495, 46497 | pre-carbon, unclipped, consistent |
| 46502, 46504 | pre-carbon, clipped, consistent |
| 47122, 47125 | carbon era, unclipped, consistent |
| 48088, 48090 | carbon era, clipped, consistent |
| 47110–47113 → 47114–47117 | across the carbon change |
| 44350 | 275 flat, 109 active |
| 45670 | 275 extrema near ±0.2 V, inconsistent |
| 44900, 44917 | positive fitted gain, inconsistent |
| 45869 | no detected rail hits, consistent |
| 44823, 44825 | 5 V range, clipped, consistent |
| 47517 | 2 V range, clipped, consistent |

### Exploratory tail and hybrid examples

These original observations lack committed per-shot tail or hybrid metrics.
The WP1 rows and aggregate summaries cannot verify the following values.

| shot | reported observation |
| --- | --- |
| 45869 | no appreciable tail in 109 or the hybrid |
| 44823 | cluster example in the bound discussion, excess −8.8 kA at σ 0.5 kA |
| 44825 | separate example in the shot list, 277 kA and a positive-rail cluster below the bound |
| 47517 | reported peak 498 kA, five clusters, 109 tail −8.6 kA and hybrid tail −0.1 kA |

The two 5 V shot references remain distinct. Resolving their cluster
assignments requires per-shot output. For 47517, neither peak amplitude
nor WP1 consistency establishes waveform validity or successful correction.

## What this does not change

Running these study scripts does not change `magnetics.ip`, the FL10 shot
eras, `vest.yaml` or EFIT/VFIT inputs. The study adds no 275 mapping or
shot boundary. Its step subtraction differs from the guarded correction
in the current production mapping.

## Open questions and next steps (#2516)

* **Decay estimates.** WP3 could compare single- and two-pole models on
  matched unsaturated shots at full resolution and test sensitivity to
  the chosen time windows.
* **Possible quench losses.** Propagate lag and gain errors per cluster.
  WP5 bench tests could check op-amp slew, output limiting and the V/F
  stage as possible mechanisms.
* **Mixed clusters.** Most clipped stretches hit both rails, where the
  bound test says nothing.
* **A tail-free reference above 200 kA** needs 275 on a wider range (the
  5 V range still saturates at about 4.6 V) or an independent current
  measurement (e.g. EFIT Ip from the outer magnetics).
