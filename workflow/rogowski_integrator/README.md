# Field 275: is the raw inner-Rogowski signal usable? (#2516 WP1)

Production `magnetics.ip` is built from field 109 (RC03), the inner Rogowski
coil after an analog integrator. VEST operations say SQL field 275 holds the
same Rogowski signal *before* integration on recent shots. If that is true and
the two can be paired, the integrator's response can be measured from data
(#2516 WP2-WP4) instead of assumed. This directory answers the prerequisite,
read-only question: **on which shots does field 275 exist, and on which of
them does it behave like the input of the chain whose output is field 109?**

```bash
PYTHONPATH=$PWD python workflow/rogowski_integrator/survey_field_275.py \
    --shots 41000-49289 --cache /tmp/f275.jsonl \
    --table workflow/rogowski_integrator/field_275_survey.csv \
    --meta  workflow/rogowski_integrator/field_275_survey_meta.json
```

It needs live VEST SQL access. `--cache` makes it resumable, and disjoint
`--shots` ranges can run in parallel into separate caches that are then
concatenated. The committed table was produced on 2026-12-02 over
41000-49289, the latest shot at that time. That is 8,286 shots and 5,890
field-275 records, with no read errors.
`test/test_rogowski_integrator_survey.py` pins the classification and the fit
on synthetic truth. It needs no SQL.

## Provenance of what is known

| statement | source | status here |
| --- | --- | --- |
| 275 is the Rogowski signal before integration; 109 is after | VEST operations / user, 2026-12-02 | **supported** on consistent shots: 109 is a fixed multiple of the running integral of 275 (below) |
| `shotDataField` labels 275 `HI_PlasmaCurrent`, unit `A` | SQL | **wrong label** (user, 2026-12-02). The script reads no meaning or unit from it and records it in the meta file only as provenance |
| the first 275 record is in the 44000s | user, as a search seed | rows exist from **41751**; the first record consistent with 109 is **44795** |
| V/F input/output pair used, Amp./LPF ports unused; two LTC1050CN8 on a custom PCB | photographs / user | not testable from the database (WP5) |

## How a shot is judged

Each 275 record gets one status:

| `status_275` | means |
| --- | --- |
| `missing_shot` / `missing_field` | no shot row, or a shot with no 275 row in either waveform table |
| `placeholder` / `nonfinite` / `load_failed` | a row with fewer than 3 samples, non-finite values, or a read that returned nothing |
| `flat` | peak-to-peak below 50 quantization steps (about 3 mV), i.e. a DC level with ADC noise |
| `active` | anything else |

`active` is **not** the same as usable. Before 44795, and on scattered shots
after it, 275 is active but carries something other than the Rogowski
derivative. So every active 275 record that has an active 109 record is
fitted:

$$
v_{109}(t) = a + K \int_{t_0}^{t-\delta} \bigl[v_{275}(t') - \bar v_{275}^{\,\mathrm{quiet}}\bigr]\,dt' + d\,(t-t_0)
$$

over 0.26-0.36 s, the overlap of the two records. The integral is taken on the
2 MHz grid of 275 and only then sampled at the 109 times. Both sides are then
averaged over the same 1 ms bins (see the pickup finding below). The lag
$\delta$ is searched over ±200 µs. The fit gives the verdict:

| `pair_verdict` | rule |
| --- | --- |
| `consistent` | $R^2 \ge 0.9$ and $-600 < K < -380\ \mathrm{s^{-1}}$ |
| `small_signal` | not consistent, and the 109 excursion is below 0.1 V: noise and pickup dominate, so a low $R^2$ says nothing about the chain |
| `inconsistent` | neither of the above |

The gain band is a coverage criterion, not a calibration. It is wide around
the population median so that it admits the clipping bias (below) and rejects
records that are some other signal, which have $K$ of either sign from
$10^2$ to $10^7\ \mathrm{s^{-1}}$.

This fit tests whether the two channels look like one chain. It is **not** an
absolute calibration: the 275 front-end gain is uncharacterized. It is also
**not** WP3's transfer-function identification: no leak term is fitted, and
1 ms bins cannot resolve a lag of tens of µs.

## Findings

### Availability and coverage (verified from SQL)

| shots | what field 275 holds |
| --- | --- |
| 41751-44794 | rows exist (in `_2` from 41751, in `_3` from 42669), but **no record is consistent with 109**. Mostly flat DC levels. 42675-42746 (2024-06, 2-4 µs sampling) and 44170-44343 (10-50 mV peak-to-peak while 109 shows full discharges) are active but are some other signal. **Out of scope for the analysis**, as the user directed for this early period |
| **44795** (2024-11-28 17:10) onward | the paired era. 44794, 14 minutes earlier, is flat |
| 44795-49289 | 4,495 shots: 3,885 active, 193 flat, 416 without a 275 row, 1 load failure |

In the paired era, a 275 record is **intermittent shot by shot**. It is not
bounded by eras:

* Flat runs of 5 or more shots: 45039-45076, 45332-45361, 45370-45381,
  45403-45432, 45600-45635 (interrupted), 45655-45663, 45758-45765,
  48828-48864. Most of them are real discharges: 388 of the 468 flat records
  after 44170 have a 109 excursion above 0.2 V. "Flat" therefore means the
  channel did not record, not that the shot had no plasma. 117 of the flat
  records have 250,000 samples at 0.4 µs (45332-47346), a different DAQ
  setting.
* Runs of 10 or more shots with no 275 row: 45636-45654, 46270-46294,
  47033-47089, 47195-47226, 47653-47721, 48275-48308, 48393-48404,
  48816-48827.
* 82 large discharges (109 excursion of 1 V or more) have a 275 record of only
  about 0.2 V peak-to-peak and fail the fit, e.g. 45665-45676. Their
  neighbours 45664 and 45677 clip normally and are consistent.

Every judgement is in `field_275_survey.csv`. Missing and unjudged shots are
rows too: knowing which shots could not be judged is part of the answer.

### Timebase and acquisition

* **275 is a fast-DAQ record and 109 is a slow-DAQ record.** 275 has 200,000
  samples over 0.26-0.36 s (0.5 µs) after the loader's fast-trigger offset.
  109 has 25,000 samples over 0-1 s (40 µs). Pairing them needs the two time
  axes reconciled. Same channel family does not mean same DAQ.
* The stored time strings carry 7 significant digits. The per-sample
  differences are therefore quantized, and the survey takes
  dt = span / (n - 1).
* **275 clips at -2.04717 / +2.04769 V.** These rails were observed, not taken
  from documentation. 1,692 of the 3,868 fitted paired-era shots (44 %) reach
  a rail. Big discharges saturate the input during the fastest dI/dt.

### 275 behaves like the input of the 109 chain (paired era, consistent shots)

2,362 of the paired-era shots are consistent. The relative gain $K$, in
$\mathrm{s^{-1}}$:

| era | 275 clipped? | n | $K$ median | $K$ IQR | drift $d$ median [V/s] |
| --- | --- | --- | --- | --- | --- |
| 44795-47113 (pre-carbon) | no | 465 | **-478.3** | -479.2 … -477.5 | 0.047 |
| 44795-47113 | yes | 666 | -481.7 | -487.9 … -479.0 | 0.321 |
| 47114- (carbon, #214/#216) | no | 331 | **-481.8** | -485.3 … -478.8 | 0.032 |
| 47114- | yes | 900 | -490.8 | -512.4 … -481.5 | 0.814 |

* **The unclipped pre-carbon gain is stable to about 0.4 %** (IQR) across
  465 shots. Its sign is negative: 109 is the inverted integral of 275.
* **Clipping biases $|K|$ upward, as predicted.** A clipped input loses area,
  so the fit raises the gain to make up for it. The median $K$ goes from
  -479.7 (2-49 rail samples) to -481.4, -486.3 and -498.1 (500 or more rail
  samples). The drift term grows 6-25× at the same time. Clipped shots must
  not be used to estimate the gain, and a correction must not be fitted on
  them.
* The carbon-era shift from -478.3 to -481.8 is 0.7 %. This survey does not
  say whether it is electronics, a gain change or residual pickup.
* For scale only: if the 275 path had unit gain, $K$/2e-5 would give
  $M_R^{-1} = 2.39\times10^{7}\ \mathrm{A\,V^{-1}\,s^{-1}}$
  ($M_R \approx 42$ nH). That rests on an unverified gain and is an
  interpretation, not a result.

### A high-frequency pickup the slow 109 DAQ aliases (representative shots)

46497 and 46500 show a 630-645 kHz band in 275 after about 0.31 s. In 109 it
appears as a 10 kHz line (635 − 25 × 25 kHz = 10 kHz) of 0.1-0.3 V. An ideal
integrator with $K \approx 480\ \mathrm{s^{-1}}$ would leave about
$5\times10^{-5}$ V of a 0.4 V, 635 kHz input. The 109 path therefore carries
this band through a route other than ideal integration (pickup after the
integrator, or op-amp feedthrough), and the slow DAQ samples it without
visible anti-aliasing. 48200 shows a different band (207/337 kHz). This is
checked on three shots, not on the population. It is why the fit uses 1 ms
bins: unbinned, $R^2$ measures the alias, and the test file pins this effect.

### Open observations, not conclusions

* **Low-current and PF-dominated shots.** About 55 % of the `inconsistent`
  records have $K > 0$. Most have a 109 excursion of 0.16-0.42 V (IQR), e.g.
  44900 and 44917. The breakdown spike integrates to a step of the right sign,
  but the slow PF-driven part of 109 is in antiphase with $K\int v_{275}$. A
  plain polarity swap would keep $R^2$ high, so this is not one. It is input
  for WP2/WP4's separation of pickup from electronics.
* **47114-47117** are vacuum/commissioning shots (`small_signal`), and
  47118-47120 have no 275 row. The physical transition (47114) and the legacy
  processing switch (47117) therefore cannot be told apart on 275.

## Representative shots

Chosen before any WP3 model fit, as WP1 requires:

| shot | role |
| --- | --- |
| 46495, 46497 | pre-carbon, unclipped, consistent |
| 46502, 46504 | pre-carbon, clipped, consistent |
| 47122, 47125 | carbon era, unclipped, consistent |
| 48088, 48090 | carbon era, clipped, consistent (clipping bias visible in $K$) |
| 47110-47113 → 47114-47117 | across the carbon change: consistent, then commissioning |
| 44350 | discharge with 275 flat (channel not recording) |
| 45670 | large discharge, 275 only about 0.2 V, inconsistent |
| 44900, 44917 | low current / PF-dominated, antiphase slow component |
| 49287-49289 | latest consistent shots at survey time |

Rapid quenches, IREs and suspect-baseline cases are not yet picked. That needs
a per-shot event classification this survey does not make.

## What this does not change

No production path reads anything here. `magnetics.ip`, the FL10 shot eras,
`vest.yaml` and the EFIT/VFIT inputs are unchanged. No 275 mapping is added,
and no shot boundary is written into configuration: a boundary in
configuration would claim more than "first consistent record in this table".

## Next (#2516)

* **WP2**: integrate 275 on the consistent, unclipped shots and compare it with
  calibration-only 109 (`vest_plasma_rogowski_current`) and production
  `vfit_plasma_current`, with the post-discharge tail as the target.
* **WP3**: fit the leaky model
  $y-y_0=-K\int u\,dt-\lambda\int y\,dt+d\,(t-t_0)$ on held-out consistent
  shots, at full time resolution for the lag.
* Repeated reads of the representative set may come from the vestserver
  FileDB raw dump. First check that the dump holds 275 at full 2 MHz length.
