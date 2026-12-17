# VEST historical EC power channel evidence

The table describes VEST FileDB raw exports and their stored legacy
conversions. A fitted conversion establishes how a stored number was
produced. Absolute W require a validated RF activity window, detector
range, attenuation chain and measurement plane. Other EC sources remain
outside the standard 6 kW `ec_launchers` power mapping.

## Upper 2.45 GHz, 10 kW

- The 2023-12-01 operations test report, slides 3 and 7, identifies
  ZX47-40+, forward field 228 → 232 and reflected field 230 → 234
  (input V, stored unit W). The reported measurement plane is
  after the circulator and before the 3-stub tuner. The test notes identify
  a 7 m SS402 SMA cable and a 10 m SMA-to-BNC segment estimated using
  LMR-200-FR. A dummy-load result with 70 dB attenuation describes a bench
  configuration. The 2023-12-08 report shows a second detector pair on the
  opposite side of the circulator. The DAQ-to-coupler wiring for 229/231
  remains unconfirmed.
- Shot 43389 has all four raw/legacy pairs on their native clock, and all
  four voltages change at about 295–305 ms. This is evidence of four
  recorded detector traces in one shot. In the archival sample for shots
  44261–44304, 228/230 exist in all 44 shots, 232/234 in 32, and 229/231
  are absent. Keep the numbering of the acquisition pairs independent
  of the number of RF sources.
- Fits of `log10(stored_field) = m V + c` recover
  `(m, c) = (−7.434084, 4.27828)` for both directions on shot 41766,
  and approximately `(−4.016064, 10.222892)` for both on shots 42006,
  43389 and 44261. The latter agrees with the listed `vest_conversion.m`
  expression. The dates of the conversion revisions remain unverified.
- The 2024-03-08 test report (slide 4) reports a roughly 6 kW forward
  average on one 10 ms test. The report has been preserved in the FileDB
  ECH test-record archive. For shot 44261 the legacy 232 field peaks at
  26.26 MW despite matching the stored conversion. Byun et al. report
  4 kW for this shot and an upper X-mode source at Z = +0.98 m.
  Establish the campaign RF reference plane and attenuation before
  converting to launched power. The exact port and aperture pose remain
  open. [Byun et al. (2025)](https://doi.org/10.5757/ASCT.2025.34.1.31)

## 7.875 GHz klystron

- Preserve 96 → 249 as oscillator output, 97 → 250 as forward, and
  98 → 251 as reflected. The September 2020 ShotLog names the source at
  shots 28942 and 29035. On shot 28942 the three processed fields match
  their corresponding raw time bases (25,000 samples, 40 us). The
  historical 4MU10 assignment (nominal IMAS phi = 240°, Z = +0.360 m)
  is consistent with the 2019 vessel CAD. Confirm the launcher and
  polarization with an installation or wiring record.
- On shots 25297, 28942 and 29035 the archived conversion is reproduced
  by slope approximately −4.2552 per volt and intercepts 4.477, 7.858,
  7.707, respectively, in `log10(stored_field)`. The fit residual
  is about 0.00021 dex at the 95th percentile. On shot 44261 the
  oscillator pair alone follows the separate catalogued coefficients
  (−4.2689, 5.0144). This sample has an invalid negative detector
  baseline. A field can retain a conversion after the device era.
- Shot 28904 records source-off and the three detector inputs are at
  −5 V. At shot 28956, forward/reflected baselines near 0 V yield tens
  of MW after the legacy conversion. These traces demonstrate why an
  RF activity and detector validity mask is required. A common absolute
  calibration, precise era boundaries and the hardware status of the
  later fields remain open.

## Early upper/lower 3 kW and the ECH diagnostic pairs

The April 2013 ShotLogs distinguish two upper/lower 3 kW units and
the main 6 kW system. A read-only scan of 42,469 successful FileDB
manifests with a raw file found these occurrences:

| Raw fields | Raw occurrence count and span | Stored fields | Stored occurrence count and span |
| --- | --- | --- | --- |
| 159/160 | 519, 3251–23232 | 164/165 | 325, 3289–23199 |
| 161/162 | 150, 3251–3444 | 166/167 | 64, 3289–3444 |

These spans contain gaps and are coverage bounds. Shots 3289, 3381 and
3438 reproduce the 6 kW-style legacy log transform for all four
diagnostic fields on their native axes. The common pulse timing also
appears on fields 27/28 and 97/98 in some of these early shots. The
2013 antenna-to-detector wiring and the source feeding 97/98 at that
time remain unknown. Fields 2 and 3 have
current-monitor labels. Their signal quantity and scaling have not been
verified as RF power. Leave upper/lower ordering, calibration and
launcher identities open.

## Candidate correction and validation

### 10 kW: check the stored power unit first

The later `vest_conversion.m` expression is
`stored = 10 ** ((V - 0.9768) / -0.249 + 6.3)`.
If its detector term represents an estimate in dBm and `6.3` applies
a 63 dB correction to that estimate, the expression produces a number
in mW. Under that interpretation the candidate conversion is
`P_coupler_W = stored / 1000`. This interpretation preserves the
measured slope and shifts the result by 30 dB. Confirm the original
unit convention and the separate forward/reflected loss budgets. The
2023-12-08 detector test used a 10 MHz signal, and the 70 dB entry in the
December 1 report is for a dummy-load test. An absolute installed
2.45 GHz calibration still requires measurements of that RF chain.

A campaign check used the native samples in `[296, 304) ms`. Of shots
44261–44304, 32 have both stored directions on aligned clocks and 12
lack the stored pair. In shot 44261, the mW interpretation gives
an unmasked directional median of 4.05 kW forward. Retaining samples
with both voltages in the trial interval 0.50–2.10 V leaves 181/200
samples and gives a forward median of 4.31 kW and a pointwise net
median of 4.03 kW. The paper reports 4 kW at a power coupler. This
agreement supports testing the unit interpretation.

The same trial range leaves a 24.50 kW net sample on shot 44261,
surrounded by samples around 2–3.5 kW, and a 101.06 kW sample on
shot 44268 surrounded by much smaller values. Shot 44291 passes the
voltage cut for just 2/200 samples. A voltage-only gate cannot support
a physical power trace. Establish RF activity from independent shot
timing and generator status, then qualify sustained detector response
and impulse pickup against independently measured RF. Report rejected
samples and keep gaps explicit. Use a calibration fit for each channel,
attenuation configuration and applicable campaign. Validate against
shots and test records excluded from the fit.

### Adopted candidate and independent checks

The 10 kW mW interpretation is adopted for an opt-in study of shots
44261–44304. The evaluator uses the raw directions even if the legacy
stored fields are absent. It requires the caller's independently
supported RF state and an explicit half-open DAQ window in seconds.
It reports candidate coupler statistics and retains the peak as a
quality diagnostic.

```sh
python -m vaft.validation.studies.ec_launcher_cad_266.upper_ec_candidate 44275 path/to/vest_44275_daq_raw.json.gz --window-s 0.296 0.304 --rf-state on
```

The November 2–3 ShotLog provides estimates for shots other than
the original 44261 comparison. The replay used 296–304 ms, with a
trial 0.50–2.10 V sample cut and no fitted scale factor.

| Shot | ShotLog observation | Forward median (kW) | Paired net median (kW) |
| --- | --- | ---: | ---: |
| 44275 | About 4 kW | 3.61 | 3.58 |
| 44276 | About 3 kW | 3.07 | 2.89 |
| 44277 | About 3.5 kW | 2.99 | 2.97 |
| 44291 | No ECH | — | — |

The directional medians agree with the logged scale within about
0.51 kW, and the off control gives no candidate power. Shot 44275
has no stored 232/234; the replay derives the candidate from 228/230.
The 44276 net peak is still 23.94 kW and illustrates the unresolved
transient problem. The ShotLog does not identify an independent
meter for the three estimates. The separate March 2024 commissioning
report gives an average near 6 kW, but its measurement plot has no
verified corresponding DAQ shot. The March 8 ShotLog sessions
41967–41973 concern BES. A matched reference-meter trace or a bench run
record remains needed for absolute validation.

### 7.875 GHz: establish activity before evaluating the conversion

For the 100–360 ms sample window, the 2020 test shot 28942 has stored
forward/reflected medians of about 1.11 kW and 58 W. Shot 28956 has
both detector voltages near 0 V and yields approximately 72.7 MW and
50.7 MW, respectively. Shot 28904 has the −5 V rail in the source-off
record. Reject unsupported voltages and DAQ rails before the exponent.
Use klystron HV/trigger and measured RF evidence to distinguish
oscillator output from amplified or injected RF. The historical
coefficients from the active-era samples apply only after the
frequency response, calibration range and attenuation era are
established. Verify the stored unit for this detector chain separately.

### 6 kW: propagate each direction to the aperture

Use the existing per-direction conversion for the compatible coupler
estimate. For a matched passive path, let `T_f` and `T_r` be the
one-way power transmission for the forward and reflected directions.
The aperture net estimate is `T_f * P_f_coupler - P_r_coupler / T_r`,
with both powers aligned in time. The reflected term is divided because
the reflected wave has already traversed the path toward the coupler.
A materially mismatched path requires calibrated two-port parameters
and directional measurements. With an unavailable reflected trace or
an unverified path loss, the aperture net remains unknown.

For each direction, fit detector input dBm against voltage at the
operating frequency across the measured linear range, then add the
measured coupling and attenuation in dB and convert explicitly with
`10 ** ((dBm - 30) / 10)` W. Store the measurement plane, fit bounds,
applicable shot era, and uncertainty with the coefficients. Use the
vendor curve as a starting point for the fit. [Mini-Circuits application
note AN47-001](https://www.minicircuits.com/appdoc/AN47-001.html)

### NAS plots and the 44276 transient

Searches of the campaign author's NAS power and oscilloscope folders,
shot-number filenames, and adjacent operations decks did not identify a
separate scope trace or reference-meter export for shots 44275–44277.
The November 4 operations presentation
(`EBW20241104PF2ForceBalance.v3.pptx`, slides 8–10) shows upper EC power
in kW and cumulative energy in kW·s for 44276, 44277 and 44278. The
44276/44277 curves end around 0.029–0.030 kW·s at 305 ms. The figures
are embedded images with no attached numeric workbook or meter file.
A replay with the mW-to-W correction and trial phase exclusion gives
0.0302 and 0.0308 kW·s over 295–305 ms, respectively, using linear
interpolation for this comparison only. The figures corroborate the
scale used in the campaign analysis. Their meter provenance is unknown.

The 44276 candidate peak occurs at 300.212 ms. Field 228 falls to
0.7066 V for one native sample, and field 230 changes at the same sample.
The candidate net is 23.94 kW, between 4.17 and 3.84 kW on adjacent
samples. Fields 228 and 230 share the native 40.0016 µs clock. Their
largest positive excursions recur every five samples (200.008 µs).
The same phase pattern occurs in shots 44286 and 44291 with the ShotLog
marking no ECH, and in shot 44292 with a failed HV application. In the
296–304 ms window on 44276, all 65 steps above 0.28 V on both channels
have the same sign. The evidence favors shared electrical pickup in
the measurement chain. A synchronized independent capture is still
needed to isolate the component producing it.

Trial exclusion of native sample index modulo five equal to zero on
44276 changes its net median from 2.89 to 2.95 kW and reduces its
maximum from 23.94 to 12.49 kW. The residual peaks and the unverified
hardware origin make this a diagnostic comparison. The replay applies
its documented voltage cut and retains peak statistics.

### Read-only verification for other EC channels

Use `python -m vaft.validation.studies.ec_launcher_cad_266.verify_legacy_ec_power`
with an archived shot, its raw dump, and the group `6kw`, `7.875ghz`,
or `diagnostics`. This validation compares archived conversions on matching
native clocks and reports missing inputs and coefficient mismatches.

| Shot | Result |
| --- | --- |
| 23120 | Both 6 kW pairs match the catalogue. |
| 28942 and 28956 | All three 7.875 GHz pairs match the historical coefficients. The latter stores tens of MW from near-zero voltages. |
| 29032 | Raw 96–98 available; all three stored fields missing. |
| 44261 | Oscillator 96 → 249 matches the catalogue variant; both directional pairs are missing. |
| 3289 | All four 159–162 → 164–167 pairs match the catalogue; source assignments stay unresolved. |
