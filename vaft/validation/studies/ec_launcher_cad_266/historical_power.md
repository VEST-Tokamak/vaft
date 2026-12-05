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
