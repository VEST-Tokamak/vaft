# PF-triggered magnetic drift survey (#2585)

Offline, report-only evaluation of the additive ramp some magnetic sensors pick
up from the PF onset (first seen on the outboard U-04..U-01 probes from shot
49197, #2580). Nothing here changes a production signal or validity.

`drift_survey.py` drives `vaft.validation.magnetic_drift` and
`vaft.process.signal_processing.fit_triggered_ramp`:

| subcommand | what it measures |
|---|---|
| `detect` | per shot, every channel's M0/M1 fit on the vacuum window (no reference) |
| `reference` | per-channel slope median and spread from a shot range of `detect` lines |
| `holdout` | plasma-free shots: fit the first 12 ms (plus `--bracket` interval), predict 12–30/30–60/60–100/100–200 ms |
| `postplasma` | plasma shots: ramp rate implied by measured − fitted vacuum model after Ip has ended |
| `figure` | one channel: measured, M0/M1, residual, fit support, extrapolation interval, correction ±1σ |

```bash
python drift_survey.py detect --root /srv/vest.filedb/omas --shots shots.txt --output detect.jsonl
python drift_survey.py reference detect.jsonl --first 48000 --last 49166 --output reference.json
python drift_survey.py holdout --root /srv/vest.filedb/omas --shots noplasma.txt --output holdout.csv
python drift_survey.py postplasma --root /srv/vest.filedb/omas --shots plasma.txt --reference reference.json --output late.csv
python drift_survey.py figure --root /srv/vest.filedb/omas --shot 49302 --channel U-01 --reference reference.json --output 49302_U-01.png
```

The shot lists are arguments, not committed tables. Record the invocation with
the output. The results of the first survey (2026-12-04) are in the #2585 comment
thread.

## What the first survey found

- **On the 12 ms vacuum window of a plasma shot, a slope alone is not
  evidence of drift.** Healthy channels fit ramp slopes of order 1 T/s with
  heavy tails, because the coil+wall model's error projects onto the ramp
  regressor. The within-shot slope uncertainty is dominated by that structured
  residual (lag-1 autocorrelation ≈ 0.97). The check therefore judges a slope
  against the same channel's slopes on reference shots, and only the excess
  over that reference counts.
- **The drift is PF1-associated and keeps its rate after PF1 switches off.**
  Among the plasma-free shots from 49197, only the PF1 shots (49267, 49286)
  drift. Over 80 ms, through PF1 switch-off at 44 ms, a linear ramp fits
  U-04..01 (residual 0.02–0.05), and ∫I_PF1 does not explain U-04/03/01
  (0.23–0.59).
- **The vacuum-window excess overestimates the sustained rate.** After the
  plasma ends, the implied rate tracks the excess closely from shot to shot,
  but at 0.78× its size. Extrapolating the 12 ms ramp into a held-out
  30–100 ms band leaves errors of 0.3–1.2 vacuum swings. On a shot without
  drift (49225), the same extrapolation does harm: errors reach up to 1.7
  swings.
- **Detection reach and false positives:**
  - U-01/03/04 are detected on 69–80 of 81 plasma shots from 49197, while
    U-02's drift (−0.5 T/s after the plasma) is not.
  - On channels the QA keeps valid, the false-positive rate is 0.5% next to
    the reference era and 10–11% two eras away.
  - Read the reference era off the PF scenario and the wiring history.

## Bracketed estimator (second pass)

`--post-plasma WAIT HORIZON` (`detect_magnetic_drift(post_plasma=...)`) adds a
plasma-free interval after the plasma to the fit, so the slope is interpolated
across the plasma. `holdout --bracket 0.060 0.100` emulates that gap on
plasma-free shots.

- **Held-out interpolation, 30–60 ms band:**
  - The error falls to 0.02–0.10 swing on the drifting U-04..01, against
    0.26–0.72 extrapolated and 0.52–1.53 uncorrected.
  - On non-drifting shots it stays at 0.01–0.03 (49225's model-error slope
    of −1.1 to −1.8 T/s becomes −0.05).
  - For valid probes, the population median is 0.13 against 0.98
    extrapolated and 0.57 uncorrected. The fit is worse than no correction by
    more than 0.05 swing on 2% of them, against 54% for extrapolation.
- **Plasma shots:** the bracketed slope is 0.75–0.81× the 12 ms one, which
  matches the independent post-plasma ratio of 0.78.
- **Detection is weaker in bracketed mode.** Bracketing removes most
  model-error slope (reference medians ≈ 0), but the reference spread of
  U-01/03 stays about 0.3–0.4 T/s. Scores come out around 4, so most calls
  are `inconclusive`.
- **The reference must exclude drift episodes.** Bracketed slopes expose an
  earlier episode, about 47000–48300: U-01 at +1.3…+1.6 T/s, U-04 and L-05 at
  +0.4…+0.8. The bracketed reference is therefore 48600–49166.
- **Array QA on 74 plasma shots from 49197**, with the 12 ms check flagging
  and each correction sizing the slope:

  | | none | 12 ms excess | bracketed excess |
  |---|---|---|---|
  | mean valid probes | 51.0 | 52.6 | 54.0 |
  | U-01 / U-03 / U-04 fail | 59 / 73 / 64 | 67 / 11 / 1 | 38 / 20 / 10 |
  | U-02 / U-07 fail (not corrected) | 46 / 50 | 14 / 9 | 0 / 2 |

  Array consistency is not ground truth. U-01 still fails on half the shots.

The candidate correction is **not** enabled anywhere. The bracketed slope is
the better-qualified estimate. Using it in production is a policy decision;
see #2585.
