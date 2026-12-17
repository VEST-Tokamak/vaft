# Issue #266: 6 kW ECH launch condition from CAD

`extract_launcher_geometry.py` (run as `python -m vaft.validation.studies.ec_launcher_cad_266.extract_launcher_geometry <file.stp>`) reduces the EC officer's `MID 6KW ECH ASSY.stp` to the
launch condition stored in `vest.yaml` under `0: ec_launchers: beams: ech_6kw`. The STEP
file was received on 2026-09-21 and has sha256 `a4f7b9dd…711c`. It is 9.4 MB and is not in
the repository; ask on #266 for a copy.

The file is an AP214 export from Inventor 2026 and contains all nine parts together with the
assembly placement, so the `.ipt`/`.iam` originals are not needed. It can be read on macOS
with `cadquery-ocp`.

| Quantity | Value | How it is derived |
|---|---|---|
| Machine axis | from the `MIDDLE SHIELD PART` cylinder (r = 800 mm, z = ±587 mm); z = 0 is the midpoint of its axial extent, and the script checks that the port holes at −360/0/+360 mm are symmetric about it | CAD |
| Launch point | R = 0.8021 m, z = −0.360 m | Point where the port-tube end surface crosses the bore axis. The end is cut on an r = 800 mm cylinder tilted about 9° and offset from the machine axis, so on the bore axis it sits about 2 mm behind the wall |
| Bore axis | misses the machine axis by 0.005 mm; axial component 0 | CAD |
| Direction | (k_R, k_phi, k_Z) = (−1, 0, 0), so both steering angles are 0 | CAD |
| Polarization | TE10 E-field vertical: the WR340 narrow wall spans Z and the broad wall spans phi | CAD |
| Quartz window | R = 0.873–0.883 m on axis, centre R ≈ 0.878 m | CAD |
| WR284 end | R = 0.893 m | CAD |
| phi | 210° | Port map (`5ML10`, clock 5; clock numbers run clockwise, so IMAS phi = (−30° × clock) mod 360°, `vaft.machine_mapping.conventions`); the CAD has no toroidal datum |

## Operator response and coordinate cross-check

The 2026-09-21 attachment was retrieved and the STEP SHA-256 matched the
recorded revision. OpenCascade reran the extractor on this exact file and
reproduced the mapped launch position and the wall-exit and window stations.
The tiny CAD tangential component of the inward bore direction
(`k_phi = -6e-6`, bore-axis miss 0.005 mm) is represented by zero steering.

The EC officer's 2026-09-21 response identifies the installed 2.45 GHz, 6 kW head
as GS06520 (TMH66), with SM1280 power supply. The GS10040 (TM100) drawing is
reference hardware. The response specifies nominal X-mode launch with no
separate antenna after the window. The CAD vertical TE10 E-field corroborates
that nominal polarization for a toroidal magnetic field. A shot-dependent
mode fraction still needs the field and polarization at launch.

The response gives the quartz-window centre as (R, theta, Z) =
(0.88 m, 2.61 rad, -0.36 m) and window dimensions 10 mm thick by
82.1 mm toroidally by 44 mm vertically. The STEP quartz solid projects to
10.000 x 82.136 x 44.036 mm along the radial, toroidal and vertical axes.
The on-axis centre is about 0.878 m, 2 mm from the reported value.
The vessel-wall tube exit at R = 0.8021 m defines the mapped launch point.

At 5 o'clock, a clockwise angle from 12 o'clock is 150 degrees (2.618 rad).
VAFT uses the counter-clockwise IMAS angle 210 degrees (3.665 rad). If the
window theta uses that same origin and clockwise sign, 2.61 rad transforms
to 210.46 degrees. The 0.46 degree residual is consistent with a nominal
port angle. The STEP assembly does not independently establish the azimuth
origin or sign, so the mapper uses the port map. The matching -0.36 m values
support the lower-tier assignment. The CAD still assumes shield local +Y
is machine up and the shield centre is the midplane.

The detector pair samples the directional coupler after the circulator and
before the 3-stub tuner, WR340-WR284 transition and quartz window. Fields
27/28 record voltage through the ZX47-40+ chain and fields 103/104 store W.
The operator confirmed the legacy voltage-to-kW formula. The attached
ZX47-40+ datasheet gives a typical -25 mV/dB detector slope and -40 to
+15 dBm range at 1-5 GHz. The SM1280 manual lists separate configurable
analog monitor outputs. The net power at the upstream reference plane
excludes downstream losses. Absolute calibration still needs the
individual forward/reflected coupling and loss budgets.

See [historical EC power channels](historical_power.md) for shot-level
evidence for the 10 kW, 7.875 GHz and earlier ECH diagnostics.

## Installation history

| Date | Evidence | What it establishes |
| --- | --- | --- |
| 2019-07-10 to 2019-07-18 | Operations minutes (July 10 and 19, `안건1!E17`), July ShotLog sheets `190711` and `190715`, and the July 18 ECH system report (slides 4–6). | The relocation appears in the minutes. Shot 23106 on July 11 has both detector fields at the −5 V rail. Shot 23107 on July 15 is the first recorded 6 kW power test in the relocation session and has forward and reflected RF pulses. Shot 23120 on July 16 has both recorded and plotted power traces. The test records give no flange or quartz revision. |
| 2019-07-26 | July 19 operations minutes, `회의내용!C15`, and July 26 minutes, `안건1!E17`. | The announced vent concerned the electron gun orientation and was scheduled after the first ECH test. The July 26 minutes list the 6 kW source as available. |
| 2019-12-17 drawing revision | Mid-chamber port assignment, slide 1. | Explicitly assigns 6 kW / 2.45 GHz to 5ML10. |
| 2020-01-03 to 2020-02 | January operations minutes (`회의내용!C23:D28` on January 3, `C23:D28` on January 9, and `B20:H27` on January 31). February ShotLog, sheets `200204` and `200218`. | The proposed window moved from January 16–17 to after January 20 and then the first week of February. The January 31 work list includes the 6 kW window. The February 4 shot 24917 and February 18 shot 24918 bound a gap in the surviving shot log. The work list and gap do not establish a completion date or installed part revision. |
| 2021-11-05 and July 2024 | Vacuum-work Operations Meeting (slides 2–4) and the July 12 port assignment and July 26 ECH presentations (slides 4 and 13, respectively). | The vacuum-work before/after tables retain 2.45 GHz at the 5 o'clock lower mid-chamber port. The July 2024 records identify 5ML10 and the mid X-mode launch at Z = −0.36 m. |

The 2019 full-vessel CAD and its Inventor placement export place the 5ML10
bore at the expected azimuth and height. Its generic CF10 exit is at
R = 0.8000 m. The dedicated MidECH STEP has an exit at R = 0.8021 m
and an export timestamp of 2026-09-21. An export timestamp cannot date
the as-built hardware.

Use shot 23107 as the earliest observed 6 kW test in the relocation session.
The first and last shots with the exact assembly represented by the dedicated
STEP are unverified. The geometry revision begins at shot 29500 as a
provisional mapping boundary.

## GENRAY launch input

GENRAY reads `ec_launchers`, `equilibrium` and `core_profiles` from the
same ODS. Use the existing launcher IDS when the shot was processed from
raw EC data. For a modelling ODS without a launcher IDS, add the geometry
and frequency for the same shot through the VEST mapper:

```python
from vaft.code.genray import GENRAYConfig, prepare_genray_inputs
from vaft.data import sample
from vaft.machine_mapping import ec_launchers_from_geometry
from vaft.omas import load

ods = load(sample(48224))
ec_launchers_from_geometry(ods, 48224, [0.300])
config = GENRAYConfig(
    time=0.300, mode="X", power_w=3000, zeff=2.0, minimum_temperature_ev=1.0
)
inputs = prepare_genray_inputs(ods, config, "./genray-48224")
```

For this central-ray example the aperture maps to `rst = 0.8021 m`,
`zst = -0.360 m`, `phist = 210 deg`, `alfast = 180 deg`, and
`betast = 0 deg` in the `eccone` namelist. Frequency is 2.45 GHz. The
example selects the operator-reported nominal X-mode and assumes
3 kW at the aperture, uniform Zeff of 2, and a 1 eV temperature floor.
The 3 kW value is a simulation input. Fields 27/28 measure power at the
upstream coupler, where the absolute transfer to the aperture remains
undetermined. The input provenance records the selected geometry time and
the IDS comment containing the geometry source and provisional status.

The solver regression for shot 48224 at 300 ms records its first plasma
ray point at R = 0.50743 m, Z = -0.35998 m and phi = -150 deg (equivalent
to 210 deg). The initial radial wave-vector component is negative. The
ray is written to `waves`, with 0 W absorbed in this case. A separate
test applies a +20 deg toroidal steering perturbation and verifies the
positive initial toroidal wave-vector component.

The mapper rejects shots outside the 5ML10 geometry revision. The early
2.45 GHz and pulsed magnetron launch locations are unresolved, the 10 kW
upper system has a [surveyed candidate bore row](upper_ec_geometry.md)
with an unresolved mounted aperture, and the 7.875 GHz 4MU10 port has a
surveyed bore but lacks a verified launcher pose. Use the corresponding measured aperture and
direction once the installation records establish the shot ranges.

See [CAD review #266](https://github.com/VEST-Tokamak/vaft/issues/266#issuecomment-5856634275)
and [power-chain review #165](https://github.com/VEST-Tokamak/vaft/issues/165#issuecomment-5856634419).
