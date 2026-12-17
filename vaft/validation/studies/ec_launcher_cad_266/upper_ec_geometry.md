# Upper 10 kW ECH launcher for shots 44261–44304

The November 2–3, 2024 campaign used the upper 2.45 GHz NL-10245
magnetron for nominal X-mode launch at Z = +0.980 m. The vessel CAD
identifies the upper CF6 row at that height and provides a horizontal,
radially inward bore-axis candidate. The installed port and the open
waveguide exit remain unresolved. [Campaign paper](https://doi.org/10.5757/ASCT.2025.34.1.31)
and [Byun thesis, section 3.2 and figures 3.3–3.5](https://s-space.snu.ac.kr/bitstream/10371/221214/1/000000189044.pdf#page=31).

## Vessel geometry

In FileDB's 2019 vessel CAD, follow `TOP ASSY:1` →
`TOP CHAMBER ASSY:1` → the ten upper CF6 instances in
`legacy/cad/converted/inventor/step/ALL_ASSY.stp`
(SHA-256 `39e6d3d272dbd534179258f3ab04b11b33ed45a6e8b7af6e7e9a30f99780176f`).
The component placements agree with the companion `TOP CHAMBER ASSY.cadir.json`
on ten origins at local axial coordinate 367.0 mm. In the global STEP
frame they all lie at Y = −1592.5 mm. With the same midplane
(Y = −612.5 mm) and upward axis (−Y) as the mid-chamber survey,
that is Z = +0.980 m. The CF4.5 row is at Z = +0.8045 m and the rectangular
flange origins are at Z = +0.870 m.

| Quantity | Result | Meaning |
| --- | --- | --- |
| Upper vessel inner radius | 0.6000 m | Inner cylinder of `TOP SHIELD.step` and the wall-matching surface in `CF6 FLANGE TUBE.step` |
| CF6 assembly origin | 0.6277 m | Generic flange assembly datum, 27.7 mm outside the inner vessel radius |
| Port opening | 101.6 mm shield opening | Close to the thesis description of an open waveguide in a 100 mm diameter, 30 mm long hole |
| Bore direction into the vessel | `(k_R, k_phi, k_Z) = (−1, 0, 0)` | Mechanical axis of each generic CF6 bore. The installed waveguide's rotation and offset are unavailable |
| GENRAY translation if aligned with bore | `alfast = 180°`, `betast = 0°` | Verified with VAFT's existing IMAS angle adapter. Aperture `rst` and `phist` still require installation evidence |

The 0.6000 m wall and 0.6277 m flange datum are separate references
for comparing an installation drawing. Neither gives the distance of the
rectangular waveguide mouth from the wall. The published R = 0.27 m
is the plasma-column analysis location, and the ShotLog values of
0.24–0.30 m on the November 2 probe scans are TLP settings.

Using the mid-chamber STEP rotation, the upper CAD CF6 instances fall at
0°, 30°, 60°, 90°, 150°, 180°, 210°, 240°, 270°, and 330°. Its two
rectangular positions fall at 120° and 300°. The port register names the
upper rectangular pair 3UR/9UR (270°/90° in the operational clock
convention). Registering the two unordered pairs gives a candidate
`phi_register = (phi_STEP - 30°) mod 360°`. Exchanging the two ends
also fits and adds 180°. Both registrations put the ten generic CAD
CF6 centers at clocks 1, 2, 4, 5, 6, 7, 8, 10, 11, and 12.
Rev. 8 identifies 2U as an NBI/illumination duct and 6U and 10U as having
no port. The CAD footprint and the operating register therefore supply
different information about available hardware. An independently
identified, numbered upper-vessel landmark is needed before the candidate
rotation can be used for the launcher.

## Campaign and port history

- The November 2024 ShotLog sheets `241102` (44261–44284) and `241103`
  (44285–44304) have FileDB records for all 44 shots. The paper identifies
  powered examples 44261, 44276, 44298, and 44300. The November 4 operations
  deck `EBW20241104PF2ForceBalance.v3.pptx` connects this campaign to the
  upper ECH power scan. The ShotLog gives RF-off controls at 44286–44288
  and 44290–44291 and records failed HV on 44292. It contains no launch port
  or steering for this campaign.
- The November 5, 2021 vacuum-work record removes the former 10 kW unit
  from 12MM10. The November 24, 2023 port-status rev. 8 lists several
  available upper CF6 ports and identifies 4U6 as a pump, 8U6 as GDC and
  11U6 as PIG at that time. It gives no 2024 upper ECH installation.
- The August 9, 2024 operations deck `EBW20240809PF2Experiment.v2.pptx`
  (slide 7) discusses an OES view at 7U6. The September 2 plan
  `EBW2024FWplan.pptx` (slide 2) discusses moving **Mid ECH** to 7U6.
  These entries are dated proposals for different systems. The September 23
  and November 18 experiment decks corroborate the upper experiment height
  without identifying the installed flange.
- The May 31 and June 7, 2024 upper ECH decks
  (`EBW20240531ECHUpperChamber.v2.pptx`, slides 4–5, and
  `EBW20240607ECHUpperChamber.v4.pptx`, slide 1) report the upper 10 kW
  source at Z = +0.98 m alongside the separate mid/lower source. This
  places operation at the published height before the November scan.
- The December 1, 2023 commissioning photo (slide 3) shows the external
  magnetron and transmission line. The December 8 RF schematic (slide 5)
  shows the window and 284/340 transition without a chamber port ID or
  mechanical dimensions for the open end. The April 19, 2024 hardware
  photos (slide 1) document the magnetron cathode/heat-sink repair. The
  examined spring and November operations images provide no labelled
  wide view of the output flange or dimensioned view of the waveguide lip.
  The NAS author's tilting-window directory contains four stand-alone
  Inventor part files dated February 2023, with no campaign assembly
  transform or port association. The thesis section text was available
  via the indexed copy, but the PDF server did not serve the original
  figures for visual inspection.

## GENRAY boundary condition

The measured height and nominal source mode can be carried forward. A
shot-resolved launcher requires a November 2024 as-built port number or
azimuth reference, the waveguide lip insertion depth, and the centreline
orientation relative to that port. The CAD bore angles can then be used
if the installed launcher is confirmed coaxial. Until those are verified,
the upper 10 kW beam has no `ec_launchers` geometry entry or campaign
GENRAY result. The calibrated aperture power is a separate requirement
from the geometry.
