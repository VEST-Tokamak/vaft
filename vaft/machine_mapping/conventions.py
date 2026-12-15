"""The VEST discharge sign contract, and the transformations that realise it.

The primary statement here is a **discharge-level contract**: during a normal
VEST plasma discharge, what signs must the mapped ``Ip`` and ``B0`` carry for the
IDS to mean, in IMAS terms, what the machine physically does?

IMAS defines positive plasma current and positive toroidal field as
**counter-clockwise viewed from above**.  Under the VEST team's working physical
assumption -- ``Ip`` clockwise, ``Bt`` counter-clockwise -- the answer is fixed
and unambiguous::

    Ip_imas < 0        (clockwise is the negative sense)
    B0_imas > 0        (counter-clockwise is the positive sense)

That is :data:`IMAS_DISCHARGE_SIGNS`.  It is a statement about conventions, not
about VEST hardware: given the physical assumption, no measurement is needed to
derive it and none could contradict it.

Everything else in this module follows from it.  Every DAQ sign in VAFT is a
**VEST-native** convention -- it says which way a voltage moves, not which way a
current or a field points in space -- so two transformations carry the DAQ world
into the contract::

    ip_imas = IP_SIGN_VEST_TO_IMAS * ip_vest
    bt_imas = BT_SIGN_VEST_TO_IMAS * bt_vest

Each is fixed by the contract divided by the sign the mapping natively produces.
Every packaged shot maps to ``ip_vest > 0`` and ``bt_vest > 0``, so the
transformations are ``-1`` and ``+1``.  ``ip_vest`` and ``bt_vest`` are what the
mapping already writes: ``magnetics.ip`` from the Rogowski chain in
:mod:`vaft.machine_mapping.magnetics` and ``tf.b_field_tor_vacuum_r`` from the TF
chain in :mod:`vaft.machine_mapping.tf`.

Two separate questions
----------------------
These must not be conflated, and the split is why the contract is stated first:

1. **The IMAS target signs.**  Settled.  A convention question, answered above.
2. **The diagnostic polarities.**  Open.  Does a positive VEST Rogowski signal
   really correspond to a clockwise plasma current?  Does a positive stored
   ``bt_vest`` independently establish a counter-clockwise ``Bt``?  These are
   questions about hardware wiring, and no amount of reasoning about IMAS
   answers them.

The ``confirmed = False`` on both transformations refers to (2) alone.  It does
not mean the contract is uncertain.

**Declared, not applied.**  ``IP_SIGN_VEST_TO_IMAS`` is ``-1`` while the mapping
still writes ``ip_vest`` unchanged, so the stored discharge does not yet satisfy
the contract for ``Ip``.  Applying it is not a one-leaf edit: flipping ``Ip``
flips, through Sauter Eq. 23, the sign of ``q`` and the orientation of ``psi``
-- the whole equilibrium has to move together, which is a data-migration change
of the same class as normalising imported equilibria to COCOS 11 (Open: #275)
and needs the same before/after numerical verification.
``BT_SIGN_VEST_TO_IMAS`` is ``+1``, so the toroidal side already
satisfies the contract; that is the assumption meeting a positive ``bt_vest``,
not evidence for the assumption.

The equilibrium-level consequence
---------------------------------
``Ip_imas < 0`` with ``B0_imas > 0`` is **antiparallel**, and that propagates to
``q`` through Sauter Eq. 23, ``sign(q) = sigma_rhotp * sigma_Ip * sigma_B0``:

* In **IMAS/COCOS 11** (``sigma_rhotp = +1``): ``q < 0``.
* In a **native EFIT gEQDSK** that satisfies the contract, admissible as
  **COCOS 3** (weber/radian) or **13** (weber), ``sigma_rhotp = -1``: ``q > 0``.

Both are correct simultaneously; they are the same equilibrium in two
conventions.

**The packaged g-files do not satisfy the contract, and must not be read as
corroborating it.**  ``g039915.00319`` stores ``CURRENT = +77040`` beside
``BCENTR = +0.1498``: parallel, where the contract requires antiparallel.  By its
own signs it validates as COCOS 1 or 11 and *fails* validation against 3 and 13
on ``dpsi`` and ``pprime`` -- which :func:`vaft.validation.cocos.validate_cocos`
reports directly.  Its ``q > 0`` is therefore not evidence for COCOS 3; it is
what a parallel configuration gives in COCOS 1/11.

That mismatch (Open: #288, "Anomaly A") is the same fact as
``IP_SIGN_VEST_TO_IMAS`` being declared but not applied: the stored current
carries the VEST-native sign.  Apply the transformation to ``CURRENT`` and the
file validates cleanly as COCOS 3 and 13 and fails 1 and 11 -- so COCOS 3/13 is
what the contract predicts *once the Ip sign complies*, a prediction the
confirmation work can test rather than a description of what is on disk today.
It is mild corroboration that COCOS 3 is the index Sauter section IX and OMAS
give for EFIT, the code that produced these reconstructions.

Why relabelling can never repair a polarity
-------------------------------------------
Every COCOS transform carries the **same factor** for ``IP`` and ``BT``.  Going
to 11, eight of the sixteen source indices flip both (2, 4, 6, 8, 12, 14, 16, 18)
and eight leave both alone; none flips one without the other.  So the *product*
``sigma_Ip * sigma_B0`` -- and with it whether the configuration is parallel or
antiparallel -- is **invariant under any COCOS transform**.

A parallel equilibrium therefore cannot be relabelled into an antiparallel one.
A wrong ``Ip`` or ``B0`` polarity is a machine-convention or diagnostic-polarity
defect and never a labelling defect, which is exactly why the discharge contract
is stated on its own rather than folded into the index discussion.

For the specific pair at issue here, ``cocos_transform(3, 11)`` carries
``Q = -1`` with ``IP = +1`` and ``BT = +1``: 3 and 11 share ``sigma_RphiZ = +1``,
so they already agree on which way ``+phi`` runs and the conversion only rescales
``psi`` and flips ``q``.

Why internal agreement cannot settle the polarities
---------------------------------------------------
The Rogowski, the poloidal probes, the PF coil currents, EFIT and the ODS are
mutually consistent -- an audit (provenance: #288) verified that the coil-subtracted
outboard-probe response tracks ``magnetics.ip`` with a positive slope on shot
39915.  That is a closed loop: every member of it could carry the same global
inversion and no comparison among them would notice.  The same holds on the
toroidal side, where the TF current gain and the IMPA Hall gain are two columns
of one DAQ wiring datasheet.  Establishing either polarity needs one reference
that is oriented in space, not one that is merely consistent with the others.

What each polarity needs
------------------------
``IP_SIGN_VEST_TO_IMAS`` -- whether a positive ``ip_vest`` really is a clockwise
plasma current.  The Rogowski calibration in ``vest.yaml`` is ``divide by
2.0e-5``, a magnitude with no recorded sense, and the ``sign.multiply`` flip from
``+1`` to ``-1`` at shot 20259 carries no comment and traces to a bulk WIP
commit.  Any of these settles it: a Rogowski calibration record stating the
output polarity for a known current direction; a shot in which a known current
was driven through a known conductor in a known direction with the Rogowski
recording it; or the DAQ wiring datasheet for the Rogowski channel, the
counterpart of the one that exists for IMPA.  This is the more consequential of
the two, because it is the one carrying a pending migration.

``BT_SIGN_VEST_TO_IMAS`` -- whether a positive ``bt_vest`` really is a
counter-clockwise toroidal field.  The IMPA Hall array is an independently
calibrated toroidal-field measurement (``-2/15`` T/V, DAQ wiring datasheet) and
``vest.yaml`` records that the 2022-04-23 alignment shots 35376-35385 give
``alpha ~ +1``: the Hall-derived and TF-derived fields agree in sign.  Two things
stop that from closing it.  Both gains come from the same datasheet, so the
agreement shows the two columns are mutually consistent rather than absolutely
oriented; and the datasheet does not record which toroidal direction the Hall
sensors face.  So it needs the raw alignment-shot data, which is in the VEST
database but not packaged here, plus one statement of the Hall sensors' facing
(Open: #298).  Failing that: the TF winding sense with its supply polarity.  The
packaged 3D coil geometry (:mod:`vaft.machine_mapping.coils_non_axisymmetric_geometry`) covers
only the non-axisymmetric RMP sets, so it cannot supply the TF winding path.

Until both polarities are confirmed the VEST COCOS index is not resolved, because
it is their *product* that fixes ``sigma_Ip * sigma_B0`` and hence the sign of
``q``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "BT_SIGN_VEST_TO_IMAS",
    "GPEC_DIRECTION_WORDS",
    "VEST_GPEC_COIL_DIRECTIONS",
    "VEST_PORT_CLOCK_DEGREES",
    "VEST_PORT_CLOCK_SENSE",
    "VEST_PORT_CLOCK_TO_PHI_SIGN",
    "VEST_PORT_CLOCK_ZERO",
    "clock_angle_to_toroidal_angle",
    "cylindrical_to_cartesian",
    "gpec_coil_directions",
    "DischargeSignContract",
    "IMAS_DISCHARGE_SIGNS",
    "IP_SIGN_VEST_TO_IMAS",
    "SignTransformation",
    "equilibrium_orientation_is_resolved",
    "unresolved_orientation_assumptions",
    "expected_q_sign",
    "port_toroidal_angle",
    "sign_transformations",
    "to_imas_discharge_signs",
    "vest_clock_angle",
]


@dataclass(frozen=True)
class DischargeSignContract:
    """The signs a normal VEST discharge must carry in the IMAS convention.

    A convention statement, not a measurement: IMAS calls counter-clockwise
    positive for both quantities, so the working physical assumption fixes these
    outright.  Confidence in the *diagnostic polarities* is tracked separately,
    on :class:`SignTransformation`.
    """

    ip: int
    b0: int

    def __post_init__(self) -> None:
        for name in ("ip", "b0"):
            if getattr(self, name) not in (-1, +1):
                raise ValueError(f"{name} must be +1 or -1, not {getattr(self, name)!r}")

    @property
    def antiparallel(self) -> bool:
        """Whether the plasma current opposes the toroidal field."""
        return self.ip * self.b0 < 0

    def satisfied_by(self, ip, b0) -> bool:
        """Whether a mapped ``(Ip, B0)`` pair, already in IMAS terms, complies."""
        return bool(np.sign(ip) == self.ip and np.sign(b0) == self.b0)


IMAS_DISCHARGE_SIGNS = DischargeSignContract(ip=-1, b0=+1)
"""Ip clockwise and Bt counter-clockwise, expressed in IMAS signs."""

GPEC_DIRECTION_WORDS = {+1: "positive", -1: "negative"}
"""IMAS sign to GPEC ``coil.in`` word: counter-clockwise from above is positive."""


def gpec_coil_directions(contract: DischargeSignContract) -> dict[str, str]:
    """The ``coil.in`` direction words a machine's sign contract implies.

    GPEC's own gloss (``input/coil.in``) is "positive for CCW or negative for
    CW from a top down view", the sense IMAS uses, so the words follow from
    :class:`DischargeSignContract` with no extra assumption::

        >>> gpec_coil_directions(DischargeSignContract(ip=+1, b0=-1))
        {'ip_direction': 'positive', 'bt_direction': 'negative'}

    Use this rather than writing a pair by hand: GPEC multiplies the two into
    ``helicity``, which sets its toroidal-angle mapping and the conjugation of
    its real-space perturbed output, so a hand-written pair that drifts from
    the machine's contract silently changes results.  VEST is the exception,
    for the reason :data:`VEST_GPEC_COIL_DIRECTIONS` records.
    """
    return {
        "ip_direction": GPEC_DIRECTION_WORDS[contract.ip],
        "bt_direction": GPEC_DIRECTION_WORDS[contract.b0],
    }


VEST_GPEC_COIL_DIRECTIONS = {"ip_direction": "positive", "bt_direction": "negative"}
"""The ``coil.in`` direction words of the VEST reference GPEC run.

GPEC documents these as "positive for CCW or negative for CW from a top down
view".  The pair is the one carried by the shot-48226 reference input
(``test/data/gpec_reference_48226/coil.in``); it is stated here per machine
rather than derived from :data:`IMAS_DISCHARGE_SIGNS`, and the GPEC adapter
refuses to let another machine inherit it.

What GPEC does with the two words, read from its source:

* ``coil/coil.F`` and ``gpec/gpec.f`` set ``ipd``/``btd`` to ``+1`` unless the
  word is ``"negative"``, then ``helicity = ipd * btd``.
* The *product* is what mirrors the field: ``coil/field.F`` maps the
  observation angle as ``phi = -helicity * (2*pi*zeta + phi_eq)``.
* ``gpec/gpout.f`` carries the same product into its *real-space* perturbed
  output only -- theta-functions are written as ``Re, -helicity * Im``, and
  the cylindrical fields are conjugated by branches whose sense differs
  between the plasma-frame and vacuum blocks.  The *spectral* output
  (``gpec_control_output``'s ``binmn``/``boutmn``/``finmn``/``foutmn``, the
  netCDF ``b_xm``/``b_m``/``xi_xm``, ``singcoup``, the permeability
  eigenvectors) is written raw, so no blanket ``Im -> -helicity * Im`` rule
  may be applied when reading GPEC output.
* The words act *separately* in one place only, where ``gpec/gpout.f`` builds
  the equilibrium field on the diagnostic grid: ``ipd > 0`` flips the sign of
  ``B_R`` and ``B_Z``, ``btd < 0`` flips ``B_phi``.

So flipping both words together leaves the perturbed response untouched and
changes only the sign of the equilibrium field GPEC writes out.

Unresolved for VEST, with the evidence as it stands:

* This pair reads as I_p counter-clockwise and B_T clockwise, while
  :data:`IMAS_DISCHARGE_SIGNS` states the opposite pair for the same machine.
* The pair is *also* GPEC's shipped default.  Upstream ``input/coil.in`` and
  every DIII-D example carry exactly ``machine="d3d"``,
  ``ip_direction="positive"``, ``bt_direction="negative"``, and the solovev
  regression examples differ (``positive``/``positive``), so upstream does
  edit these fields when a case needs it.  In the VEST reference input
  ``machine`` was changed to ``"vest"`` and the two direction words were not.
  So this pair is not evidence about VEST; it is what the template came with.
* Neither statement matches the equilibria GPEC actually reads: the packaged
  VEST g-files (``vaft/data/efit/``, ``vaft/data/kineticEfit/``) carry
  ``current > 0`` *and* ``bcentr > 0``, i.e. a written helicity of ``+1``,
  where both statements above give ``-1``.

Settling this therefore needs the g-file sign convention, not a choice between
two constants -- and that convention is the unconfirmed part of the sign
contract (``IP_SIGN_VEST_TO_IMAS.confirmed`` is ``False``; Open: #288), so it
is deliberately left alone here.  What is safe to say: both statements give
``helicity = -1``, which is the quantity GPEC uses for its toroidal-angle
mapping and for conjugating real-space perturbed output, so no published VEST
perturbed result turns on the disagreement; only the sign of the equilibrium
field GPEC writes to its diagnostic grid does.  Correcting one constant alone
*would* flip that helicity, so a test asserts the two agree on it.

A machine whose contract is settled should not hand-write this pair at all:
:func:`gpec_coil_directions` derives it.
"""


def expected_q_sign(cocos_index: int, contract: DischargeSignContract | None = None) -> int:
    """The sign ``q`` must carry in ``cocos_index`` under the discharge contract.

    Sauter Eq. 23 gives ``sign(q) = sigma_rhotp * sigma_Ip * sigma_B0``, so the
    antiparallel contract yields ``q < 0`` in IMAS/COCOS 11 and ``q > 0`` in the
    native EFIT COCOS 3/13.  Both describe the same equilibrium.
    """
    from vaft.data.cocos import cocos_spec

    contract = IMAS_DISCHARGE_SIGNS if contract is None else contract
    return int(cocos_spec(cocos_index).expected_sign(
        "q", sigma_ip=contract.ip, sigma_b0=contract.b0,
    ))


def to_imas_discharge_signs(ip_vest, bt_vest):
    """Carry a VEST-native ``(ip, bt)`` discharge pair into the IMAS convention."""
    return IP_SIGN_VEST_TO_IMAS.apply(ip_vest), BT_SIGN_VEST_TO_IMAS.apply(bt_vest)


@dataclass(frozen=True)
class SignTransformation:
    """One VEST-native to IMAS sign transformation and its standing."""

    quantity: str
    sign: int
    confirmed: bool
    vest_native_source: str
    evidence: str
    needed_to_confirm: str

    def __post_init__(self) -> None:
        if self.sign not in (-1, +1):
            raise ValueError(f"a sign transformation must be +1 or -1, not {self.sign!r}")

    def apply(self, value):
        """Map a VEST-native value into the IMAS convention."""
        return self.sign * value


IP_SIGN_VEST_TO_IMAS = SignTransformation(
    quantity="ip",
    sign=-1,
    confirmed=False,
    vest_native_source=(
        "magnetics.ip, from raw field 109 (Rogowski RC03) divided by 2.0e-5, "
        "FL10-referenced, then multiplied by vest.yaml plasma_current.processing.sign"
    ),
    evidence=(
        "Working assumption only: the VEST team states the plasma current runs "
        "clockwise viewed from above, so sigma_Ip = -1, and every packaged shot "
        "maps to ip_vest > 0; hence -1. No independent measurement supports it. The "
        "Rogowski calibration records a magnitude only, the sign.multiply flip at "
        "shot 20259 is uncommented, and the chain's agreement with the poloidal "
        "probes and the PF coils is a closed loop that does not orient it in space."
    ),
    needed_to_confirm=(
        "A Rogowski calibration record giving the output polarity for a known "
        "current direction, a known-current reference shot, or the DAQ wiring "
        "datasheet for the Rogowski channel."
    ),
)

BT_SIGN_VEST_TO_IMAS = SignTransformation(
    quantity="b_field_tor_vacuum_r",
    sign=+1,
    confirmed=False,
    vest_native_source=(
        "tf.b_field_tor_vacuum_r, from raw field 1 times -3.0e4 A/V, then "
        "mu0 * 24 * I_TF / (2 * pi) per vaft.machine_mapping.tf"
    ),
    evidence=(
        "Working assumption plus partial corroboration. The VEST team states the "
        "toroidal field runs counter-clockwise viewed from above, so sigma_B0 = +1, "
        "and every packaged shot maps to bt_vest > 0; hence +1. Separately, the IMPA "
        "Hall array is an independently calibrated toroidal-field measurement "
        "(-2/15 T/V) and vest.yaml records alpha ~ +1 on the 2022-04-23 alignment "
        "shots 35376-35385, so the Hall-derived and TF-derived fields agree in sign. "
        "Both gains are columns of one DAQ wiring datasheet, so that shows mutual "
        "consistency, not absolute orientation, and it cannot confirm the assumption "
        "on its own. That this sign is the identity is a property of the assumption "
        "meeting a positive bt_vest, not evidence for either."
    ),
    needed_to_confirm=(
        "The raw alignment-shot data (35376-35385, not packaged here) together with "
        "the toroidal direction the IMPA Hall sensors face (issue #298); or the TF "
        "winding sense with its supply polarity."
    ),
)


def sign_transformations() -> tuple[SignTransformation, ...]:
    """Both transformations, in the order they appear in the COCOS product."""
    return (IP_SIGN_VEST_TO_IMAS, BT_SIGN_VEST_TO_IMAS)


def equilibrium_orientation_is_resolved() -> bool:
    """True only when both transformations rest on an oriented reference.

    ``sigma_Ip * sigma_B0`` is the product of the two, so one unconfirmed
    transformation leaves the VEST COCOS index unresolved even if the other is
    certain.
    """
    return all(item.confirmed for item in sign_transformations())


def unresolved_orientation_assumptions() -> tuple[str, ...]:
    """One line per unconfirmed VEST sign transformation, for result provenance (#2165).

    Empty once both are confirmed.  A downstream result built on VEST data
    carries these forward unchanged, whatever its own checks say: a faithful
    COCOS conversion or a converged solve cannot confirm a polarity (#288).
    """
    return tuple(
        f"VEST {item.quantity} sign {item.sign:+d} to IMAS is unconfirmed (#288): {item.needed_to_confirm}"
        for item in sign_transformations() if not item.confirmed
    )


# ---------------------------------------------------------------------------
# Port clock position and the toroidal angle it maps to
# ---------------------------------------------------------------------------
#
# VEST hardware is located by a clock position, and that coordinate runs the
# *opposite* way from IMAS ``phi``.  The two are kept apart by name here,
# because writing a clockwise-positive clock angle into a field that means
# counter-clockwise IMAS ``phi`` silently mirrors the hardware about the
# 12 o'clock axis.
#
# 1. The port-status document (20230112_PresentPortStatus_ForUpdate_rev7.pptx,
#    2023-01-11) defines the clock system: 12 o'clock is the large main door,
#    and positions advance *clockwise* in 30-degree steps.  So the clock number
#    is a clockwise-positive hardware coordinate.
# 2. Yang's thesis (*Tearing Modes during Tokamak Plasma Current Ramp Up*,
#    Fig. 2.4) settles which way that is in space.  It is an explicitly
#    labelled VEST **top view**; it marks ``B_phi`` "Counter clockwise" and
#    draws the physical Entrance at the bottom of the machine.  The 2023
#    document independently calls 6MR the Entrance, and its naming puts
#    6 o'clock opposite the 12 o'clock reference, so both describe one
#    geometry.  VEST's positive toroidal direction is counter-clockwise viewed
#    from above -- the same sense IMAS calls positive (see the module
#    docstring).
# 3. Therefore VEST and IMAS agree on handedness, and the clock numbering
#    disagrees with both.  No VEST-to-IMAS toroidal sign flag is needed or
#    wanted; what is needed is the negation below.
#
# The NBI is an independent check rather than a counter-example.  The NBI
# geometry record (provenance: #265) has the beam running from the 2 o'clock
# region toward 7 o'clock, i.e.
# toward increasing clock number, and the geometry agrees: that is 150 deg,
# and a 0.22 m tangency radius at a 0.8 m port radius sweeps
# ``2*arccos(0.22/0.8) = 147.8 deg``, which matches 150 and not the 210 of the
# opposite sense.  Increasing clock number is clockwise while ``+phi`` is
# counter-clockwise, so the beam runs in the negative toroidal direction --
# which is the NUBEAM-derived ``direction: -1`` already in ``vest.yaml``.

VEST_PORT_CLOCK_ZERO = "12 o'clock (large main door)"
"""What the clock system references, per the 2023 port-status document."""

VEST_PORT_CLOCK_SENSE = "clockwise-positive viewed from above"
"""Which way clock number advances.  Opposite to IMAS ``phi``."""

VEST_PORT_CLOCK_DEGREES = 30.0
"""Degrees per clock hour: twelve positions around the machine."""

VEST_PORT_CLOCK_TO_PHI_SIGN = -1
"""Clock number is clockwise-positive; IMAS ``phi`` is counter-clockwise.

This is a coordinate negation between two conventions, not an unresolved
machine polarity.  It is unrelated to :data:`IP_SIGN_VEST_TO_IMAS` and
:data:`BT_SIGN_VEST_TO_IMAS`, which are *declared but not applied* precisely
because they await hardware evidence.  This one is settled by the two documents
above and is applied wherever a port position is turned into ``phi``.
"""


def vest_clock_angle(clock_hour: float) -> float:
    """The VEST clock angle of a port, in degrees, clockwise-positive.

    This is the hardware coordinate: the number that appears in port names
    (``12MM10`` is at 12 o'clock) and inside diagnostic channel identifiers
    (``OutMirnov_130_Bz`` sits at 1:30, ``OutMirnov_45_L1-01`` at 45 degrees,
    which is the same place).  **It is not IMAS phi** -- it runs the other way
    round the machine.  Use :func:`port_toroidal_angle` for anything written
    into an IDS.

    ``clock_hour`` may be fractional: the outboard magnetic probes mount on the
    vessel wall between ports, at 1:30, 5:30, 7:30 and 9:30.
    """
    return float(np.mod(VEST_PORT_CLOCK_DEGREES * float(clock_hour), 360.0))


def port_toroidal_angle(clock_hour: float) -> float:
    """The IMAS toroidal angle of a port, in radians.

    ``phi = (-30 * clock_hour) mod 360`` in degrees, so 12 o'clock is 0, and
    clock number advancing clockwise takes ``phi`` counter-clockwise-negative::

        12 -> 0      3 -> 270     6 -> 180     9 ->  90
         1 -> 330    4 -> 240     7 -> 150    10 ->  60
         2 -> 300    5 -> 210     8 -> 120    11 ->  30

    See the section comment above for the evidence: the port-status document
    fixes the clock system as clockwise-positive, Yang's thesis Fig. 2.4 fixes
    VEST's physical ``+B_phi`` as counter-clockwise in a labelled top view, and
    IMAS calls counter-clockwise positive.  VEST and IMAS agree; the clock
    numbering is what runs backwards.

    ``clock_hour`` may be fractional (1.5 is 1:30).
    """
    degrees = VEST_PORT_CLOCK_TO_PHI_SIGN * VEST_PORT_CLOCK_DEGREES * float(clock_hour)
    return float(np.deg2rad(np.mod(degrees, 360.0)))


def clock_angle_to_toroidal_angle(clock_angle_deg: float) -> float:
    """A VEST clock *angle* in degrees to an IMAS toroidal angle in radians.

    The counterpart of :func:`port_toroidal_angle` for hardware that states its
    position as an angle rather than an hour -- the fluctuation Mirnov
    identifiers carry ``45``, ``135`` and ``225``, which are clock angles.
    """
    return float(np.deg2rad(np.mod(VEST_PORT_CLOCK_TO_PHI_SIGN * float(clock_angle_deg), 360.0)))


def cylindrical_to_cartesian(r: Any, phi: Any, z: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Machine ``(R, phi, Z)`` to right-handed Cartesian ``(x, y, z)``, all in metres.

    ``phi`` is the IMAS toroidal angle in radians -- counter-clockwise seen from
    above, 0 at 12 o'clock -- as :func:`port_toroidal_angle` and every IDS store
    it, so ``x = R cos(phi)``, ``y = R sin(phi)``.  The axes are the ones every
    VAFT 3-D view and VTK export uses; a VEST clock angle must go through
    :func:`clock_angle_to_toroidal_angle` first.  Inputs broadcast.
    """
    r = np.asarray(r, dtype=float)
    phi = np.asarray(phi, dtype=float)
    z = np.asarray(z, dtype=float)
    r, phi, z = np.broadcast_arrays(r, phi, z)
    return r * np.cos(phi), r * np.sin(phi), z.copy()
