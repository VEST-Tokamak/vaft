## Particle motion and computed animation

The [particle-motion guide]({{ site.baseurl }}/guide/particle-motion/) describes
VAFT's native Lorentz and guiding-center experiments, physical-time animation,
stationary mirror wells and synchronized invariant diagnostics. Existing static
references retain their default behavior; computed replay accepts an explicit
trajectory and time coordinate.

Browser replays of `gyration`, `grad_b_drift` and `curvature_drift` select
stored states of the matched reference experiments: each state is a native
Boris node, and the guiding centre at that time is the solver's dense output,
never a linear interpolation. Every particle replay records its unit system,
species, driver selection, solver fidelity and ordering evidence as
`particle_trajectory.v1` metadata (`vaft.diagram._particle_replay`).
Each replay shows one representative canonical `vaft.formula` equation above
the stage and, below it at the upper left clear of the orbit, a single
coordinate frame at the final guiding-centre position: Cartesian $(x, y, z)$,
or cylindrical $(R, \phi, Z)$ for the toroidal curvature reference, which also
marks its origin $O$ ($R = 0$) on the symmetry axis and a line from $O$ to the
moving guiding centre. An axis label also names the field, gradient, curvature
or drift direction lying along it (for example `x ∥ ∇|B|`). Under the controls,
collapsible toggles hold, in order, the time-trace Diagnostics, the remaining
Equations, the sign Conventions and the resolved run Parameters. The equation
and the frame are the same fraction of the scene in every replay. Every
direction is evaluated on the actual field and checked against the integrated
orbit.
