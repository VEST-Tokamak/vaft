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
Each replay draws a small x/y/z triad in the lower-left corner and, in the
lower right clear of the orbit, the local field, gradient, curvature and drift
vectors evaluated where the guiding centre ends. One representative canonical
`vaft.formula` equation is shown above the stage; the remaining equations, the
sign conventions and the resolved run parameters are collapsible toggles under
the controls. Every direction is evaluated on the actual field and checked
against the integrated orbit.
