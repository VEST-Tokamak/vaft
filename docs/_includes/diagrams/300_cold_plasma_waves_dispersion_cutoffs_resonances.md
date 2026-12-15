## Cold-plasma waves: dispersion, cutoffs, resonances and the CMA diagram

Each diagram is drawn from the cold-plasma equations in `vaft.formula.waves`:
- `plasma_frequency`;
- `stix_parameters`, giving $R, L, S, D, P$ with the signed cyclotron frequency, so $\Omega_e < 0$, and
  `dielectric_tensor`;
- `cold_plasma_refractive_index_squared`, the two roots of $An^4 - Bn^2 + C = 0$, in a cancellation-free
  form that keeps the finite root at a resonance cone;
- `perpendicular_refractive_index_squared`, giving $n_O^2 = P$ and $n_X^2 = RL/S$;
- `cma_coordinates`, giving $X = \omega_{pe}^2/\omega^2$ and $Y = |\Omega_e|/\omega$;
- `propagation_regime`, which classifies propagating, evanescent, cutoff and resonance.

Boundaries are zeros or poles of the Stix parameters, located by bracketing the formulas; no closed form
is typed into a drawing. The $\pm$ roots are algebraic branches, not mode names, so O/X and R/L are named
only where the mode is tracked: at $\theta = \pi/2$ and $\theta = 0$. Electrons only, ions immobile:
the electron-cyclotron range. Warm-plasma effects, damping, ray tracing and full-wave solutions are out of
scope.

```python
import math

vaft.diagram.o_mode_cutoff()                                  # n_O^2 = P, cutoff at omega_pe
vaft.diagram.x_mode_dispersion(omega_pe_over_omega_ce=1.2)    # L, R cutoffs; upper-hybrid resonance
vaft.diagram.cma_diagram()                                    # P, R, L, S = 0 and Y = 1 in (X, Y)
vaft.diagram.profile_propagation()                            # layers along an example midplane
vaft.diagram.profile_propagation(theta=math.radians(60))      # oblique: both roots, A = 0 resonances
vaft.diagram.wave_dispersion_omega_k(omega_pe_over_omega_ce=1.2)  # branches in the omega-k plane
vaft.diagram.refractive_index_vs_X(Y=0.5)                     # rising density at fixed field
vaft.diagram.refractive_index_vs_Y(X=0.5)                     # rising field at fixed density
```

Every view takes `theta`, from $5^\circ$ to $\pi/2$ (below that, parallel propagation is the picture). At $\theta = \pi/2$ the branches are named O (blue) and X (red). At any other
angle both roots of `cold_plasma_refractive_index_squared` are drawn in one colour, because the algebraic
$\pm$ branches swap at the cyclotron layer, and the resonance moves from $S = 0$ to the cone
$A = S\sin^2\theta + P\cos^2\theta = 0$, which is marked.

