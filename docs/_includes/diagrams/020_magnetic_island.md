## Magnetic island

```python
import vaft

d = vaft.diagram.magnetic_island(
    m=3, n=2, width=0.16, phase=0.0, projection="poloidal",
    r_s=0.55, elongation=1.7, triangularity=0.4,   # D-shaped plasma; defaults give a circle
)
d.tikz       # the LaTeX/TikZ source; needs no TeX installation
# With latex and dvisvgm installed:
# d            -> displays inline in Jupyter (SVG)
# d.save("island.svg")
```

| Projection | Poloidal section at $\phi=0$ | Top view $(R,\phi)$ | 3-D view of the O and X helices |
| --- | --- | --- | --- |
| | ![poloidal]({{ '/assets/diagrams/magnetic_island_poloidal.svg' | relative_url }}) | ![top]({{ '/assets/diagrams/magnetic_island_top.svg' | relative_url }}) | ![3d]({{ '/assets/diagrams/magnetic_island_3d.svg' | relative_url }}) |

All three views are drawn from one model, and the convention is the same in each:

| Quantity | Definition |
| --- | --- |
| helical phase | $\xi = m\theta^* - n\phi - \phi_0$, where $\theta^*$ is the straight-field-line (PEST) angle of each surface, running from the outboard midplane towards the top, and $\phi$ runs counter-clockwise seen from above |
| straight-field-line angle | $\theta^* = 2\pi\int \mathcal{J}/R^2\,d\theta / \oint \mathcal{J}/R^2\,d\theta$ (`vaft.formula.straight_field_line_angle`), taken from the surface geometry alone. O- and X-points are evenly spaced in $\theta^*$, so they spread out on the low-field side even on circular surfaces |
| flux function | $\mathcal{H}(x,\xi) = \tfrac12 x^2 - (w/4)^2\cos\xi$, with $x = r - r_s$ |
| O-points / X-points | $\xi = 0$ (minimum of $\mathcal{H}$) / $\xi = \pi$ (saddle): $m$ of each per poloidal section, alternating |
| separatrix | $\mathcal{H} = (w/4)^2$, so $x_\mathrm{sep} = \tfrac{w}{2}\lvert\cos(\xi/2)\rvert$ |
| `width` | the **full** radial width at the O-point, in units of the minor radius |
| geometry | Miller shaping from `vaft.formula.miller_surface`: $R = R_0 + r\cos(\theta + \arcsin\delta(r)\,\sin\theta)$ and $Z = \kappa r\sin\theta$, with $\delta(r) = \delta\,r$ so the surfaces stay nested and become circular towards the axis. Lengths are in units of the minor radius $a$ |
| caveats | The surfaces are prescribed, with no Shafranov shift, so $\theta^*$ is exact for these surfaces rather than for a Grad-Shafranov equilibrium. `width` is a width in the flux label $r$ and is a physical distance only on the outboard midplane |

The top view suppresses $Z$, so crossings of the projected O and X loci there are not reconnection
points. The separatrix and $w$ are only visible in the poloidal section.

### Animating the island: a phase scan or a rigid rotation

The same call draws the island over a trajectory of its phase when it is asked to with
`animation=True`, under the static-to-animation contract `vaft.plot` shares. It returns the animation result that
`plot_*(..., animation=True)` returns. An array argument never animates by itself.

<!-- docs-snippet: skip needs-file (writes island.mp4, which needs the video extra) -->
```python
import numpy as np
import vaft

# A helical-phase scan: one frame per phi_0, the same model as the static call.
scan = vaft.diagram.magnetic_island(m=2, n=1, phase=np.linspace(0, 2 * np.pi, 120), animation=True, fps=30)
scan.save("island.mp4")          # or .webm (both need vaft[video]) or .gif (needs nothing)

# A rigid rotation at f = 5 kHz: phi_0(t) = phi_0 + 2*pi*f*(t - t_0), from phase= at the first time.
rotation = vaft.diagram.magnetic_island(
    m=2, n=1, time=np.linspace(0, 2e-3, 120), rotation_frequency=5e3, animation=True,
)
rotation.metadata["driver"]      # name "time", unit "s", and every frame's time
```

- **Exactly one trajectory.** A trajectory is either `phase` as an array (driver `phase` [rad]) or
  `time` with `rotation_frequency` (driver `time` [s]).
  - A phase array combined with `time` is refused, because it is ambiguous.
  - So is a single phase with `animation=True`, which is a static diagram.
- **Units and direction.** `rotation_frequency` is a frequency $f$ in Hz. The synthetic island phantom
  (`vaft.process.magnetic_island.MagneticIslandSpec`) takes the angular frequency $\omega = 2\pi f$ in
  rad/s. A positive $f$ moves the O-points towards $+\theta^*$ on a section. At fixed $\theta^*$, it
  moves them towards $-\phi$, which is clockwise seen from above.
- **Physics, not pictures.** Every state is the static diagram at that phase, with the same O/X
  topology, width and shaping. The rotation is the phase relation evaluated at each time; the
  drawing is never rotated as an image.
- **Presentation only.** `fps` or `duration` set only how fast the frames are shown, never the
  rotation rate. Each frame's phase or time is kept in `metadata` and in the `.json` sidecar of
  `save()`.
- **A preview of the canonical figure.** The frames are a Matplotlib drawing of each state's scene
  (the template's colours and line styles, with labels through mathtext). The canonical static figure
  remains the SVG above.

