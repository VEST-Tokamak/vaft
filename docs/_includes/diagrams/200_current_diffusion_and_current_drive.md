## Current diffusion and current drive

How the current-density and safety-factor profiles above form in time. Both diagrams evolve one
reduced model: the enclosed current $I(\rho, t)$ of a straight cylinder under
`cylindrical_current_diffusion_rate` (Faraday, Ampère and Ohm's law with a non-inductive source
$j_\mathrm{ni}$), integrated implicitly. The resistivity is a fixed Spitzer
$\eta(\rho)$ (`spitzer_resistivity_from_T_e_Z_eff_ln_Lambda`) on a hot-core, cold-edge $T_e(\rho)$, and
time is in units of the core `resistive_diffusion_time` $\tau_R = \mu_0 a^2/\eta(0)$. The profiles are
representative, not universal: there is no transport, bootstrap current or toroidal geometry.

```python
vaft.diagram.current_diffusion()
vaft.diagram.current_drive_profiles(deposition="off_axis")   # or "on_axis"
```

![current diffusion]({{ '/assets/diagrams/current_diffusion.svg' | relative_url }})

| | |
| --- | --- |
| ![current drive, off axis]({{ '/assets/diagrams/current_drive_profiles_off_axis.svg' | relative_url }}) | ![current drive, on axis]({{ '/assets/diagrams/current_drive_profiles_on_axis.svg' | relative_url }}) |

| Diagram | Concept |
| --- | --- |
| `current_diffusion` | A fast ohmic ramp, $t_\mathrm{ramp} = 0.01\,\tau_R \ll \tau_R$ (the ordering of a fast ramp such as VEST's; the ratio is illustrative), leaves the current in an off-axis shell, depleted at the cold edge: hollow $j_\phi$, $q_{\min}$ off axis and $s < 0$ inside it. The current then penetrates and relaxes towards $j_\phi \propto 1/\eta$ with one $E_\phi$ across the radius. The relaxed profile is peaked only because the core is hotter; with a uniform $\eta$ (dashed) the same diffusion relaxes to a flat current |
| `current_drive_profiles` | Ohmic, ECCD and NBCD rows: actuator, the source $j_\mathrm{drive}(\rho)$ it drives, the total $j_\phi(\rho, t)$ before, shortly after and long after switch-on, and $q(\rho, t)$. The driven source persists where it is deposited while the ohmic current around it readjusts resistively; the source itself does not diffuse. ECCD is narrow and modifies the local shear; NBCD is broad. NBI's pressure, rotation, fast-ion and bootstrap effects and counter-drive are not drawn |

