### Inductive magnetic sensors: from a changing flux to a calibrated field

Every pick-up coil, flux loop and Rogowski coil measures a **voltage**. The field, flux or current is inferred from that voltage through each stage of the chain: the coil's effective area $NA$, the coil and cable circuit, the integrator and the calibration. The kernels are in `vaft.formula.inductive_sensor`; the circuit symbols are in `vaft.diagram._circuit`, which the coil-specific figures reuse.

![Inductive sensor chain]({{ '/assets/diagrams/inductive_sensor_chain.svg' | relative_url }})

`inductive_sensor_chain()` lays out the chain. The circuit drawn under it has the pick-up coil as the EMF source, with its series $L$ and $R$, the cable's shunt $C$ and the acquisition load $R_L$, an inverting integrator with an optional leak resistor, and the digitizer. The grey text under each stage names what that stage can get wrong. For a Rogowski coil, the enclosed current is not the plasma current alone.

![Coil RLC Bode plot]({{ '/assets/diagrams/inductive_coil_rlc_bode.svg' | relative_url }})

`inductive_coil_rlc_bode()` plots `coil_rlc_transfer` for four damping ratios of an open-load coil:

- **Gain:** flat below the $LC$ resonance $f_0$, reaching $1/2\zeta$ at $f_0$ (a resonant peak when the coil is underdamped), and shunted away above $f_0$.
- **Phase lag:** the output's delay behind the EMF. The kernels take the Laplace variable $s$, and the lag is a physical delay, so neither panel depends on a Fourier sign convention. VAFT's convention, ratified on #2385, is $e^{+i\omega t}$ with $H$ evaluated at $s = +i\omega$.

![Integrator response and drift]({{ '/assets/diagrams/integrator_response_and_drift.svg' | relative_url }})

`integrator_response_and_drift()` makes two comparisons:

- **Left:** how much of an ideal integration $1/s\tau_\mathrm{int}$ each integrator delivers. A leaky integrator and a passive RC integrator lose slow flux below their corner. A trapezoidal digital integrator has no phase error, but its gain falls toward $f_s/2$.
- **Right:** a constant input offset ramps without bound through an ideal integrator and saturates through a leaky one.

VEST's own leaky Rogowski inversion is machine-specific and lives in the processing layer, not in these generic kernels.
