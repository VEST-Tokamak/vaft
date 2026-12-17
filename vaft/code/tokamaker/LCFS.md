# TokaMaker continuation after LCFS export rejection

When `eqdsk_validate_lcfs=True` rejects a g-file after GS convergence, the
diagnostics still record convergence. The raw file remains on disk but is
excluded from usable outputs.

- A warm free-boundary scan (`continuation=True`) marks the case as failed
  and restores the previous successful case's flux before the next solve.
- With `evolve_on_failure="continue"` and `evolve_eddy=True`, a successful
  flux readback advances both flux and time. The next `set_psi_dt` uses
  that slice's flux and the elapsed time since that slice. If the GS solve
  itself fails, the interval spans the gap from the last converged slice.
  With `evolve_on_failure="stop"`, export rejection ends the evolution.
