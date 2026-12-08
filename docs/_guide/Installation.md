---
title: Start here
author: Sun jae Lee
date: 2026-07-01 09:00
category: guide
layout: post
permalink: /workflows/start-here/
guide:
  architecture: Entry point from installation to an offline ODS and optional public data.
  prerequisites: Python 3.10–3.14, Git, and a fresh virtual environment.
  expected: A local plasma-current plot, followed optionally by read-only shot 39915 metadata.
  status: Verified offline and against public HSDS.
related:
  notebooks: [database-initialization, plotting-sample]
  api: [omas, database, plot]
  data_sources: [sample-ods, hsds-public]
  outputs: [first-result, hsds-39915]
---

This path gets a new user from a clean Python environment to a visible result without requiring
database credentials or an external fusion code. Public VEST data access is the optional second step.

## 1. Install VAFT from source

VAFT supports Python 3.10–3.14. Use a virtual environment and install the repository source:

```bash
git clone https://github.com/VEST-Tokamak/vaft.git
cd vaft
python -m pip install -e .
```

The declared dependencies include OMAS, IMAS-Python, plotting tools, Snakemake and `h5pyd`. NumPy 2
is the default numerical stack.

`pip install vaft` installs the latest published release from PyPI instead. Install from source, as
above, when you need unreleased changes from `develop` or the tutorial notebooks that live in the
repository.

### Optional-dependency groups

The project defines sixteen extras (fourteen optional-dependency groups, the empty `gui` alias, and `dev`); none is needed for the first result on this page. The [software dependencies]({{ site.baseurl }}/reference/software-dependencies/) page groups every dependency and extra by the capability it provides, and [external scientific codes]({{ site.baseurl }}/reference/external-codes/) covers the solvers VAFT integrates but does not install as Python packages:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `sklearn` | scikit-learn | `fit_profile(fitting_function='gp_sklearn')`; the default `'gp'` mode runs on SciPy alone |
| `surrogate` | onnxruntime | running a TGLF neural-network surrogate (`vaft.code.gacode.tglf.surrogate`); resolving a model and auditing an input need no extra |
| `tokamaker` | openfusiontoolkit >= 26.9 | `vaft.code.tokamaker`, the one external code VAFT drives in-process; 26.9 is the first release with correct F, q and B_T for B_T < 0 |
| `ml` | torch, onnx, onnxruntime, scikit-learn, skl2onnx | the `torch` and `sklearn` backends of `vaft.process.ml` and ONNX export; datasets, splits, the `numpy` backend and resolving a published model need no extra |
| `tracking` | mlflow | explicitly selected local SQLite experiment indexing; JSON and immutable model artifacts remain canonical |
| `vtk` | pyvista (VTK) | `vaft.plot.pyvista.to_pyvista` / `write_vtk`: 3-D scenes as PyVista multiblocks and `.vtm`/`.vtp` files for ParaView |
| `jupyter3d` | k3d | `vaft.plot.k3d.to_k3d` and `coil_phase_explorer`: interactive 3-D scenes in Jupyter |
| `video` | PyAV (av) | writing `.mp4`/`.webm` from `plot_*(..., animation=True)` and its inline notebook preview; `.gif` export needs no extra |
| `public` | pyarrow | `vaft.data.public.load_public_equilibrium` for DIII-D (Fusion Equilibrium Challenge parquet) and MAST (FAIR-MAST Zarr chunks, zstd before Python 3.14); TCV, STEP, SPARC and VEST need no extra |
| `spectroscopy` | sif-parser | `vaft.machine_mapping.charge_exchange.read_doppler_raw` on native IDS and CES Andor SIF acquisitions; ASC exports and the processed Doppler readers need no extra |
| `accel` | numba | nothing yet: no VAFT module imports it. Reserved for acceleration that measurements justify (Open: #1013) |
| `optimize` | optuna | nothing yet: reserved for domain-owned adaptive optimization in `vaft.process.*` / `vaft.code.*` (Open: #1875); a method that adopts it imports Optuna only when that strategy runs, and SciPy remains the default optimizer |
| `mcp` | mcp (the Model Context Protocol SDK) | `python -m vaft.mcp` / `vaft mcp`: the local MCP server for agent clients (read tools; workflow execution on opt-in) ([MCP server]({{ site.baseurl }}/reference/mcp/)); `import vaft` never needs it |
| `gui` | nothing | kept so that `vaft[gui]` still installs: Panel, which `vaft gui` ([Browser GUI]({{ site.baseurl }}/workflows/gui/)) needs, is a core dependency |
| `architecture` | grimp | `python -m vaft._dependency_graph`: generating the import graph behind the [dependency explorer]({{ site.baseurl }}/reference/dependency-graph/); documentation tooling, never needed by `import vaft` |
| `dev` | pytest, pytest-xdist, pre-commit, the two runtimes above, PyAV, the MCP SDK, grimp and pyarrow | running the test suite and contributing |

```bash
python -m pip install -e ".[dev]"            # development tooling
python -m pip install -e ".[sklearn,surrogate]"
```

### Updating an existing installation

Because the installation is editable, updating the checkout updates VAFT. Run these from the checkout,
setting your own edits aside first. Running a notebook counts as editing it, because its outputs are
saved into the file:

```bash
git status
git stash push -m "before VAFT update"   # only if `git status` lists modified files
git pull --ff-only
git stash pop                             # only if you stashed
python -m pip install -e .
```

Restart any running Jupyter kernel afterwards; a kernel that was already running keeps the old VAFT in
memory. The [update procedure in install/README.md](https://github.com/VEST-Tokamak/vaft/blob/develop/install/README.md#updating-vaft)
covers each step, what to do when `git pull` or `git stash pop` stops, and which commands must never be
used to recover.

## 2. Produce the first offline result

The packaged sample follows the same OMAS/IMAS paths as a VEST shot. A `pip install vaft` ships
shot 39915 in its OMAS form only (`omas.json.gz`, read by both `vaft.omas.load` and `vaft.imas.load`);
its IMAS netCDF twin, `vaft.data.sample(39915, representation="imas")`, needs a repository checkout,
where it comes from the published Release into the shared cache if its bytes are absent
(`vaft data fetch` does it ahead of time).

```python
import matplotlib.pyplot as plt
import vaft

ods = vaft.omas.sample_ods()
print(sorted(ods.keys()))

vaft.omas.plot_plasma_current_time(ods)
plt.show()
```

Seeing the plasma-current trace completes the credential-free first workflow. Continue with
[experimental interpretation]({{ site.baseurl }}/workflows/experimental-interpretation/) or configure
the public database below.

### Find your way around

`vaft help` (or `vaft.help()` in Python) is the capability map: the topics, how they fit together,
the defaults and the setup status, with `vaft help <topic>` for one topic. `vaft --help` lists the
commands in four groups — scientific analysis; data access and interoperability; research
interfaces and environment; VEST infrastructure and operations — and `vaft <command> --help`
gives one command's syntax. VEST is the reference implementation: the database, export and
summary commands read the VEST HSDS database, and the last group handles VEST's own raw-data
archives and pipelines.

## 3. Configure read-only public HSDS access

Run `vaft hsds configure` and enter the endpoint plus credentials supplied by the VEST team. Credentials stay
in the user configuration and must never be committed to a notebook or documentation asset.

```bash
>> vaft hsds configure
Configuring HSDS credentials in /home/you/.hscfg
Server endpoint: <endpoint sent with your account>
Username: [assigned_username]
Password (input hidden, Enter keeps it):
API key (input hidden, Enter keeps it):
Updated hs_endpoint, hs_password, hs_username in /home/you/.hscfg (mode 0600).
```

> Do not use the upstream `hsconfigure` for this: it reads the password as visible text and
> prints an already-stored password as the prompt default. `vaft hsds configure` writes the same
> h5pyd `~/.hscfg` with hidden input and mode `0600` (on Windows file modes are not enforced; the
> file inherits your user-profile permissions). Never commit a `.hscfg`.

For CI, HPC jobs and containers, skip the file: export `HS_ENDPOINT`, `HS_USERNAME` and
`HS_PASSWORD` (or `HS_API_KEY`), which h5pyd reads directly, or run
`vaft hsds configure --endpoint URL --username NAME --password-stdin < secret-file`. Secrets are never
accepted as command-line arguments.

A successful read uses the public namespace and does not modify the database:

<!-- docs-snippet: skip needs-database (talks to a VEST database source) -->
```python
import vaft

with vaft.database.open(39915, source="public", paths="equilibrium") as ods:
    print(ods["equilibrium.time"])
```

Use `vaft.database.open()` for lazy exploratory reads and `vaft.database.load()` when a workflow needs
a staged eager object. Remote saving is restricted to authorized operators; this workflow never calls
`vaft.database.save()`.

## 4. Optional external fusion codes

VAFT can prepare and collect inputs for EFIT, CHEASE, GPEC/DCON/RDCON, TES, NUBEAM, the GACODE suite
(NEO and TGLF) and TokaMaker. Configure only the codes you have installed:

```bash
export EFITHOME=/path/to/efit
export CHEASEHOME=/path/to/chease
export GPECHOME=/path/to/gpec
export TESHOME=/path/to/tes
export NUBEAMHOME=/path/to/nubeam
export GACODEHOME=/path/to/gacode
```

Each executable belongs under its root’s `bin/` directory. The workflow guides degrade to deterministic
input preparation when a binary is absent.

**TokaMaker is the exception.** VAFT drives it in-process rather than as a subprocess, so there is no
`bin/` and no `$TOKAMAKERHOME`: "installed" means "importable in this interpreter". Its upstream, the
Open FUSION Toolkit, publishes wheels, so pip can express it — and it stays an optional extra, because
the wheel carries compiled libraries and every other workflow works without it:

```bash
pip install 'vaft[tokamaker]'     # or: pip install 'openfusiontoolkit>=26.9'
```

Nothing needs to be exported afterwards. `vaft.code.tokamaker` raises an actionable `ImportError` when
the toolkit is absent, and `OFT_ROOTPATH` is only for pointing at a source build (its `make install`
prefix) instead of the wheel.

EFIT is licensed software that VAFT neither bundles nor fetches: obtain authorized access to the
source through the EFIT-AI channel and agree to its users agreement first, then build it from your
own tree with `install/install_efit.sh`, or on native Windows with
`install/install_efit_windows.ps1 <source> -AcceptEfitUsersAgreement` (see the EFIT section of
[install/README.md](https://github.com/VEST-Tokamak/vaft/blob/develop/install/README.md)). One
`EFITHOME` serves both the reconstruction code (`bin/efit`) and the Green-table generator
(`bin/efund`); there is no separate root for EFUND.

NUBEAM differs from the others in two ways. Its root must also hold the PREACT and ADAS reaction
databases at `share/preact` and `share/adas`, because `nubeam_comp_exec` aborts when either is
unset, and both must stay writable — the table code caches newly computed reaction tables into them.
And VAFT ships the build recipe rather than the source, since NTCC requires each user to accept its
licence first; see [`install/nubeam/`](https://github.com/VEST-Tokamak/vaft/tree/develop/install/nubeam).
That build runs on macOS/Apple Silicon and on native Windows. The adapter runs NUBEAM and parses
its native output; `vaft.machine_mapping.core_sources` and `vaft.machine_mapping.distributions` map
the profiles into IMAS, while the Monte Carlo marker records stay in the native container.

NICE (`vaft.code.nice`) is **experimental**: the adapter prepares and collects a
standalone `nice_recon` run, but it does not yet reconstruct VEST equilibria, and nothing in the
routine pipeline uses it. Upstream has no install step, so `$NICEHOME` is the built source tree;
VAFT looks for `build/nice_recon`, then `run/nice_recon`, then `nice_recon` beneath it, or takes
`NiceConfig.executable`. The validated build is pinned revision `7ad1ea8f` with AppleClang, Eigen 3
and SuiteSparse; see `vaft/code/nice/README.md` for the flags it needs.

```bash
export NICEHOME=/path/to/nice     # experimental; source tree with build/nice_recon
```

GACODE differs from every other code here in three ways, and each one breaks an assumption stated
above. It **builds in place**, so `$GACODEHOME` is the source checkout rather than a separate prefix.
Each suite member carries its own `bin`, so the executables are `neo/bin/neo` and `tglf/bin/tglf`, not
`bin/neo`. And it needs `$GACODE_PLATFORM`, the tag the tree was built with, which selects
`platform/exec/exec.$GACODE_PLATFORM` at run time — an unset or wrong value otherwise fails deep inside
a shell script without naming itself. VAFT derives GACODE's own `GACODE_ROOT` and `GACODE_PLATFORM`
from `$GACODEHOME` rather than redefining them, and accepts a pre-set `GACODE_ROOT` as a fallback, so a
tree built this way stays usable from a plain shell:

`$GACODE_PLATFORM` is a build tag rather than a directory, so it does not belong in the roots block
above:

```bash
export GACODE_PLATFORM=GFORTRAN_OSX_BREW
```

Build it with `install/gacode/linux.sh` or `install/gacode/macos.sh --gacode-root <source>`
— both build `neo,tglf` by default, the set VAFT drives — and
verify with `install/check_gacode.py`. VAFT drives NEO for neoclassical transport and the bootstrap
current, and TGLF for turbulent transport; see
[`install/gacode/`](https://github.com/VEST-Tokamak/vaft/tree/develop/install/gacode).

MITIM-fusion runs TGLF/NEO from the same GACODE build, but MITIM itself is a Python
package that needs Python 3.10–3.12 and pulls tensorflow, botorch and torch. It therefore gets an
environment of its own, and VAFT never imports it. `vaft.code.mitim` launches small driver
scripts with that environment's interpreter:

```bash
bash install/install_mitim.sh                 # venv; pins MITIM 5.3.0 from its release tag
bash install/install_mitim.sh --conda --prefix ~/.conda/envs/mitim
export VAFT_MITIM_PYTHON=/path/printed/by/the/installer/bin/python
python -m vaft.code.mitim.availability        # status, versions, GACODE build
```

The installer sets `PYTHONNOUSERSITE=1`. Without it, pip may use, or uninstall, a matching
package in `~/.local`, which other interpreters of the same Python version share. Only the
versions in `SUPPORTED_MITIM_VERSIONS` are accepted; any other version is reported as
`unsupported_version`. Each run writes its own `$MITIM_CONFIG` into the run directory and
records it, and MITIM's repository is never edited.

The TGLF-NN surrogate is a different kind of dependency and is worth separating from the rest of this
section: it needs **no GACODE build and no compiler**. What it needs is pretrained networks, which VAFT
neither ships nor downloads:

```bash
export TURBULENTTRANSPORTHOME=/path/to/TurbulentTransport.jl    # model files, no bin/
```

That root holds no executables at all — it is a
[TurbulentTransport.jl](https://github.com/ProjectTorreyPines/TurbulentTransport.jl) checkout whose
`models/` directory carries the pretrained ensembles. VAFT also finds one in an existing Julia depot
with no variable set. `onnxruntime` is optional
(`pip install 'vaft[surrogate]'`) and is needed only to *run* a network; deciding whether a model
applies to a given plasma needs neither the runtime nor a prediction, and is the question to ask first.

VAFT's own trained models are a third kind. `vaft.process.ml` trains them, and
[`vaft-nn`](https://github.com/VEST-Tokamak/vaft-nn) publishes them. This is a **private registry
repository**: each version's manifest and hashes are in git, and the weights are GitHub Release
assets. Point VAFT at a checkout of it the same way:

```bash
git clone git@github.com:VEST-Tokamak/vaft-nn.git ~/git/vaft-nn
export VAFT_NN_HOME=~/git/vaft-nn         # registry: models/<name>/releases.yaml + manifests
export VAFT_NN_CACHE=~/scratch/vaft-nn    # optional; default is the platform cache directory
gh auth login                             # once; fetching reuses the GitHub CLI's login
python install/check_vaft_nn.py           # registry, cache and gh access, layer by layer
```

`vaft.process.ml.fetch_model(name, version=...)` downloads a release into the cache.
Alternatively, `load_model(..., fetch=True)` fetches on a cache miss. Either way, a file is accepted
only if its SHA-256 matches the manifest the registry pins. VAFT never reads or stores a GitHub token
itself. Training and inference with the `torch` and `sklearn` backends need
`pip install 'vaft[ml]'`; resolving and verifying a model does not.

On Windows, set the same roots as user environment variables so that a new
terminal and a Jupyter kernel both inherit them:

```powershell
[Environment]::SetEnvironmentVariable('CHEASEHOME', "$env:LOCALAPPDATA\vaft\external\chease", 'User')
[Environment]::SetEnvironmentVariable('GPECHOME',   "$env:LOCALAPPDATA\vaft\external\gpec",   'User')
[Environment]::SetEnvironmentVariable('EFITHOME',   "$env:LOCALAPPDATA\vaft\external\efit",   'User')
[Environment]::SetEnvironmentVariable('GACODEHOME', "$env:LOCALAPPDATA\vaft\external\gacode", 'User')
```

The executable under `bin/` may be the native `chease.exe` or `dcon.exe`; VAFT
resolves the documented POSIX name to it.

CHEASE and the DCON/GPEC suite build on every platform from `install/`. On Linux
and macOS, against a checkout you obtained yourself:

```bash
bash install/install_chease.sh --source ~/git/CHEASE
bash install/install_gpec.sh   --source ~/git/GPEC
```

Each installs into `<source>/vaft-install` — the path to point `CHEASEHOME` or
`GPECHOME` at, which the script prints when it finishes — and then runs the
matching checker, which refines a packaged equilibrium for CHEASE and drives the
real DCON-to-GPEC handoff for GPEC. `install/README.md` carries the per-platform
detail, including the Debian package list and the three Linux build settings that
otherwise fail quietly.


## Expected outputs

- Offline: a plasma-current plot from the packaged sample ODS.
- HSDS: readable metadata or IDS paths for public shot 39915.
- External codes: an explicit readiness report before any solver is launched.
