# VAFT installation and environment verification

This directory is the single entry point for setting up VAFT on a new machine,
verifying that the setup works, and keeping an existing checkout current during
a course.

The platform scripts below cover the **VAFT / Python / HSDS / JupyterLab
environment**. Building the external Fortran codes is optional and independent,
and has its own entry points: see
[External fusion codes](#external-fusion-codes-chease-dcongpec-nubeam-gacode).

Build recipes for the external codes live beside the bootstrap, one directory
per code: [`install/nubeam/`](nubeam/) and [`install/gacode/`](gacode/). Both
operate on a source tree you supply rather than one VAFT vendors, and neither
is run by CI. NUBEAM builds on Linux (`linux.sh`), macOS/Apple Silicon
(`macos.sh`) and native Windows (`windows.ps1`); GACODE builds on Linux
(`linux.sh`) and macOS/Apple Silicon (`macos.sh`). CHEASE and GPEC are installed
from this directory on every platform: `install_chease.sh` and `install_gpec.sh`
on Linux and macOS, `install_chease_windows.ps1` and `install_gpec_windows.ps1`
on native Windows.

Budget about 15–20 minutes from a nearly clean machine.

## Which script do I run?

| Platform | Command (from the repository root) |
| --- | --- |
| Linux (Ubuntu is the validated reference) | `bash install/linux.sh` |
| macOS (Apple silicon) | `bash install/macos.sh` |
| Windows, native | `powershell -ExecutionPolicy Bypass -File install\windows_native.ps1` |
| Windows, inside WSL2 | `bash install/windows_wsl.sh` |

**Native Windows is a first-class VAFT path. WSL2 is never required.** CHEASE
and the DCON/GPEC suite build natively too; choose the WSL2 path only if you
prefer a Linux shell.

Every script accepts `--check-only` (`-CheckOnly` in PowerShell), which runs the
environment checker and changes nothing.

On native Windows, if an existing `vaft` environment uses a different Python
minor version than `environment.yml`, the bootstrap stops before Conda enters a
long in-place solve. Rebuild only that environment with:

```powershell
powershell -ExecutionPolicy Bypass -File install\windows_native.ps1 -Recreate
```

`-Recreate` removes and recreates the `vaft` Conda environment only. It does not
touch other environments or checkout files; record any extra packages you added
to `vaft` before using it. `-Recreate` cannot be combined with `-CheckOnly`.

To undo an installation, see [Uninstalling](#uninstalling).

### Apple silicon only on macOS

VAFT depends on `imas_core`, which publishes wheels for Apple silicon macOS,
Linux x86_64 and Windows — there is no Intel macOS wheel and no source
distribution. The installation cannot succeed on an Intel Mac. Use Apple
silicon, a Linux machine, or WSL2. The bootstrap detects this case and says so
rather than leaving you with a pip resolver error.

### imas_core and libnsl.so.1 on RHEL-family 10

Ubuntu is the validated Linux reference. On RHEL / Rocky / Alma 10 (and other
distributions that dropped `libnsl.so.1`), `pip install vaft` on **Python 3.12,
x86_64** gets the one `imas_core` 5.7.3 wheel built as manylinux2014. The
`libtirpc` bundled in it lists `libnsl.so.1` as a dependency, so the first
IMAS access used to fail with:

```
ImportError: libnsl.so.1: cannot open shared object file: No such file or directory
```

(issue #2463, upstream iterorganization/IMAS-Core#122). The Python 3.13 and
3.14 wheels -- including the course environment's 3.14 -- and every 5.7.2
wheel do not have that dependency.

`libtirpc` uses no symbol from `libnsl`; the dependency only has to be
satisfied. `import vaft` therefore does it for you when it can: it copies a
`libnsl` the machine does have (`libnsl.so.3` from the system `libnsl2`
package or from conda-forge `libnsl`), gives the copy the name `libnsl.so.1`
in `~/.cache/vaft/compat/` (or `$TMPDIR` when that is not writable), and loads
it before `imas_core`. Nothing installed is modified. If neither library is
present, provide one:

```bash
conda install -n vaft -c conda-forge libnsl
```

or `sudo dnf install libnsl2`, or use Python 3.13/3.14. `--check-only` (and
the end of every bootstrap run) reports this as the `imas_core access layer`
check, so it shows up at install time rather than at the first
`vaft.database.load`. Set `VAFT_DISABLE_LIBNSL_SHIM=1` to turn the automatic
step off. The manual symlink from the issue
(`ln -s libnsl.so.3 $CONDA_PREFIX/lib/libnsl.so.1`) keeps working and makes
the automatic step unnecessary.

## Prerequisites

A script inside VAFT cannot bootstrap a machine that has no way to obtain VAFT
in the first place, so two things must be installed by hand first:

1. **Git** — <https://git-scm.com/downloads>
   (on macOS, `xcode-select --install` also provides it).
2. **Miniconda** — <https://www.anaconda.com/docs/getting-started/miniconda/install>

On Windows, either use the "Anaconda PowerShell Prompt" or run
`conda init powershell` once and reopen PowerShell, so that `conda` is on `PATH`.

For the WSL2 path only, install WSL2 and a distribution first
(`wsl --install -d Ubuntu` from an administrator PowerShell), then install Git
and **Linux** Miniconda *inside* the distribution.

The bootstrap scripts deliberately do **not** install Git, Conda, or WSL2 for
you. Installing system-wide tooling is your decision, not the repository's.

## First-time setup

```bash
git clone https://github.com/VEST-Tokamak/vaft.git
cd vaft
bash install/linux.sh          # or install/macos.sh, install/windows_wsl.sh
                               # on native Windows, see the table above
vaft hsds configure            # only if you need the remote VEST database
conda activate vaft && jupyter lab
```

The bootstrap runs the environment check for you at the end. Run it again at any
time with the command in [Environment check](#environment-check).

```text
install Git + Miniconda
        ↓
git clone VAFT
        ↓
run one platform setup command
        ↓
configure HSDS credentials interactively
        ↓
run environment check
        ↓
launch JupyterLab
```

## What the bootstrap changes on your machine

The scripts are deliberately transparent. They change exactly three things:

1. **The `vaft` Conda environment** — created from [`environment.yml`](../environment.yml)
   if absent, otherwise updated in place. The update deliberately does not
   pass `--prune`, so anything you installed into the environment yourself is
   left alone. No other Conda environment is touched.
2. **An editable VAFT installation inside that environment** —
   `python -m pip install -e .` from your checkout, so `import vaft` uses the
   source tree you cloned. The environment check then confirms that `vaft`
   really does resolve inside your checkout rather than to an unrelated
   installed copy.
3. **A user-level Jupyter kernelspec** named `vaft`, displayed as
   **Python (vaft)**. It is registered with a fixed `--name vaft`. Jupyter
   keys kernelspecs by name, so a rerun replaces the spec rather than adding a
   second one.

Each script then finishes by running the environment checker below and adopting
its exit status, so a bootstrap that reports success has actually been verified.
Verification lives in that one script rather than being reimplemented per
platform.

They do **not** modify your repository checkout, your shell profile, your Conda
configuration, or any system package manager.

### Why editable mode?

The course uses a VAFT checkout that keeps changing over the semester. An
editable installation means `git pull` and a kernel restart are normally enough
to pick up new code — see [Updating VAFT](#updating-vaft). **This does not imply that you are
expected to develop VAFT itself.**

### Where dependencies are declared

[`pyproject.toml`](../pyproject.toml) is the single source of truth for every
Python dependency. [`environment.yml`](../environment.yml) declares only
conda-level concerns — the interpreter version, `pip`, `git`, and JupyterLab —
and everything else arrives through `python -m pip install -e .`.

A package must never appear in both files. `test/architecture/packaging/test_install_bootstrap.py`
enforces that rule, and also checks that the Python pinned in `environment.yml`
satisfies `requires-python` in `pyproject.toml`, so the two cannot drift apart
silently.

## HSDS configuration

The remote VEST database is reached through HSDS. Configure it with VAFT's
credential prompt, which writes the h5pyd configuration file:

```bash
conda activate vaft
vaft hsds configure
```

The password and API key are read with hidden input, an existing one is shown
only as `[configured]` (Enter keeps it), and the file is written with mode
`0600`. Avoid the upstream `hsconfigure`: it echoes the password as you type and
prints a stored password as the prompt default. On Windows file modes are not
enforced; `.hscfg` inherits the permissions of your user profile.

| Field | Value |
| --- | --- |
| Server endpoint | sent with the account (ask the contact below) |
| Username | contact [peppertonic18@snu.ac.kr](mailto:peppertonic18@snu.ac.kr) |
| Password | contact [peppertonic18@snu.ac.kr](mailto:peppertonic18@snu.ac.kr) |

`vaft hsds configure` writes `~/.hscfg` in your home directory. That file holds
your credentials and belongs **only** there. The environment check warns when a
`.hscfg` (in your home or in the checkout) is readable by other users, with the
`chmod 600` that fixes it.

The VAFT bootstrap scripts never ask for, store, print, or transmit your
credentials. The checker reads `~/.hscfg` only to report whether it exists and
which keys it sets — a value never enters the report. There is intentionally no
`setup_vaft --username ... --password ...`: credentials passed as command-line
flags are retained in shell history and visible in process listings.

Never commit a real `.hscfg`. The repository ignores it, and
[`vaft/.hscfg.example`](../vaft/.hscfg.example) is the placeholder template.

Tutorial 01 and the rest of the offline course material run without any
credentials at all, from data packaged inside the repository.

## Environment check

```bash
conda run -n vaft python install/check_vaft_environment.py
```

```text
VAFT environment check
----------------------
[PASS] supported Python
[PASS] expected Conda environment
[PASS] VAFT import
[PASS] VAFT resolves to this checkout
[PASS] h5pyd / HSDS client
[PASS] HSDS command-line tools
[PASS] JupyterLab
[PASS] ipykernel
[PASS] Python (vaft) kernel
[PASS] Git
[WARN] HSDS configuration
[SKIP] HSDS connection
```

The default run is entirely offline: it needs no credentials, contacts no
server, and reads no credential value. Add `--include-network` to additionally
probe the HSDS endpoint using the credentials already in `~/.hscfg`. Add
`--json` for machine-readable output. The exit status is `0` only when nothing
failed.

`[WARN]` marks an optional capability. Missing HSDS credentials are a warning
rather than a failure, because the whole offline course -- Tutorial 01
included -- runs from data packaged in the repository. They become a failure
only under `--include-network`, where they are genuinely required.

Every failure names the corrective action:

```text
[WARN] HSDS configuration
       /home/student/.hscfg does not exist; needed only for remote database access
       -> Run `vaft hsds configure`, then rerun this check.
```

```text
[FAIL] expected Conda environment
       expected the `vaft` environment, but the active interpreter is
       /opt/miniconda3 (CONDA_DEFAULT_ENV=base)
       -> Run `conda activate vaft`, then rerun this check.
```

## Updating VAFT

VAFT changes during the semester. Keeping your checkout current is routine
maintenance, not a Git lesson. Because VAFT is installed in editable mode, the
code you run *is* your checkout: updating the checkout updates VAFT.

The short version, when you have not edited anything:

```bash
git status
git pull --ff-only
conda run -n vaft python -m pip install -e .
conda run -n vaft python install/check_vaft_environment.py
```

Then restart any running Jupyter kernel (**Kernel → Restart Kernel**). A kernel
that was already running keeps the old VAFT in memory until it restarts.

The rest of this section is the same procedure one step at a time, for when
something does not go as above. Run every command from the root of your VAFT
checkout (the folder `git clone` created).

### 1. Close notebooks and check where you are

Save and close the notebooks you have open in JupyterLab first. An open
notebook autosaves, and can modify a file again while you are updating.

```bash
git branch --show-current
git status
```

- **Branch.** A plain `git clone` gives you `main`, which carries VAFT
  releases. `develop` carries the newest integrated work; use it only when
  your instructor tells you to. Stay on the branch you are on — updating never
  requires switching.
- **Status.** `nothing to commit, working tree clean` means you can go straight
  to step 3. Any `modified:` file means step 2 comes first. Running a notebook
  counts as modifying it, because its outputs are saved into the file.
  `Untracked files:` alone is normally harmless; see the table in step 3.

### 2. Set your own changes aside

If you edited notebooks or other files, `git pull --ff-only` may refuse to
proceed. Set your work aside, update, then bring it back:

```bash
git stash push -m "before VAFT update"
git stash list
```

`git stash list` should now show `stash@{0}: On main: before VAFT update`, and
`git status` should report a clean working tree. Your changes are stored safely
inside Git, not deleted.

Work you want to keep for good is easier to protect up front: copy a notebook
you intend to change to a new name (for example `01_getting_started_mine.ipynb`)
and work in the copy. A file Git does not track is never touched by an update.

### 3. See what is coming, then pull

```bash
git fetch
git log --oneline 'HEAD..@{u}'
git diff --stat HEAD '@{u}' -- pyproject.toml environment.yml
```

`git fetch` downloads the new commits without changing any of your files.
`HEAD..@{u}` lists the commits you are about to receive (`@{u}` is the remote
branch yours follows, `origin/main` for a plain clone); an empty list means you
are already current. Keep the quotes: PowerShell otherwise reads `@{...}` as
its own syntax. The last command prints something only when dependencies
changed — see step 5.

```bash
git pull --ff-only
```

`git pull --ff-only` refuses to create a merge commit; it either fast-forwards
cleanly or stops and tells you so. That is deliberate. When it stops:

| Message | Meaning | What to do |
| --- | --- | --- |
| `Your local changes to the following files would be overwritten` | a file you edited is still modified | go back to step 2 |
| `untracked working tree files would be overwritten` | the update adds a file whose name you already used for a file of your own | rename or move that file, then pull again |
| `Not possible to fast-forward, aborting` | you made commits of your own on this branch | stop and see [below](#when-an-update-is-blocked-by-your-own-changes) |

### 4. Bring your changes back

Skip this step if you stashed nothing in step 2.

```bash
git stash pop
git status
```

When `git stash pop` succeeds, your edits are back on top of the new VAFT and
the stash entry is removed. If it reports conflicts, stop and read the next
section.

### 5. Refresh the installation and verify

```bash
conda run -n vaft python -m pip install -e .
conda run -n vaft python install/check_vaft_environment.py
```

Rerunning the editable installation is quick when nothing changed, so doing it
after every update is the simplest rule. It is **required** whenever the diff in
step 3 touched `pyproject.toml` or `environment.yml`, or whenever the checker
reports a failure that mentions a missing or outdated package. If you installed
VAFT into your own virtual environment rather than with the bootstrap, activate
that environment and run `python -m pip install -e .` there instead.

If the Python dependency set changed substantially, rerunning the whole
bootstrap script is always safe — it is idempotent.

Finally, restart the Jupyter kernel of every notebook you reopen, or restart
JupyterLab itself.

## When an update is blocked by your own changes

The complete sequence for a checkout with local edits is:

```bash
git status
git stash push -m "before VAFT update"
git pull --ff-only
git stash pop
```

> **`git stash pop` can itself produce conflicts.** If you and the upstream
> repository changed the same part of the same file, Git stops and leaves
> conflict markers in your working tree. This is normal and your work is not
> lost — it is still in the stash until the pop succeeds. `git stash list`
> still shows it, and `git stash show -p 'stash@{0}'` prints what it contains.

**If you hit conflicts, stop.** Do not run `git reset --hard`, `git checkout --`,
`git clean -fd`, or `git stash drop`: those commands permanently destroy the
work you were trying to protect. Nothing in this repository will ever run them
for you — the bootstrap and checker never stash, reset, clean, overwrite, or
discard anything in your checkout.

The same applies to `Not possible to fast-forward, aborting`: your own commits
and the upstream ones have to be combined, which is a decision about your work
rather than a routine update.

Ask your instructor, or hand the situation to an AI coding agent with a prompt
like this one:

```text
I updated the VAFT repository and now have Git conflicts.
Please inspect `git status` and the conflicted files, preserve my local tutorial/notebook work,
integrate the upstream changes safely, and do not discard or overwrite my work.
```

## External fusion codes (CHEASE, DCON/GPEC, NUBEAM, GACODE)

The bootstrap above gives you VAFT, Python and JupyterLab. The external Fortran
codes are optional and independent: you only need this section if you want VAFT
to *run* CHEASE or the DCON/GPEC suite rather than only prepare their inputs.

For the overview, generated from the code registry rather than kept by hand:

- [External scientific codes](https://vest-tokamak.github.io/vaft/develop/reference/external-codes/)
  -- each code's role, how VAFT runs it, who installs it, its `{CODE}HOME`,
  checker, upstream and literature, and the installation ownership matrix;
- [Software dependencies](https://vest-tokamak.github.io/vaft/develop/reference/software-dependencies/)
  -- which capability each Python dependency and each optional extra provides.

![How an external code becomes a VAFT capability](../docs/assets/diagrams/external_code_integration.svg)

The platform-specific build instructions stay below and in each code's own
README; the generated pages link back to them.

```text
Need VAFT only?            -> the platform script above; you are done
Need CHEASE?    Linux/macOS -> bash install/install_chease.sh --source PATH
                Windows     -> install\install_chease_windows.ps1
Need DCON/GPEC? Linux/macOS -> bash install/install_gpec.sh --source PATH
                Windows     -> install_gpec_windows.ps1 -BuildDependencies
Need EFIT/EFUND? Linux/macOS -> bash install/install_efit.sh --source PATH --accept-efit-users-agreement
                Windows     -> install_efit_windows.ps1 -AcceptEfitUsersAgreement
Need GENRAY?    Linux/macOS -> bash install/install_genray.sh --source PATH
                Windows     -> not supported (see Per-code notes)
```

**You obtain the source yourself.** The installers take the path to a checkout
you already have and never clone, fetch, pull, change a revision, or initialise
a submodule. Which revision was built is a fact you state and the installer
records, not one it infers — with more than one checkout on a machine, that is
the difference between reproducible provenance and a guess.

The rest of this section is ordered by platform: find your own heading and
read only that one. Notes that hold whatever you are on — CHEASE's `NIDEAL`
selection, the two suite tests it un-skips, and the separate entry points for
NUBEAM and GACODE — are collected under [Per-code notes](#per-code-notes)
afterwards.

### Linux and macOS

```bash
bash install/install_chease.sh --source ~/git/CHEASE
bash install/install_gpec.sh   --source ~/git/GPEC
```

Each builds the code, installs into `<source>/vaft-install`, writes
`vaft-external-install.json` recording the revision and the exact build command,
and finishes by running the matching checker and adopting its exit status
(the binaries are installed either way, so a failure can be examined). Both accept `--check-only`,
`--uninstall`, `--jobs N` and `--allow-dirty`, and both refuse a source tree
with uncommitted changes unless you pass that last one, because a build from a
dirty tree has no revision you can state.

Install the compiler and libraries yourself first — these scripts name what is
missing, they never run a package manager:

| Code | Debian/Ubuntu packages |
| --- | --- |
| CHEASE | `gfortran make git` |
| GPEC | `gfortran gcc make git libnetcdff-dev liblapack-dev libblas-dev` |
| GENRAY | `gfortran make git libnetcdff-dev` (macOS: `brew install gcc netcdf-fortran`) |

Three things about the Linux build worth knowing before they bite:

**The first `nf-config` on `PATH` may be the wrong netCDF-Fortran.** A library
built with `ifort` ships `ifort` `.mod` files, and linking those into a gfortran
build fails with errors that never mention a compiler. `install_gpec.sh` asks
each candidate what it was built with (`nf-config --fc`) and takes the first
that answers `gfortran`, reporting the ones it skipped. On a machine with a
hand-built netCDF ahead of the distro one, expect to see it skip.

**`-fallow-argument-mismatch` is mandatory on gfortran 10 and newer.** Without
it `dcon_interface.mod` is never produced, and every dependent package then
fails on the missing module rather than on the real cause. The script sets it.

**`CHEASE_MACHINE` is not cosmetic.** `src-f90/Makefile.define_FLAGS` matches
`linux_nohdf5` in exactly one branch, and that branch is the only one setting
`-fdefault-real-8 -fdefault-double-8`. Upstream's default machine compiles
cleanly in single precision and gives you a numerically different code, with no
warning anywhere. The script pins it; `--machine` overrides it if you must.

Clone CHEASE with symlink support — it commits several sources as symlinks, and
a tree without them holds one-line placeholders that gfortran reports as a
syntax error naming nothing useful:

```bash
git -c core.symlinks=true clone https://gitlab.epfl.ch/spc/chease.git ~/git/CHEASE
git clone https://github.com/PrincetonUniversity/GPEC.git ~/git/GPEC
```

`install_chease.sh` detects the placeholder case and says so rather than letting
the compiler fail obscurely.

### Windows (native)

Clone the two sources yourself, wherever you keep them:

```powershell
git clone https://github.com/PrincetonUniversity/GPEC.git C:\git\GPEC
git -c core.symlinks=true clone https://gitlab.epfl.ch/spc/chease.git C:\git\CHEASE
```

CHEASE is cloned with `core.symlinks=true` on purpose. It commits several
sources as symbolic links, one of which is compiled into the plain `chease`
target, and without symlink support Git for Windows writes a short text file
naming the target instead. The build then fails with a Fortran syntax error
that says nothing about the cause. Creating symbolic links needs Developer Mode
or an elevated prompt; if you already have a checkout without them, the
installer's `-MaterializeSymlinks` copies each target over its placeholder
instead, which rewrites those tracked files in your CHEASE tree.

#### Installing

```powershell
powershell -ExecutionPolicy Bypass -File install\install_chease_windows.ps1 C:\git\CHEASE
powershell -ExecutionPolicy Bypass -File install\install_gpec_windows.ps1 C:\git\GPEC -BuildDependencies
```

Both build with the MinGW-w64 gfortran toolchain from MSYS2, which produces
ordinary Windows executables — no WSL2, no emulation layer at run time.

Add `-InstallToolchain` to let the installer set MSYS2 up for you with `winget`
and `pacman`. Without it, a machine with no toolchain stops with the exact
commands to run yourself. That follows the same rule as the rest of this
directory: Git, Conda and now a Fortran compiler are things you decide to
install, not things a script installs behind you.

| Switch | Effect |
| --- | --- |
| `-InstallToolchain` | Install MSYS2 and the compiler packages. The only switch that changes anything outside the prefix. |
| `-Prefix <path>` | Install somewhere other than `%LOCALAPPDATA%\vaft\external\<code>`. |
| `-BuildDependencies` | GPEC only. Compile HDF5 and netCDF without S3 into the prefix. Needed once per prefix; without it the suite computes correctly and then never exits. |
| `-MaterializeSymlinks` | CHEASE only. Replace symbolic-link placeholders with copies of their targets. |
| `-NoEnvironmentWiring` | Do not set `CHEASEHOME` / `GPECHOME`; print the command instead. |
| `-CheckOnly` | Run the checker and change nothing. |
| `-Uninstall` | Remove what the installer put into the prefix, and the environment variable. The prefix directory itself goes only if the installer created it and nothing else is left in it. Your source tree is untouched. |

#### What gets installed, and where

Everything lands in one self-contained prefix outside every checkout:

```text
%LOCALAPPDATA%\vaft\external\gpec\
    bin\   dcon.exe rdcon.exe stride.exe gpec.exe match.exe rmatch.exe
           + the runtime libraries those need
    deps\  the HDF5 and netCDF built for them by -BuildDependencies
    logs\  the full build output
    vaft-external-install.json
```

The runtime libraries are **copied next to the executables** rather than reached
through `PATH`. Windows searches an executable's own directory first, so the
prefix works from a plain terminal, from `conda run`, and from a Jupyter kernel
started by a server in a different environment, with no `PATH` change anywhere.
Putting MSYS2's `bin` on `PATH` instead would place a second `libcrypto`,
`libssl` and `zlib` ahead of Anaconda's for every process in that session, which
breaks unrelated things in ways that are hard to trace back here.

`vaft-external-install.json` records the source path and revision, the toolchain,
the exact make command and every installed file. It is what `-Uninstall` reads,
and what the checker compares your checkout against.

#### How VAFT finds them

The installer sets `CHEASEHOME` or `GPECHOME` as a **user** environment
variable. The registered "Python (vaft)" kernel starts the environment's
`python.exe` directly rather than through Conda activation, so an `activate.d`
script would never reach a notebook; a user variable reaches every newly started
process. Nothing machine-wide is changed.

Open a new terminal, or restart JupyterLab, before expecting it to take effect.

To set it yourself instead:

```powershell
[Environment]::SetEnvironmentVariable('GPECHOME', "$env:LOCALAPPDATA\vaft\external\gpec", 'User')
$env:GPECHOME = "$env:LOCALAPPDATA\vaft\external\gpec"
```

VAFT resolves `$GPECHOME/bin/dcon` and `$CHEASEHOME/bin/chease` — the documented
POSIX names — and finds the native `.exe` beside them automatically.

#### Verifying

```powershell
conda run -n vaft python install/check_chease.py --source C:\git\CHEASE
conda run -n vaft python install/check_gpec.py   --source C:\git\GPEC
```

Each checker reports one line per layer, so a failure names what broke rather
than handing you compiler output: toolchain, source checkout, revision, build
record, executables, whether they load with a bare `PATH`, whether VAFT's own
resolution finds them, a real run, the products, and whether the numbers are
sound. The GPEC checker runs upstream's own Solov'ev regression case and
exercises the real DCON → GPEC handoff rather than starting two binaries
separately.

#### What this build does differently

Two differences from a Linux build are real, and both are reported rather than
papered over.

**The DCON/GPEC suite is serial.** LSODE and ZVODE mark a COMMON block
`!$OMP THREADPRIVATE`, and gfortran expresses that with an assembler directive
the PE object format has no equivalent for, so an OpenMP build cannot assemble
at all. The installer builds without OpenMP. Results are unaffected; long runs
take longer than the same case on Linux.

**The DCON/GPEC suite needs its own HDF5 and netCDF.** That is what
`-BuildDependencies` is for, and it is not optional in practice.

MSYS2's netCDF package *and* its HDF5 both link the AWS C++ S3 SDK. That SDK
registers an `atexit` handler which waits on a condition variable that is never
signalled, so a program linked against either writes every output correctly,
prints its normal-termination message, and then never exits -- and the process
cannot be killed, because the thread is blocked inside the kernel. Six lines of
Fortran reproduce it with no GPEC or VAFT code involved:

```fortran
program probe
  use netcdf
  integer :: ncid, ierr
  ierr = nf90_create("probe.nc", NF90_CLOBBER, ncid)
  ierr = nf90_close(ncid)
end program probe
```

Cutting S3 out of netCDF alone does **not** fix it: HDF5 pulls the same SDK in
through its ROS3 virtual file driver. `-BuildDependencies` builds both without
it -- HDF5 with `--disable-ros3-vfd`, netCDF-C with `--disable-s3
--disable-nczarr`, then netCDF-Fortran on top -- statically, into the prefix. It
takes 20 to 40 minutes and is needed once per prefix.

With that chain in place, `dcon` on upstream's Solov'ev regression case exits
**0** in under two seconds with the same energies it computes on Linux, and
`check_gpec.py` reports every layer green through the DCON to GPEC handoff.

The static chain also shrinks the install: nine runtime libraries beside the
executables instead of forty-eight, because netCDF and HDF5 are no longer DLLs.

#### What the build leaves in your source tree

The upstream Makefiles write their objects and binaries inside the checkout you
pointed at. GPEC ignores its own `*.o`, `*.mod` and `bin/`, but not the
`<module>/<name>.exe` files a Windows build produces, so `git status` in your
GPEC tree will show a few untracked executables. CHEASE ignores `chease` but not
`chease.exe`, for the same reason. Neither installer changes a tracked file
unless you pass `-MaterializeSymlinks`.

`-Uninstall` removes what the installer put into the prefix (`bin`, `build`,
`deps`, `logs`, `shim` and its two records) and the environment variable. It
refuses a directory that carries no record of this installer, leaves any other
file it finds there, and removes the prefix directory itself only when the
installer created it. It never touches your source tree, MSYS2, or anything
`pacman` installed.

For the same reason an install refuses a `-Prefix` (POSIX: `--prefix`) that
already exists, is not empty and was not created by the installer: give each
code a directory of its own rather than a shared one such as `~/.local`.

## Per-code notes

### CHEASE and its `NIDEAL` selection

VAFT's CHEASE adapter has one contract: GEQDSK in, GEQDSK out. It writes
CHEASE's native `EXPEQ` from the g-file (`NEQDSK=0`) and reads back the COCOS-2
EQDSK, which upstream CHEASE writes for `NIDEAL=6`, its own documented default.
`CHEASEConfig(output="geqdsk")`, the default, selects that; you do not set
`NIDEAL` yourself. Other mappings, such as `NIDEAL=9` for GENE/ORB5, produce
files the adapter does not read and are not part of it.

The adapter used to expose `nideal` and default it to `11`, the value the VEST
`jsk95` workflow runs against the CHEASE build that group uses. Upstream
validates the range in `cotrol.f90` (0 to 10) and quits before doing any
equilibrium work on anything outside it:

```
WRONG VALUE FOR NIDEAL IT HAS TO BE 1,2,3,4,5,6,7,8,9 OR 10
 after cotrol, output_flag =         -798
```

so a CHEASE built from the public repository refused the default configuration
on every platform; VAFT's default is now upstream's own 6. `CHEASEConfig(nideal=11)` still works against the
jsk95 revision, as a deprecated raw override that warns; the pipeline passes it
only when `chease.nideal` is set in its config.

### Two suite tests start running once CHEASE is installed

`test/domains/code/chease/test_chease_adapter.py` gates three tests on `$CHEASEHOME` so they skip on
a machine without CHEASE. Installing it un-skips them, and two then fail against
a CHEASE built from the public repository:

- `test_run_chease_gfile_and_equivalent_ods_input_agree` — `ZMAXIS` differs from
  the reference by about 1.5e-5 relative, against an `rtol` of 1e-7.

Both compare against the CHEASE build the VEST workflow was written for, so they
are measuring the difference between two CHEASE revisions rather than anything
about VAFT or about Windows. CI never sets `$CHEASEHOME`, so they stay skipped
there; you will only see them locally, and only after installing CHEASE.

If you need a green local suite before that is resolved, unset `CHEASEHOME` for
the run:

```powershell
$env:CHEASEHOME = $null; python -m pytest -q
```

### NUBEAM

NUBEAM has its own entry point, [`install/nubeam/windows.ps1`](nubeam/windows.ps1),
because it shares the reference cases and validation scripts with the macOS
recipe beside it. It needs a netCDF without S3, which
`install_gpec_windows.ps1 -BuildDependencies` produces, and it downloads three
NTCC dependency modules only after you pass `-AcceptNtccTerms`. Everything it
generates stays inside your NUBEAM source tree. See
[`install/nubeam/README.md`](nubeam/README.md).

### GACODE

GACODE has one entry point per platform — [`install/gacode/linux.sh`](gacode/linux.sh)
and [`install/gacode/macos.sh`](gacode/macos.sh) — each of which builds the shared and
`f2py` libraries and the requested suite members, and can run NEO's shipped `reg18`
regression case in the same invocation:

```bash
# Linux: install gfortran, make, openmpi, lapack, blas, fftw and netcdff first;
# the script names what is missing rather than installing it.
bash install/gacode/linux.sh --gacode-root ~/git/gacode --check
export GACODE_PLATFORM=TUMBLEWEED

# macOS / Apple Silicon: Homebrew dependencies are installed for you.
bash install/gacode/macos.sh --gacode-root ~/git/gacode --check
export GACODE_PLATFORM=GFORTRAN_OSX_BREW

export GACODEHOME=~/git/gacode
python install/check_gacode.py --source ~/git/gacode
```

Both recipes default to `neo,tglf` rather than `neo` alone, because
`install/check_gacode.py` requires both.

Two things about it differ from every other code here. It **builds in place**, so
`GACODEHOME` is the checkout rather than a separate prefix; and each suite member carries
its own `bin`, so the executables are `neo/bin/neo` and `tglf/bin/tglf`, not
`bin/neo`. It also needs
`GACODE_PLATFORM`, which selects `platform/exec/exec.$GACODE_PLATFORM` at run time --
`vaft.code.gacode` resolves it up front and lists the available tags, because a wrong
value otherwise fails inside a shell script without naming itself. Both recipes
build `neo,tglf` by default, which is what VAFT drives. See
[`install/gacode/README.md`](gacode/README.md), which also explains why the Linux
recipe defaults to the `TUMBLEWEED` tag out of upstream's ninety.

The TGLF-NN surrogate needs no build and no compiler at all -- only pretrained
networks, which VAFT neither vendors nor downloads. Point
`TURBULENTTRANSPORTHOME` at a TurbulentTransport.jl checkout you already hold, or
let VAFT find one in an existing Julia depot; `onnxruntime` is an optional extra
(`pip install 'vaft[surrogate]'`) needed only to run a network. The same README
covers the resolution order and what happens when two installed versions answer
to one model name.

## Tested toolchains

| Component | Windows verification | Linux verification |
| --- | --- | --- |
| OS | Windows 11, MSYS2 20260611 (UCRT64) | Ubuntu 22.04.4 LTS, x86_64 |
| gcc / gfortran | 16.2.0 | 11.4.0 |
| GNU make | 4.4.1 | 4.3 |
| BLAS / LAPACK | OpenBLAS 0.3.34 | reference netlib (`libblas`, `liblapack`) |
| HDF5 | 1.14.6, built with `--disable-ros3-vfd` | 1.10.7 (distro, serial) |
| netCDF-C / netCDF-Fortran | 4.9.3 / 4.6.1, built with `--disable-s3 --disable-nczarr` | 4.8.1 / distro `libnetcdff-dev` |
| CHEASE | `fb46366` | `fb46366` |
| GPEC | `e68d7ac2` (v1.5.7-611) | `e68d7ac2` (v1.5.7-611) |
| NUBEAM | 2021 serial distribution, with NTCC PSPLINE / PREACT / XPLASMA | not yet |

Both platforms were verified at the same CHEASE and GPEC revisions, so the two
columns are comparable rather than merely adjacent.

## EFIT and EFUND (licensed software; obtain it yourself)

EFIT is **licensed software**. It is distributed by the EFIT-AI collaboration
under the EFIT users agreement, which forbids redistributing the original or
modified sources and asks every user to register with the authors. VAFT does
not bundle EFIT, does not mirror it, and never downloads it: nothing in this
repository or in the installer fetches EFIT, and `install_efit.sh` refuses to
run until you state that you have agreed to the users agreement yourself.

Before you run anything here:

1. Read and agree to the EFIT license and users agreement that accompany the
   source (`LICENSE.rst` and the users agreement in the EFIT-AI tree).
2. Obtain authorized access to the EFIT source through the EFIT-AI channel
   (registration with the authors at `efit-support@fusion.gat.com`), and
   clone it yourself into a directory you control.
3. Keep that tree private. Do not copy it into the VAFT checkout, and do not
   commit any of its files, its build products, or the tables it generates
   from proprietary inputs.

The installer only automates what you would otherwise do by hand in a tree you
already hold: configure, build, run EFIT's own tests, and copy the two
executables into a prefix. It never clones, fetches, pulls, or changes the
revision of the source, and it does not fetch EFIT on your behalf under any
flag. Adding such a fetch would require explicit permission from the license
holder and is deliberately not offered.

### Installing EFIT

```bash
bash install/install_efit.sh --source ~/git/efit --accept-efit-users-agreement
```

**NetCDF is on, and the installer proves it rather than assuming it.** Without
NetCDF, `write_m` is compiled out and EFIT writes no m-file — no iteration
counts, no per-slice residuals. VAFT therefore passes `-DENABLE_NETCDF=ON`
(upstream's own default is `off`) and points CMake at netCDF-C and
netCDF-Fortran.

Asking is not the same as getting. `io/efitIO.cmake` reads:

```cmake
option(ENABLE_NETCDF "Enable NetCDF" off)
if(${ENABLE_NETCDF})
  find_package (NetCDF)
  if(${NetCDF_FOUND})
    set(USE_NETCDF ...)
  endif()
endif()
```

There is no `else` on the inner `if`. A `find_package` that comes up empty is
silent: the build finishes, `ENABLE_NETCDF:BOOL=ON` stays in `CMakeCache.txt`
and in the install manifest, and the first symptom is a reconstruction that
writes no m-file much later. So the installer checks the binary it just built,
and refuses to install one that cannot write m-files unless you asked for that
with `--without-netcdf`. `check_efit.py` reads the same signal, which is why
its capability line says *(read from the executable)* — a build whose record
claims NetCDF while the binary lacks it is reported as a failure, not a pass.

On native Windows, with the same acceptance:

```powershell
powershell -ExecutionPolicy Bypass -File install\install_efit_windows.ps1 C:\git\efit -AcceptEfitUsersAgreement
```

Four things differ there, and the script says so rather than hiding them:

| | Windows | POSIX |
| --- | --- | --- |
| Stack | Reserved at link time (`-Wl,--stack`, from `-StackReserveMB`) | Raised per run by the adapter with `ulimit -s` |
| BLAS | Named again at the end of the link line | Found once; a shared object needs no repeat |
| Upstream tests | Not run: all 102 are bash drivers CTest cannot start | `ctest` runs unless `--skip-tests` |
| `ls` | A five-line `shim/ls.cmd`, on the EFIT child's PATH only | A real `ls` |
| netCDF | An S3-free build, or none | Whatever `nc-config` reports |
| Prefix | `%LOCALAPPDATA%\vaft\external\efit` | `<source>/vaft-install` |

The stack is the one that matters. A native Windows image takes its reserve
from the PE header, fixed by the linker, so nothing at run time can raise it;
`vaft.code.efit` therefore runs the executables directly there instead of
wrapping them in `bash -lc "ulimit -s ..."`. The prefix differs because a build
must never land inside a checkout, which is what `Resolve-InstallPrefix`
enforces for every external code. `EFITHOME` is explicit either way, so nothing
downstream notices.

The BLAS one is worth knowing if you build by hand: CMake places BLAS ahead of
`liblsode` and `libr8slatec`, which call `dscal_`, `daxpy_` and `dswap_`. GNU ld
makes a single pass and discards an archive whose members resolve nothing yet,
so those come out undefined. The installer passes
`-DCMAKE_Fortran_STANDARD_LIBRARIES`, which CMake appends after every target
library. A Linux build never notices, because there BLAS is a shared object.

#### Two things EFIT needs at run time on Windows

**`ls`.** `set_table_dir` picks the Green-table subdirectory for a shot by
shelling out — `call system('ls '//table_dir//' > shot_tables.txt')`
(`efit/tables.F90`) — and `cmd.exe` has no `ls`. The failure is silent rather
than loud: EFIT falls back to `<link_efit>/green/` itself instead of
`<link_efit>/green/<shot range>/`, so it reads the wrong tables or none at all.

The installer writes a five-line `shim/ls.cmd` that turns EFIT's forward slashes
into the backslashes `dir /b` needs, and `vaft.code.efit` puts that directory on
the EFIT child's `PATH` and nowhere else. It is deliberately not in `bin/`: on a
user's `PATH` it would shadow a real `ls` for everything else they run.

**An S3-free netCDF.** MSYS2's netCDF links the AWS C++ S3 SDK, whose `atexit`
handler never returns — the same defect that hung DCON. Measured on one DIII-D
case, all three builds computing the identical result:

| netCDF | Exit | Files |
| --- | --- | --- |
| MSYS2's (S3-linked) | **never exits** | g + a + m |
| none | 0, in 0.5 s | g + a |
| S3-free | 0, in 0.5 s | g + a + m |

So the installer prefers the S3-free prefix that
`install_gpec_windows.ps1 -BuildDependencies` leaves behind, which does carry
the netCDF v2 Fortran API EFIT calls; it refuses an S3-linked one and says why,
building without m-file output rather than producing a binary that hangs.
`-NetcdfHome` overrides the choice and the refusal both: passing it is you
saying you know what that prefix is.

Green-function tables are not shipped with EFIT: generate them with `efund` for
the grid you intend to run, and generate them with the *same* build, because
upstream writes them big-endian by default (`CMakeLists.txt` sets
`-fconvert=big-endian` unless `ENABLE_NATIVE_ENDIAN` is on).

#### One upstream defect blocks `efit` in a serial build

`efit/efit.F90` declares `jtime` only inside `#if defined(USEMPI)`, but calls
`write_m` and `write_ot` with it unconditionally. So the file cannot compile
with MPI disabled -- which is the default, `ENABLE_PARALLEL` being `FALSE` in
upstream's own `CMakeLists.txt`.

**This is not a Windows problem.** The same configure fails on Linux and macOS;
it surfaces here only because a Windows build cannot fall back to MPI, upstream
having no `find_package(MPI)` and MS-MPI shipping no gfortran-usable `mpif.h`.

`install_efit_windows.ps1` detects it and says so, rather than handing you a
Fortran diagnostic. EFUND still builds and installs, so tables can be generated.

VAFT cannot ship a patch: the users agreement forbids distributing modified
sources. As a licensee you may fix your own tree -- moving the `jtime`
declaration out of the `USEMPI` block is enough, and with that one change both
executables build, link and run, verified on Windows 11. Please also report it
to `efit-support@fusion.gat.com` so the fix reaches everyone.

`--accept-efit-users-agreement` is a statement by you, recorded in the build
manifest, that you have agreed to the users agreement and obtained the source
through the authorized channel. Without it the script prints the requirement
and exits with status 2.

| Option | Effect |
| --- | --- |
| `--source PATH` | The EFIT source tree you obtained (or `$EFIT_SOURCE_DIR`). Required. |
| `--prefix PATH` | Install location. Default `<source>/vaft-install`. |
| `--build-dir PATH` | Out-of-tree CMake build directory. Default `<source>/build-vaft-<platform>`. |
| `--allow-dirty` | Build a tree with uncommitted changes; the modified file list and `sha256(git diff)` go into the manifest so the binary's provenance stays statable. Refused otherwise. |
| `--without-netcdf` | Build without NetCDF. EFIT then writes no m-files, so iteration counts must be scraped from the log; on by default when Homebrew `netcdf` / `netcdf-fortran` are present. |
| `--jobs N` | Parallel build jobs. |
| `--skip-tests` | Do not run EFIT's `ctest` suite after the build. |
| `--check-only` | Run `install/check_efit.py` and change nothing. |
| `--uninstall` | Remove the build directory this script configured and what it installed into the prefix; the prefix directory itself only if this script created it and it is then empty. The source tree is untouched. |

The build is configured as `Release` with `TEST_EFUND=ON` so that both
executables, `efit` and `efund`, come out of **one** configure of **one**
revision. A Green-function table is only as reproducible as the pair that
produced and consumed it, which is why the two are never installed separately.

### What an EFIT install contains

```text
<prefix>/
    bin/efit  bin/efund
    logs/     the full configure, build and ctest output
    vaft-external-install.json
```

`vaft-external-install.json` records the source path, revision, branch and
remote, whether the tree was dirty and what the diff hashed to, the exact CMake
arguments, compiler, NetCDF and BLAS/LAPACK providers, the platform and host,
the `ctest` outcome, and the sha256 and size of both executables. It is what
`--uninstall` reads and what the checker compares your checkout against, and it
is the record an EFIT run's provenance cites.

### How VAFT finds EFIT and EFUND

Point one variable at the prefix:

```bash
export EFITHOME=~/git/efit/vaft-install
```

VAFT resolves **both roles** from that one root: `$EFITHOME/bin/efit` and
`$EFITHOME/bin/efund`. If `EFITHOME` names a CMake build tree instead,
`efit/efit` and `green/efund` under it are accepted as well. There is
deliberately no second root variable for `efund`: two roots would allow the
table generator and the reconstruction code to come from two different builds,
which is exactly what a provenance record must exclude. An explicit executable
path passed in code still wins for either role, and the legacy `EFIT` variable
still names the reconstruction executable alone when `EFITHOME` is unset.

### Verifying an EFIT install

```bash
python install/check_efit.py --source ~/git/efit --prefix ~/git/efit/vaft-install
```

One line per layer: the Fortran toolchain, the source checkout and its
revision, the build record against the checkout, both executables, the build's
capabilities (build type, compiler, NetCDF), that `efit` starts, an `efund`
smoke run on EFIT's own public DIII-D support file at 33x33 with every output
file checked for its exact expected size, and finally that VAFT's own discovery
resolves both roles from `EFITHOME`. Pass `--build-tree` instead of `--prefix`
to check an uninstalled CMake build.

## Codes with no installer here, and why

`install/` carries build recipes for CHEASE, DCON/GPEC, EFIT/EFUND, NUBEAM,
GACODE and GENRAY (`install_genray.sh`; its notes are kept in this section). The
codes below without a script -- TES, TRANSP and TokaMaker -- are not the only
others `vaft.code` talks to: the generated
[external-code reference](https://vest-tokamak.github.io/vaft/develop/reference/external-codes/)
lists every integration, NICE, FLARE, PENTRC and the TGLF surrogates included. That is a deliberate stop, not an omission, so this section says
what VAFT actually does for each and what you would have to supply yourself. The
last entry, the `vaft-nn` model registry, is not a code at all but is configured
the same way.

### TES

**Not open source.** VAFT cannot distribute it, mirror it, or tell you how to
obtain it; that is between you and its authors.

What VAFT does with it, if you already hold a build: `vaft.code.tes` writes the
namelist and `cinput` (`prepare_tes_inputs`), launches `$TESHOME/bin/rtes` or,
for an unmodified source-tree build, `$TESHOME/TES/rtes`, else `$RTES`
(`run_tes`, `scan_tes`), and parses the result scalars and coil currents
(`collect_tes_outputs`). So `TESHOME` is a real, used variable — it is simply
one you point at a binary you brought. There is no `install_tes_*.sh` and no
`check_tes.py`, and adding either would imply an obtainable source that is not
there.

If you build `rtes` from source, apply `install/tes/tes_limiter_and_powell.patch`
first. It adds or changes about twenty lines, with one line of TES source
around each change as an anchor, and fixes three upstream problems found
while making TES represent the VEST inboard-limited state:

- **Limiting-point check.** `TES/find_psiab.cpp` writes `if(j=max_index)`, an
  assignment, in the check that walks inward from a limiting-point candidate.
  A candidate is therefore accepted after one step instead of the full walk.
  If no candidate passes the full walk, the most interior limiter flux is
  used, as before, rather than leaving the boundary flux undefined.
- **Unbounded refinement.** The same file refines every X-point and
  magnetic-axis candidate with `powell` on a bicubic patch of one grid cell,
  and the search is unbounded. Next to a strong in-grid current (vessel eddy
  filaments) it runs off to R ~ 1e105, and post-processing then aborts with
  "(r,z) is out of range". A refinement that ends more than one cell away
  from where it started, or does not converge, is now dropped.
- **Fatal iteration cap.** `nr/powell.cpp` ends the whole process when it hits
  its iteration cap. It now returns, and the caller checks the count.

From the directory that holds `TES/` and `nr/`:

```bash
patch -p1 --dry-run < /path/to/vaft/install/tes/tes_limiter_and_powell.patch
```

If the dry run reports no rejected hunks, apply it for real:

```bash
patch -p1 < /path/to/vaft/install/tes/tes_limiter_and_powell.patch
```

The `nr` Makefile has no dependencies, so rebuild `powell` by hand before
relinking:

```bash
cd nr && g++ -c powell.cpp && ar -rv libnr.a powell.o && cd ../TES && make rtes
```

On 39915 the forward equilibria the solver already reached are unchanged. With
vessel eddy currents, slices that crashed in post-processing (323 and 325 ms)
now complete.

### GENRAY

**Open source (https://github.com/compxco/genray); clone it yourself.**
`install/install_genray.sh --source PATH` builds the committed revision in a
temporary directory (it exports `git archive HEAD`, so no source file is touched
and uncommitted changes are not built), installs `bin/xgenray` into
`<source>/vaft-install` (an untracked directory; `--prefix` moves it), and
runs `install/check_genray.py`. The checker reruns upstream's own EC regression
case (`00_Genray_Regression_Tests/ci-tests/test-EC-ITER-Centra-CD`) and compares
power, driven current and ray end points with upstream's `gold-genray.nc`.
Export `GENRAYHOME` to the prefix it prints.

Two build choices worth knowing:

* **No PGPLOT.** Upstream links `-lpgplot -lX11` for its diagnostic plots. VAFT
  reads `genray.nc` only, so the build links `install/genray/pgplot_stub.f`
  (empty routines) instead. The rays and the netCDF file are unchanged.
* **`-Wl,-noinhibit-exec` is dropped.** Upstream's makefiles pass it, and with it
  GNU ld writes an executable even when symbols are unresolved. The installer
  clears it, so a missing routine fails the build.

`vaft.code.genray` turns `ec_launchers + equilibrium + core_profiles` into a
GENRAY case (`prepare_genray_inputs`), runs it (`run_genray`, or `run` for all
three steps), and maps the rays into IMAS `waves` (`genray_to_waves`). The wave
mode is required and is never inferred. Launched power and Zeff come from the
ODS or must be passed. A fitted Te that reaches zero at the separatrix is refused
unless you pass `minimum_temperature_ev`. GENRAY exits 0 on some input errors, so
`GENRAYResult.ok` also requires a `genray.nc`. Native Windows is not supported:
upstream ships no Windows build that VAFT has verified.

### TRANSP

**Not open source, and nothing here would launch it anyway.** TRANSP runs at the
facility that hosts it; VAFT only reads what it produced.

`vaft.code.transp` is read-only by construction and says so in its own module
docstring: no `inputs.py`, no `runner.py`, and **no `$TRANSPHOME`**. You hand
`read_transp_output` a `<runid>.CDF` file and get a lazy view over it, a time
slice, the enclosed torque, and one conversion into VAFT's kinetic-profile
container. Nothing is installed because nothing is executed.

### TokaMaker (OpenFUSIONToolkit)

Open source, but a **Python package rather than an executable under a
`*HOME`**, so it arrives through pip and not through a script here.

`vaft.code.tokamaker` imports `OpenFUSIONToolkit`, a ctypes shim over the
compiled `liboftpy`. Install the upstream release from PyPI; its wheels (macOS
arm64/x86_64, Linux x86_64/aarch64) bundle the compiled libraries and the
Fortran runtime, so nothing is built and no environment variable is needed:

```bash
pip install 'vaft[tokamaker]'          # = pip install 'openfusiontoolkit>=26.9'
```

**26.9 is the minimum.** Earlier releases rebuild F(psi) as a reflection about
F0 instead of with its sign whenever F0 < 0 (B_T < 0) in the F*F' profile mode
TokaMaker uses (upstream issue #321, fixed in #322): the equilibrium converges,
but the FPOL, q and B_T it writes are wrong. `vaft.code.tokamaker` refuses a
F0 < 0 solve on such a version.

To use your own build of the official repository instead, run its
`make install` and point `OFT_ROOTPATH` at that install prefix (the directory
holding `python/` and `bin/`). A source tree that was never installed reports no
version; for F0 < 0 it then needs `VAFT_TOKAMAKER_ALLOW_UNVERSIONED_OFT=1`, set
only after checking that it contains upstream #322.

Every import is deferred, so `vaft.code.tokamaker` imports cleanly on a machine
without it and reports the absence when you actually call something. There is no
`check_tokamaker.py`: `import OpenFUSIONToolkit` already answers the only
question such a checker would ask.

### vaft-nn (VAFT's published models)

**A private registry, not a build.** Trained models are produced by
`vaft.process.ml` and published to
[`VEST-Tokamak/vaft-nn`](https://github.com/VEST-Tokamak/vaft-nn). That
repository holds metadata only. `models/<name>/releases.yaml` lists the versions,
their lifecycle status (candidate, validated, production, deprecated), the
SHA-256 of each version's manifest, and stage aliases such as `production`. The
weights are GitHub Release assets. Clone it and point `VAFT_NN_HOME` at the
checkout:

```bash
git clone git@github.com:VEST-Tokamak/vaft-nn.git ~/git/vaft-nn
export VAFT_NN_HOME=~/git/vaft-nn
gh auth login                                   # once
python install/check_vaft_nn.py                 # registry, cache, gh access
```

Nothing is compiled, so there is no installer. `vaft.process.ml.fetch_model` downloads a
release into the cache (`$VAFT_NN_CACHE`, else the platform cache directory)
with `gh release download`. That reuses the GitHub CLI's login, so no token is
ever passed to or stored by VAFT, following the HSDS credential rule above. A
downloaded file is kept only if its SHA-256 equals the one the registry's
reviewed manifest pins, and a stage alias is resolved to an exact version before
anything loads. `check_vaft_nn.py` reports on each layer:
- the checkout and its revision;
- every model's release index and pinned manifests;
- which versions are complete in the cache;
- whether `gh` is installed and logged in, as yes or no only.

## Uninstalling

Removing VAFT is the exact inverse of the bootstrap, and it exists so the
installation can be tested honestly. On a machine that already has VAFT, a
rerun of the bootstrap only ever takes the *update* path; the only way to
exercise a real first installation again is to remove what the last one left
behind.

| Platform | Command (from the repository root) |
| --- | --- |
| Linux, macOS, Windows inside WSL2 | `bash install/uninstall.sh` |
| Windows, native | `powershell -ExecutionPolicy Bypass -File install\uninstall_windows_native.ps1` |

One POSIX entry point covers three platforms because removal is identical on
all of them; there is no per-platform difference to write down.

```bash
bash install/uninstall.sh --dry-run   # print the plan, change nothing
bash install/uninstall.sh             # list what will go, then confirm
bash install/uninstall.sh --yes       # skip the confirmation, for scripting
```

The PowerShell script takes `-DryRun`, `-Yes` and `-KeepBuildArtifacts`.

### What it removes

Exactly the artifacts listed in
[What the bootstrap changes](#what-the-bootstrap-changes-on-your-machine), in
the one order that works:

1. **The user-level `vaft` kernelspec** — first, because it is removed through
   `conda run -n vaft`, and once the environment is gone there is no
   interpreter left to run that command. If the environment is already absent
   or its Jupyter is broken, the script falls back to deleting the kernelspec
   directory so the spec can never be orphaned.
2. **The `vaft` Conda environment** — `conda env remove --name vaft`. The
   editable installation lives inside it and goes with it.
3. **The `vaft.egg-info/` directory** the editable install leaves in your
   checkout — the one leftover a reinstall would otherwise inherit. Pass
   `--keep-build-artifacts` (`-KeepBuildArtifacts`) to leave it.

`build/` and `dist/` are deliberately *not* touched. The bootstrap never
creates them; `python -m build` does, when a maintainer cuts a release. Deleting
someone's release artifacts is not this script's job.

If the `vaft` environment is active in your shell, the script stops before
removing anything and asks you to `conda deactivate` first. Conda refuses to
delete an environment you are standing in, and since the kernelspec has to go
first, a refusal part-way would leave you with a working environment and no
kernel.

### What it never removes

- **`~/.hscfg`.** The bootstrap never wrote it — `vaft hsds configure` (or
  `hsconfigure`) did, when you ran it — and it holds your HSDS credentials. Uninstalling VAFT should not
  make you type them again.
- **Any Conda environment whose name is not exactly `vaft`.** The removal is
  pinned to `--name vaft`, with no prefix or pattern match, so an environment
  you named `vaft-experiment` is never in scope. This is enforced by a test,
  not left to convention.
- **Your repository checkout**, beyond that one directory. Like the bootstrap,
  the uninstaller runs no destructive Git command: the artifact is deleted by
  explicit path, never with `git clean`.
- **Conda or Git themselves.** The bootstrap refuses to install them, so the
  uninstaller has no business removing them.

### Testing that an installation is repeatable

Running the uninstaller twice is a no-op: with nothing installed every step
reports `SKIP` and the script exits 0. That makes the following loop the
supported way to re-verify a machine end to end:

```bash
bash install/macos.sh
bash install/uninstall.sh --yes
bash install/macos.sh
bash install/uninstall.sh --yes
```

The second installation is the one that matters. If it does not behave like the
first — same environment created from scratch, same kernel registered, same
checker verdict — then the uninstaller left state behind. CI runs exactly this
cycle on Linux, macOS and native Windows.

## Troubleshooting

**`conda: command not found`** — Conda is installed but not on `PATH`. Reopen
your shell. On Windows, use the "Anaconda PowerShell Prompt" or run
`conda init powershell` once and reopen PowerShell.

**`running scripts is disabled on this system` (Windows)** — invoke the script
as `powershell -ExecutionPolicy Bypass -File install\windows_native.ps1` rather
than changing your machine-wide execution policy.

**`[FAIL] VAFT resolves to this checkout`** — an unrelated `vaft` (typically an
old `pip install vaft` from PyPI) is shadowing your clone. Fix it with:

```bash
conda run -n vaft python -m pip uninstall -y vaft
conda run -n vaft python -m pip install -e .
```

**`[FAIL] Python (vaft) kernel`, "no `vaft` kernel is registered"** — register
it by rerunning the bootstrap, which is safe to repeat:

```bash
bash install/linux.sh
```

**JupyterLab shows no "Python (vaft)" kernel** — you started Jupyter from a
different environment. Run `conda activate vaft` first, or rerun the bootstrap.

**`vaft: command not found`** or **`hsget: command not found`** — the VAFT and
`h5pyd` command-line tools live inside the environment. Run `conda activate vaft`
first.

**A network check fails but everything else passes** — that is expected off
campus or without credentials. The whole offline course works anyway; the HSDS
connection is only needed for live database access.

**Something else** — rerun the bootstrap script (it is safe to repeat), then
paste the full output of `conda run -n vaft python install/check_vaft_environment.py`
into your question.

## Verification status

| Path | How it is verified |
| --- | --- |
| Linux | Automated in CI (`.github/workflows/bootstrap-ci.yml`): install → uninstall → install → uninstall |
| macOS | Automated in CI, same install/uninstall cycle |
| Windows native | Automated in CI, same install/uninstall cycle |
| Windows WSL2 | Syntax and static checks in CI; the full run is verified **manually**, because GitHub-hosted runners cannot start WSL2 |
| CHEASE, Windows native | Verified **manually** on a clean Windows 11 machine: build, VAFT discovery, a refinement of a packaged equilibrium, and its comparison metrics. Not automated -- hosted runners have no Fortran toolchain, and a full build takes tens of minutes. |
| DCON/GPEC, Windows native | Verified **manually** on a clean Windows 11 machine with `-BuildDependencies`: build, VAFT discovery, the DCON to GPEC handoff on upstream's Solov'ev regression, and its energies. Not automated -- hosted runners have no Fortran toolchain and the dependency chain alone takes half an hour. The script-level guarantees are pinned by `test/architecture/packaging/test_install_bootstrap.py`, which runs in CI on every platform. |
| EFIT/EFUND, Windows native | Verified **manually** on Windows 11, end to end: build, runtime-library colocation, EFUND's seven Green tables byte-exact, and a full DIII-D reconstruction of shot 186610 at 2400 ms driven through `vaft.code.efit` with no MSYS2 on `PATH` -- chi^2 2.081E+01, q95 2.956, g-file, a-file and m-file written, process exits 0. Requires one upstream defect fixed in your own tree; see below. |
| CHEASE, Linux | Verified **manually** on Ubuntu 22.04.4 (gfortran 11.4.0) at `fb46366`: `install_chease.sh` build, install, `--check-only`, a second run for idempotency, and `--uninstall`. `check_chease.py` reports every layer green, including the refinement of the packaged `g039915.00319` -- `q_rms_rel=0.0144`, `pressure_rms_rel=0.0655`, `current_rel_diff=0.0429`. Not automated: hosted runners have no Fortran toolchain. |
| DCON/GPEC, Linux | Verified **manually** on the same machine at `e68d7ac2`: `install_gpec.sh` build with OpenMP, install of all six executables, and the same lifecycle. `check_gpec.py` reports every layer green through the DCON to GPEC handoff (`euler.bin` 4114900 bytes), with `DCON numerical agreement` reporting plasma **14.28**, vacuum **2.355**, total **16.63**, stable. The Windows section above says that build computes "the same energies it computes on Linux"; these are those energies, written down so the claim can be re-checked rather than taken. Not automated, for the same reason. |
| CHEASE, macOS | Verified **manually** on Apple Silicon (Homebrew gfortran 16) against a pristine `0b2a7d2`: `install_chease.sh` with no flags of its own builds a correct binary, because the makefile's default `F90FLAGS` already carries `-ffree-line-length-none`. `check_chease.py` green throughout -- `q_rms_rel=0.0144`, `pressure_rms_rel=0.0655`, `current_rel_diff=0.0429`, the same numbers as the Linux row. |
| DCON/GPEC, macOS | Verified **manually** on the same machine at `e68d7ac2`, after teaching `install_gpec.sh` to resolve netCDF-C separately: Homebrew keeps netcdf and netcdf-fortran in separate kegs, and `nf-config` names `-lnetcdf` while giving only netcdf-fortran's library directory, so the link failed with `ld: library 'netcdf' not found`. With that fixed, all six executables build and `check_gpec.py` is green through the handoff -- plasma **14.28**, vacuum **2.355**, total **16.63**, stable. |
| GACODE (NEO, TGLF), Linux and macOS | Verified **manually** on both, `--codes neo,tglf`: Ubuntu 22.04.4 at `b49339750` and Apple Silicon at `6357db30`. NEO's `reg18` reproduces `0.12268957E+02` to every digit on both. On macOS TGLF was compiled from an emptied `tglf/src`, not found already built; GACODE ships no TGLF regression, so for TGLF what is verified is the build and VAFT's discovery of it, not a number. See [`install/gacode/README.md`](gacode/README.md). |
| TES, TRANSP, TokaMaker | No installer by design -- TES and TRANSP are not open source, and TokaMaker is a pip package. See [Codes with no installer here](#codes-with-no-installer-here-and-why). |
