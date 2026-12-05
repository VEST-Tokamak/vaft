# Releasing VAFT

## One-time setup

1. On PyPI, add a GitHub Trusted Publisher for `VEST-Tokamak/vaft` with the
   workflow filename `release-pypi.yml` and environment `pypi`.
2. In GitHub repository settings, create the `pypi` environment and require a
   maintainer review before deployment.
3. Protect `main` and require the `Package CI / package` check before merging.

The workflow uses GitHub OIDC, so no PyPI API token should be stored in GitHub
secrets.

## Release procedure

1. Update `vaft/version.py` to the next PEP 440 version.
2. Update the release notes or project changelog.
3. Merge the release commit into `main` only after Package CI and the
   `Wheel portability` check pass (see [Install portability](#install-portability)).
4. From the updated `main` branch, build and validate the distributions:

   ```bash
   python -m build
   python test/verify_dist.py dist --max-wheel-mib 25
   python -m twine check dist/*
   ```

5. Create and push a matching tag that points at the validated commit:

   ```bash
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

6. Approve the `pypi` environment deployment in GitHub Actions. The workflow
   rebuilds, validates, and publishes the artifacts.
7. Confirm the stable documentation republished. Merging into `main` triggers
   the `Docs` workflow, which rebuilds both tracks and publishes one commit to
   `gh-pages`; the site root should then name the release commit:

   ```bash
   curl -sS https://vest-tokamak.github.io/vaft/provenance.yml
   ```

   The release also carries `docs/` from `develop` to `main`, so anything the
   development documentation gained since the last release becomes the stable
   documentation here.

PyPI versions are immutable. If publishing fails after upload, publish a new
version rather than trying to overwrite `vX.Y.Z`.

## Install portability

`.github/workflows/wheel-portability.yml` asks whether `pip install vaft`
works on systems the test matrix never runs on. It runs on pull requests into
`main`, on pushes to `main`, weekly, on a develop pull request labelled
`wheel-portability` (use it for dependency changes), and by hand. The label is
read on the next push: add it, then push or close and reopen the pull request.

- **audit** resolves VAFT's dependencies for every supported Python on
  Linux x86_64/aarch64, macOS arm64 and Windows, downloads the compiled wheels
  a user would get, and checks each shared library their binaries need against
  `.github/wheel-portability-policy.json`. It executes nothing it downloads.
  The policy is stricter than manylinux: libraries current distributions have
  dropped (`libnsl.so.1`) fail, and so do X11/GL/GLib libraries reached when a
  Python module is imported, because servers and containers lack them. A
  library only a plugin loads, and an sdist-only package without compiled
  sources, are warnings. A package that would be compiled at install time fails:
  compiled wheels exist but none fits the cell, or there is no wheel at all and
  the sdist has C/C++/Cython/Fortran/Rust sources. macOS is audited at the
  oldest release VAFT supports on Apple silicon, macOS 15 (opencv and netCDF4
  publish arm64 wheels only for 15 and later).
- **smoke** installs this checkout into minimal AlmaLinux/Rocky 10, Debian,
  Fedora and Ubuntu images, with no compiler or X11, and imports the compiled
  stack and round-trips an IDS through imas_core.

The weekly run matters because the failure usually comes from an upstream
release reaching users of an already-published VAFT. A failed weekly run opens
or updates the issue "Wheel portability: scheduled run failed".

A finding that is understood and mitigated becomes an entry under
`exceptions` in the policy file. Each entry names the wheel, binary and
dependency patterns, the tracking issue and the mitigation. Delete the entry
when the upstream wheel is fixed. A source-build exception may also set
`smoke_prebuild`. The smoke job then builds that requirement in a manylinux
image and offers the wheel to the compiler-less containers, so one excepted
package does not fail every cell, while any other source build still does. To reproduce one cell locally (needs `uv`):

```bash
python .github/scripts/audit_binary_wheels.py --platform linux --arch x86_64 --python 3.12
```

## Distribution policy

`test/verify_dist.py` is the release gate for package contents. It requires the
runtime geometry resources, all sample manifests, the paired `samples/39915` artifacts,
`legacy/sql_table.txt`, and
`legacy/diagnostic-trigger-settings.yaml`; it rejects repository-only samples
and source-distribution tests, and limits the wheel to 25 MiB.

Keep the distribution rules in `pyproject.toml`, `MANIFEST.in`, and
`test/verify_dist.py` synchronized whenever the PyPI data policy changes.
