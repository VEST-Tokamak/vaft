#!/usr/bin/env python3
"""Verify that built VAFT distributions obey the PyPI data policy."""

from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path


# Single source of truth for the ``vaft/data`` policy: individually whitelisted
# files, plus the suffixes allowed inside each shipped category directory.
# Keep in sync with ``[tool.setuptools.package-data]``.
_ALLOWED_DATA_FILES = {
    "geometry/Coil_info.mat",
    "geometry/VEST_DiscretizedCoilGeometry_Full_ver_1906.mat",
    "geometry/VEST_DiscretizedCoilGeometry_Full_ver_2507.mat",
    "geometry/VEST_em_coupling_pf_versions.npz",
    "geometry/VEST_passive_wall_2409.npz",
    "geometry/VEST_static_geometry.json.gz",
    "geometry/camera_visible/intrinsics.json",
    "geometry/camera_visible/calib_points_34764.json",
    "geometry/camera_visible/calib_points_39915.json",
    "geometry/camera_visible/calib_points_47518.json",
    "geometry/camera_visible/pose_34764.json",
    "geometry/camera_visible/pose_39915.json",
    "geometry/camera_visible/pose_47518.json",
    "legacy/sxr_te_ratio_be_al.csv",
    "legacy/langmuir_probe_positions.csv",
    "samples/39915/manifest.yaml",
    "samples/41524/manifest.yaml",
    "samples/40600/manifest.yaml",
    "samples/41672/manifest.yaml",
    "samples/42962/manifest.yaml",
    "samples/45531/manifest.yaml",
    "samples/48224/manifest.yaml",
    # Which Release asset holds each reference sample (#2328); read by the resolver.
    "samples/release_lock.yaml",
    # Which Release asset holds each vaft/data/legacy reference (#2598).
    "samples/legacy_release_lock.yaml",
    # The EFIT baseline lock and the small inputs EFIT reads beside the Green
    # tables, so an installed package can download the baseline and run EFIT
    # against it (#2330); the tables themselves are Release assets.
    "efit/baseline_lock.yaml",
    "efit/efund_table_manifest.json",
    "efit/mhdin.dat",
    "efit/lim.dat",
    "efit/dprobe.dat",
}

# The compact variant setup.py swaps in for ``samples/39915``. The sdist must
# carry it because the build hook reads it from there; the wheel must not, or
# the same sample ships twice against the size budget. Kept out of
# ``_ALLOWED_DATA_FILES`` because that set is also what every distribution is
# *required* to contain.
# Exactly the files setup.py's build_py hook reads: its IMAS netCDF twin
# (wheel_samples/39915/imas.nc) is repository-only since 0.8.0 and ships in
# neither artifact.
_SDIST_ONLY_DATA_FILES = {
    "wheel_samples/39915/manifest.yaml",
    "wheel_samples/39915/omas.json.gz",
}
# What that hook writes: the projection, at the path the released sample
# occupies in a checkout. The released samples/39915/omas.json.gz is a Release
# asset (#2331) and never ships; the sdist carries the projection only, so a
# checkout without the released bytes (#207) still builds. The IMAS netCDF
# twin (samples/39915/imas.nc) is repository-only since 0.8.0 in both forms.
_WHEEL_ONLY_DATA_FILES = {
    "samples/39915/omas.json.gz": "wheel_samples/39915/omas.json.gz",
}
_ALLOWED_DATA_SUFFIXES = {
    # Code, not data: the public-database readers ship; the databases they
    # read are fetched at run time and never shipped.
    "public/": (".py",),
    # No YAML: the equilibrium magnetics YAMLs that lived here are retired into
    # the vest.yaml sensor registry, and a distribution carrying one
    # would ship a second, stale sensor inventory.
    "geometry/": (".csv",),
    "gpec/": (".in", ".dat"),
    "legacy/": (".txt", ".yaml"),
    # ShotLog era schemas, read at run time by vaft.machine_mapping.pulse_schedule;
    # package-data in pyproject.toml and an explicit include in MANIFEST.in.
    "shotlog/schemas/": (".yaml",),
    "unified/vest_diagnostics/": (".yaml", ".gz"),
}

# Issue studies under vaft/validation/studies: the folders whose
# scripts ship, and only their ``.py`` files.  Notes, run records and the
# repository-only folders (ec_launcher_cad_266, nice_issue_666*, vest_cad_mesh_1100) never ship;
# ``[tool.setuptools.packages.find] exclude`` and MANIFEST.in make the same
# decision, and ``_allowed_study_file`` catches either one drifting.
_STUDIES = "vaft/validation/studies/"
_SHIPPED_STUDIES = {"fixed_free_1608"}
_SHIPPED_STUDY_SCRIPTS = {
    "fixed_free_1608/closure.py",
    "fixed_free_1608/direct_fit.py",
    "fixed_free_1608/matrix.py",
    "fixed_free_1608/vacuum_response.py",
    "fixed_free_1608/vfixed_fit.py",
}

REQUIRED_FILES = {
    "vaft/validation/studies/__init__.py",
    "vaft/validation/studies/fixed_free_1608/__init__.py",
    "vaft/.hscfg.example",
    "vaft/machine_mapping/vest.yaml",
    # The equilibrium magnetic sensor registry reader; vest.yaml holds
    # the sensors themselves.
    "vaft/machine_mapping/magnetics_registry.py",
    "vaft/data/geometry/line_of_sight_endpoints.csv",
    "vaft/data/gpec/gpec.in",
    "vaft/data/legacy/diagnostic-trigger-settings.yaml",
    "vaft/data/legacy/sql_table.txt",
    # ``prune vaft/data`` in MANIFEST.in would drop the subpackage from the sdist.
    "vaft/data/public/__init__.py",
    "vaft/data/shotlog/schemas/common.yaml",
    "vaft/data/unified/vest_diagnostics/manifest.yaml",
    "vaft/data/unified/vest_diagnostics/omas.json.gz",
    # Runtime data outside vaft/data: ``_allowed_data_file`` never looks there,
    # so only this set notices a distribution that lacks them.
    # The revision-pinned VEST NICE parameters and the compatibility header
    # NICE builds are force-included with (vaft.code.nice).
    "vaft/code/nice/vest_reference_param.xml",
    "vaft/code/nice/upstream_compat.h",
    "vaft/diagram/images/vest_machine.jpg",  # the machine photo vaft.diagram scenes render onto
    # The TikZ template every vaft.diagram scene renders into.
    "vaft/diagram/templates/standalone.tex",
    # The hosted-GUI deployment templates: a server installing from
    # PyPI gets the unit, env file and nginx configuration its own
    # ``vaft gui --hosted`` is meant to be deployed with.
    "vaft/deploy/__init__.py",
    "vaft/deploy/gui/__init__.py",
    "vaft/deploy/gui/vaft-gui.service",
    "vaft/deploy/gui/vaft-gui.env.example",
    "vaft/deploy/gui/nginx-vaft-gui.conf",
    "vaft/deploy/gui/vaft-gui-proxy.conf",
    "vaft/deploy/gui/vaft-gui-test.service",
    "vaft/deploy/gui/vaft-gui-test.env.example",
    "vaft/deploy/gui/nginx-vaft-gui-test-locations.conf",
    "vaft/deploy/gui/nginx-vaft-gui-test-http.conf",
    "vaft/deploy/gui/vaft-gui-test-proxy-headers.conf",
    "vaft/deploy/gui/smoke.py",
    "vaft/deploy/gui/test-instance.sh",
} | {f"vaft/data/{name}" for name in _ALLOWED_DATA_FILES} | {
    f"{_STUDIES}{name}" for name in _SHIPPED_STUDY_SCRIPTS
}


#: The split-file magnetics inventory retired into the vest.yaml sensor registry.
#: Frozen copies live in test/data/legacy_magnetics, which never ships.
RETIRED_MAGNETICS_FILES = frozenset(
    {
        "vaft/data/geometry/MD.yaml",
        "vaft/data/geometry/VEST_MagneticsGeometry_Full_ver_2302.yaml",
        "vaft/data/geometry/table.yaml",
    }
)


def _distribution_names(path: Path) -> set[str]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return set(archive.namelist())

    with tarfile.open(path) as archive:
        names = set()
        for info in archive.getmembers():
            if not info.isfile():
                continue
            _, separator, relative = info.name.partition("/")
            if separator and relative:
                names.add(relative)
        return names


def _member_bytes(path: Path, name: str) -> bytes:
    """The bytes of ``name`` (relative to the distribution root) in a wheel or sdist."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return archive.read(name)
    with tarfile.open(path, "r:gz") as archive:
        for info in archive.getmembers():
            if info.isfile() and info.name.partition("/")[2] == name:
                handle = archive.extractfile(info)
                assert handle is not None
                return handle.read()
    raise KeyError(f"{path.name}: no {name}")


def _verify_projection(wheel: Path, sdist: Path) -> None:
    """The wheel's swapped-in sample is byte-for-byte the sdist's projection."""
    pairs = {**_WHEEL_ONLY_DATA_FILES, "samples/39915/manifest.yaml": "wheel_samples/39915/manifest.yaml"}
    for target, source in pairs.items():
        if _member_bytes(wheel, f"vaft/data/{target}") != _member_bytes(sdist, f"vaft/data/{source}"):
            raise ValueError(
                f"{wheel.name}: vaft/data/{target} is not the projection "
                f"vaft/data/{source} that {sdist.name} carries"
            )


def _allowed_data_file(name: str) -> bool:
    if not name.startswith("vaft/data/"):
        return True

    relative = name.removeprefix("vaft/data/")
    if "/" not in relative:
        return relative.endswith(".py")
    if relative in _ALLOWED_DATA_FILES or relative in _SDIST_ONLY_DATA_FILES:
        return True
    if relative in _WHEEL_ONLY_DATA_FILES:
        return True  # required in the wheel, refused in the sdist (_verify_distribution)
    for category, suffixes in _ALLOWED_DATA_SUFFIXES.items():
        if relative.startswith(category):
            return relative.endswith(suffixes)
    return False


def _allowed_study_file(name: str) -> bool:
    if not name.startswith(_STUDIES):
        return True
    relative = name.removeprefix(_STUDIES)
    if relative == "__init__.py":
        return True
    folder, separator, _ = relative.partition("/")
    return bool(separator) and folder in _SHIPPED_STUDIES and relative.endswith(".py")


def _verify_distribution(path: Path) -> None:
    names = _distribution_names(path)
    missing = sorted(REQUIRED_FILES - names)
    if missing:
        raise ValueError(f"{path.name}: missing required files: {', '.join(missing)}")

    retired = sorted(names & RETIRED_MAGNETICS_FILES)
    if retired:
        raise ValueError(
            f"{path.name}: ships retired magnetics inventory files (#2158): {', '.join(retired)}"
        )

    forbidden_data = sorted(name for name in names if not _allowed_data_file(name))
    if forbidden_data:
        raise ValueError(
            f"{path.name}: contains repository-only data: {', '.join(forbidden_data)}"
        )

    forbidden_studies = sorted(name for name in names if not _allowed_study_file(name))
    if forbidden_studies:
        raise ValueError(
            f"{path.name}: contains repository-only issue-study files: "
            f"{', '.join(forbidden_studies)}"
        )

    sdist_only = {f"vaft/data/{name}" for name in _SDIST_ONLY_DATA_FILES}
    if path.suffix == ".whl":
        duplicated = sorted(name for name in names if name in sdist_only)
        if duplicated:
            raise ValueError(
                f"{path.name}: ships the compact wheel sample as well as the copy "
                f"setup.py swaps into samples/: {', '.join(duplicated)}"
            )
        absent = sorted(f"vaft/data/{name}" for name in _WHEEL_ONLY_DATA_FILES
                        if f"vaft/data/{name}" not in names)
        if absent:
            raise ValueError(
                f"{path.name}: missing the compact sample the build hook writes: "
                f"{', '.join(absent)}"
            )
    else:
        absent = sorted(sdist_only - names)
        if absent:
            raise ValueError(
                f"{path.name}: missing the compact sample the build hook reads: "
                f"{', '.join(absent)}"
            )
        released = sorted(f"vaft/data/{name}" for name in _WHEEL_ONLY_DATA_FILES
                          if f"vaft/data/{name}" in names)
        if released:
            raise ValueError(
                f"{path.name}: ships a released reference sample (a Release asset, "
                f"#2331); the sdist carries only the projection: {', '.join(released)}"
            )

    if path.suffix != ".whl" and any(name.startswith("test/") for name in names):
        raise ValueError(
            f"{path.name}: source distribution must not include repository tests"
        )

    # ``_allowed_data_file`` only inspects names under ``vaft/data/``, so a
    # documentation path would pass every other check while counting against
    # the wheel size budget.
    documentation = sorted(name for name in names if name.startswith("docs/"))
    if documentation:
        raise ValueError(
            f"{path.name}: must not include the documentation site: "
            f"{', '.join(documentation[:5])}"
        )

    print(f"verified {path.name} ({len(names)} files)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dist_dir", type=Path, help="directory containing wheel and sdist artifacts"
    )
    # 26 MiB since 2026-10-07: the unified VEST diagnostics fixture (0.93 MiB, read by
    # vaft.data.resources) ships in the wheel (release 0.8.0 decision).
    parser.add_argument("--max-wheel-mib", type=float, default=26.0)
    args = parser.parse_args()

    wheels = sorted(args.dist_dir.glob("*.whl"))
    sdists = sorted(args.dist_dir.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError("expected exactly one wheel and one source distribution")

    wheel_size_mib = wheels[0].stat().st_size / 1024 / 1024
    if wheel_size_mib > args.max_wheel_mib:
        raise ValueError(
            f"{wheels[0].name}: {wheel_size_mib:.1f} MiB exceeds "
            f"the {args.max_wheel_mib:.1f} MiB limit"
        )

    for path in (*wheels, *sdists):
        _verify_distribution(path)
    _verify_projection(wheels[0], sdists[0])
    print(f"wheel size: {wheel_size_mib:.1f} MiB")


if __name__ == "__main__":
    main()
