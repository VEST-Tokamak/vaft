#!/usr/bin/env python3
"""Import-and-use smoke test for a fresh `pip install vaft` on a minimal system.

Run by the wheel-portability workflow inside minimal distribution containers
(no compilers, no X11/GL), one interpreter per job. It exercises what the static
audit cannot see: libraries the compiled wheels only open with dlopen at run
time, and the real dynamic loader of each distribution.

Each check runs even if an earlier one failed, so one job reports every broken
piece at once. Exit status 1 when any check fails.
"""

from __future__ import annotations

import importlib
import platform
import sys
import tempfile
import traceback


def check_imports() -> str:
    loaded = []
    # Compiled dependencies whose failure would only show up at first use.
    for module in ("vaft", "numpy", "scipy", "h5py", "netCDF4", "cv2", "imas_core._al_lowlevel", "imas"):
        importlib.import_module(module)
        loaded.append(module)
    return ", ".join(loaded)


def check_imas_round_trip() -> str:
    import imas

    with tempfile.TemporaryDirectory(prefix="vaft-smoke-") as directory:
        uri = f"imas:hdf5?path={directory}/entry"
        profiles = imas.IDSFactory().core_profiles()
        profiles.ids_properties.homogeneous_time = imas.ids_defs.IDS_TIME_MODE_HOMOGENEOUS
        profiles.time = [0.5]
        with imas.DBEntry(uri, "w") as entry:
            entry.put(profiles)
        with imas.DBEntry(uri, "r") as entry:
            back = entry.get("core_profiles")
    if float(back.time[0]) != 0.5:
        raise AssertionError(f"read back time {back.time[0]!r}, expected 0.5")
    return "core_profiles written and read back through the HDF5 backend"


def check_libnsl_shim() -> str:
    try:
        from vaft import compat
    except ImportError as error:
        return f"vaft.compat unavailable: {error}"
    state = getattr(compat, "_LIBNSL_SHIM_STATE", None)
    return f"libnsl shim: {state}" if state is not None else "this VAFT has no libnsl shim"


CHECKS = (
    ("imports", check_imports),
    ("IMAS round trip", check_imas_round_trip),
    ("libnsl shim state", check_libnsl_shim),
)


def main() -> int:
    print(f"Python {platform.python_version()} on {platform.platform()}")
    failed = False
    for name, check in CHECKS:
        try:
            print(f"[PASS] {name}: {check()}")
        except BaseException as error:  # noqa: BLE001 - report every failure, then exit 1
            failed = True
            print(f"[FAIL] {name}: {type(error).__name__}: {error}")
            traceback.print_exc()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
