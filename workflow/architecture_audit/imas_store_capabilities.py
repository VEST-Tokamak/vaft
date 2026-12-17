#!/usr/bin/env python3
"""Probe native DBEntry operations on disposable, same-DD local entries."""

import sys
from contextlib import contextmanager
from importlib.metadata import version
from pprint import pformat
from tempfile import TemporaryDirectory
from typing import NamedTuple

import imas
from imas.exception import DataEntryException
from imas.ids_defs import CLOSEST_INTERP, IDS_TIME_MODE_HOMOGENEOUS
from imas_core.exception import ImasCoreBackendException

DD = "3.41.0"
IDS = "equilibrium"
TIMES = (0.0, 1.0, 2.0)


class Trace(NamedTuple):
    name: str
    time: tuple
    ip: tuple


BASE = {
    0: Trace("", TIMES, (101, -102, 103)),
    2: Trace("second", TIMES, (-201, 202, -203)),
}
NEW = Trace("third", TIMES, (301, -302, 303))
REPLACEMENT = Trace("revised", TIMES, (401, -402, 403))
SLICE = Trace("second", (3.0,), (204,))


def equilibrium(data):
    ids = imas.IDSFactory(DD).equilibrium()
    ids.ids_properties.homogeneous_time = IDS_TIME_MODE_HOMOGENEOUS
    if data.name:
        ids.ids_properties.name = data.name
    ids.time = list(data.time)
    ids.time_slice.resize(len(data.time))
    for item, ip in zip(ids.time_slice, data.ip, strict=True):
        item.global_quantities.ip = ip
    return ids


def trace(ids):
    return Trace(
        ids.ids_properties.name.value,
        tuple(map(float, ids.time)),
        tuple(float(item.global_quantities.ip) for item in ids.time_slice),
    )


def readback(uri, target):
    """Read the target independently of the index, even after deletion."""
    with imas.DBEntry(uri, "r", dd_version=DD) as entry:
        listed = list(map(int, entry.list_all_occurrences(IDS)))
        values = {}
        for occ in sorted(set(listed) | BASE.keys() | {target}):
            try:
                values[occ] = trace(entry.get(IDS, occ))
            except DataEntryException as exc:
                if str(exc) not in (
                    f"IDS '{IDS}', occurrence {occ} is empty.",
                    f"IDS '{IDS}', occurrence {occ} is not found.",
                ):
                    raise
                print(f"  get({occ}): {exc}")
            except ImasCoreBackendException as exc:
                if f"Unable to open HDF5 group: {IDS}_{occ}" not in str(exc):
                    raise
                # A group-open failure is not evidence of an absent occurrence.
                print(f"  get({occ}): {type(exc).__name__}: {exc}")
                values[occ] = "unreadable"
        return listed, values


@contextmanager
def seeded(backend):
    with TemporaryDirectory(prefix="imas-probe-") as root:
        uri = f"imas:hdf5?path={root}" if backend == "HDF5" else f"{root}/probe.nc"
        with imas.DBEntry(uri, "x", dd_version=DD) as entry:
            for occ, data in BASE.items():
                entry.put(equilibrium(data), occ)
        initial = readback(uri, 2)
        if initial != (sorted(BASE), BASE):
            raise RuntimeError(f"Inconsistent seed: {initial}")
        yield uri


def report(label, actual, expected, status="VERIFIED"):
    if actual != expected:
        print(f"{label}: INCONSISTENT {pformat(actual)}\n  expected {expected}")
        return False
    print(f"{label}: {status} {pformat(actual)}")
    return True


def reads(uri):
    with imas.DBEntry(uri, "r", dd_version=DD) as entry:
        numbers, names = entry.list_all_occurrences(IDS, "ids_properties/name")
        observed = list(map(int, numbers)), [n.value for n in names]
        results = [
            report("list_all_occurrences", observed, ([0, 2], ["", "second"])),
            report("lazy get while open", trace(entry.get(IDS, 2, lazy=True)), BASE[2]),
        ]
        for label, read, expected in (
            (
                "get_slice CLOSEST",
                lambda: entry.get_slice(IDS, 0.8, CLOSEST_INTERP, 2),
                Trace("second", (1.0,), (202,)),
            ),
            (
                "get_sample",
                lambda: entry.get_sample(IDS, 0.5, 2.5, occurrence=2),
                Trace("second", (1.0, 2.0), (202, -203)),
            ),
        ):
            try:
                ids = read()
            except NotImplementedError as exc:
                print(f"{label}: UNSUPPORTED {exc}")
            else:
                results.append(report(label, trace(ids), expected))
        snapshot = entry.get(IDS, 2)
    results.append(report("eager get after close", trace(snapshot), BASE[2]))
    results.append(report("after reads", readback(uri, 2), (sorted(BASE), BASE)))
    return all(results)


def mutation(uri, label, target, data, expected):
    ids = equilibrium(data) if data is not None else None
    entry = imas.DBEntry(uri, "a", dd_version=DD)
    try:
        with entry:
            if label == "delete_data":
                entry.delete_data(IDS, target)
            elif label == "put_slice":
                entry.put_slice(ids, target)
            else:
                entry.put(ids, target)
    except Exception as error:
        print(f"  {label} raised {type(error).__name__}: {error}")
        refused = isinstance(error, NotImplementedError) or (
            label == "replace"
            and isinstance(error, RuntimeError)
            and "Cannot overwrite existing data" in str(error)
        )
        status = "UNSUPPORTED (unchanged)" if refused else "ERROR (unchanged)"
        unchanged = report(label, readback(uri, target), (sorted(BASE), BASE), status)
        if not refused:
            raise
        return unchanged
    print(f"  {label} returned normally")
    return report(label, readback(uri, target), (sorted(expected), expected))


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This probe accepts no arguments.")
    print(
        f"Python {sys.version.split()[0]}, IMAS-Python {imas.__version__}, "
        f"imas_core {version('imas_core')}, netCDF4 {version('netCDF4')}, DD {DD}"
    )
    extended = Trace("second", TIMES + SLICE.time, BASE[2].ip + SLICE.ip)
    results = []
    for backend in ("HDF5", "NetCDF"):
        print(f"\n{backend}")
        with seeded(backend) as uri:
            results.append(reads(uri))
        for label, target, data, expected in (
            ("append", 3, NEW, {**BASE, 3: NEW}),
            ("replace", 2, REPLACEMENT, {**BASE, 2: REPLACEMENT}),
            ("put_slice", 2, SLICE, {**BASE, 2: extended}),
            ("delete_data", 2, None, {0: BASE[0]}),
        ):
            with seeded(backend) as uri:
                results.append(mutation(uri, label, target, data, expected))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
