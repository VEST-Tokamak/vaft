"""Create local v1 HDF5 attribute controls and check a pair of read-only handles."""

import argparse
import os
import sys
from contextlib import closing
from pathlib import Path

import h5py
import numpy as np

GROUP = "/control_v1"
DATASET = GROUP + "/data"
DATA = np.array([1, 2], dtype=np.int16)
EXPECTED = {
    "/": {"HDF5_BACKEND_VERSION": np.bytes_(b"1.0"), "index": np.int32(1)},
    GROUP: {"index": np.int32(2), "vector": np.array([0.25, -1.5], dtype=np.float32)},
    DATASET: {"index": np.int32(3), "vector": np.array([2.5, 0.5], dtype=np.float32)},
}


def _local(path):
    raw = os.fspath(path)
    path = Path(raw)
    if ":" in raw[len(path.drive) :] or raw.startswith(("//", "\\")):
        raise ValueError(f"expected a local file path, got {raw!r}")
    return path


def create_controls(populated, empty):
    """Create both local controls exclusively. Parent directories must exist."""
    paths = _local(populated), _local(empty)
    if paths[0].resolve() == paths[1].resolve():
        raise ValueError("controls require distinct paths")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"refusing to overwrite {path}")
        if not path.parent.is_dir():
            raise FileNotFoundError(f"missing directory {path.parent}")

    for path in paths:
        with h5py.File(path, "x") as handle:
            handle.create_group(GROUP).create_dataset("data", data=DATA)
            if path == paths[0]:
                for name, attrs in EXPECTED.items():
                    handle[name].attrs.update(attrs)


def _check_attrs(attrs, expected, location, errors):
    keys = set(attrs.keys())
    for key in sorted(expected.keys() - keys):
        errors.append(f"{location} missing attribute {key}")
    for key in sorted(keys - expected.keys()):
        errors.append(f"{location} unexpected attribute {key}")
    for key in sorted(keys & expected.keys()):
        label = f"{location} attribute {key}"
        try:
            value = np.asarray(attrs[key])
        except Exception as exc:
            raise ValueError(f"attribute {key} unreadable: {exc}") from exc
        target = expected[key]
        if value.dtype != target.dtype:
            errors.append(f"{label} dtype {value.dtype}, expected {target.dtype}")
        elif value.shape != target.shape:
            errors.append(f"{label} shape {value.shape}, expected {target.shape}")
        elif not np.array_equal(value, target):
            errors.append(f"{label} value {value!r}, expected {target!r}")
        elif isinstance(attrs, h5py.AttributeManager):
            # Scalar reads can hide the stored string width or byte order.
            with closing(attrs.get_id(key)) as attr_id:
                stored = attr_id.dtype
            if stored != target.dtype:
                errors.append(f"{label} stored dtype {stored}, expected {target.dtype}")


def _child(group, name):
    # Do not follow links out of a local download.
    if isinstance(group, h5py.Group) and not isinstance(
        group.get(name, getlink=True), h5py.HardLink
    ):
        raise TypeError("missing object or non-hard link")
    return group[name]


def check_controls(populated, empty):
    """Raise ValueError on any mismatch. Both handles remain open and unmodified."""
    errors = []
    for case, obj in (("populated", populated), ("empty", empty)):
        for path in ("/", GROUP, DATASET):
            location = f"{case} {path}"
            expected = EXPECTED[path] if case == "populated" else {}
            try:
                if path != "/":
                    obj = _child(obj, path.rsplit("/", 1)[1])
                if path == DATASET:
                    if not hasattr(obj, "shape") or not hasattr(obj, "dtype"):
                        raise ValueError("expected dataset")
                    if obj.shape != DATA.shape or obj.dtype != DATA.dtype:
                        raise ValueError(
                            f"wrong dataset shape/dtype: {obj.shape} {obj.dtype}"
                        )
                elif not callable(getattr(obj, "keys", None)):
                    raise ValueError("expected group")
                _check_attrs(obj.attrs, expected, location, errors)
            except Exception as exc:  # noqa: BLE001 - report client errors and check the other handle
                errors.append(f"{location} cannot inspect: {type(exc).__name__}: {exc}")
                break
    if errors:
        raise ValueError("\n".join(errors))


def check_files(populated, empty):
    """Check two local HDF5 files, including staged hsget outputs."""
    paths = _local(populated), _local(empty)
    with h5py.File(paths[0], "r") as full, h5py.File(paths[1], "r") as blank:
        check_controls(full, blank)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "check"))
    parser.add_argument("populated", help="local populated HDF5 file")
    parser.add_argument("empty", help="local intentionally empty HDF5 file")
    args = parser.parse_args(argv)
    try:
        action = create_controls if args.action == "create" else check_files
        action(args.populated, args.empty)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"{args.action} failed: {exc}", file=sys.stderr)
        return 1
    print(f"v1 {args.action} OK: {args.populated}, {args.empty}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
