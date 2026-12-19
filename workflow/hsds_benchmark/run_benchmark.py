#!/usr/bin/env python3
"""Reproducible, read-only HSDS I/O benchmark for VAFT's access paths.

    python workflow/hsds_benchmark/run_benchmark.py --shots 39915,41524 \\
        --clients 1,2,4 --repeat 3 --output runs/hsds-bench

Each (scenario, shot, clients, cache state, repeat) runs in fresh child
processes -- one per client, started together -- so in-process caches start
cold and peak RSS is per client. Every client is wrapped in
:func:`vaft.database.instrumentation.record_io` (request count, observed bytes,
header latency, hsget/hsload time) and reads the same probe values, whose
digests are compared across scenarios: a fast path that returns different data
is reported as incorrect, not as fast.

Scenarios (all read-only):

* ``lazy_scalar``   -- ``open()``; per-slice scalars (global quantities) and
  per-probe/coil leaves, one selection each: the scalar-heavy traversal.
* ``lazy_large``    -- ``open()``; whole 2-D ``psi`` of every slice and every
  probe field: large-array selections.
* ``prefetch``      -- ``open()`` + ``prefetch`` of the IDS, then the scalar traversal.

Clients are separate processes released together by a barrier (a process pool
would let one fast worker run several clients back to back).
* ``eager_canonical`` / ``eager_h5image`` -- ``load(..., transport=...)``,
  cold (empty cache directory) and warm (same directory, second run).
* ``eager_full``    -- ``load()`` with the default transport.

Writes ``results.jsonl`` (one record per client run) and ``summary.json``
(context + p50/p95 per group). Run against production only with low client
counts; the issue asks for no destructive load tests there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from queue import Empty
from typing import Any, Callable, Sequence

import numpy as np

DEFAULT_SCENARIOS = ("lazy_scalar", "lazy_large", "prefetch", "eager_canonical", "eager_h5image", "eager_full")
EAGER = {"eager_canonical": "canonical", "eager_h5image": "h5image", "eager_full": "auto"}
HISTORY_WORKLOADS = ('acquisition', 'shot_overview', 'equilibrium_global', 'core_profiles')
HISTORY_SCENARIOS = tuple(f'history_{w}_{mode}' for w in HISTORY_WORKLOADS for mode in ('lazy', 'prefetch', 'eager')) + ('history_availability', 'history_native_acquisition_lazy', 'history_native_acquisition_eager', 'history_native_equilibrium_lazy', 'history_native_equilibrium_eager')
SCENARIOS = DEFAULT_SCENARIOS + HISTORY_SCENARIOS
EAGER.update({name: 'canonical' for name in HISTORY_SCENARIOS if name.endswith('_eager')})


def native_equilibrium_probes(ids):
    """Native scalar/array/time/unit probes, preserving shape and dtype in digests."""
    probes = {'equilibrium.time': digest(ids.time.value),
              'ids_properties.homogeneous_time': digest(ids.ids_properties.homogeneous_time.value)}
    def keep(path, node):
        probes[path] = digest(node.value)
        probes[f'units.{path}'] = digest(node.metadata.units)
    for index, state in enumerate(ids.time_slice):
        for name in SCALARS:
            node = state.global_quantities
            for part in name.split('.'):
                node = getattr(node, part)
            keep(f'equilibrium.time_slice.{index}.global_quantities.{name}', node)
        if len(state.profiles_2d):
            keep(f'equilibrium.time_slice.{index}.profiles_2d.0.psi', state.profiles_2d[0].psi)
    return probes


def history_workload(scenario, shot, source, cache_dir):
    """Canonical history task, with the same scope and extraction rules per mode."""
    import pandas as pd
    import vaft.database as database
    from vaft.database import _summary as summary
    from vaft.database import _summary_provenance as provenance
    from vaft.database.history import _fatal
    from vaft.database.lazy_common import discover_hsds_ids
    import h5pyd
    if scenario == 'history_availability':
        return {'available_ids': digest(discover_hsds_ids(h5pyd, source, shot))}
    native = scenario.startswith('history_native_')
    mode = scenario.rsplit('_', 1)[-1]
    workload = scenario.removeprefix('history_native_' if native else 'history_').rsplit('_', 1)[0]
    paths = ['dataset_description'] if workload == 'acquisition' else (['equilibrium'] if native else summary._preset_paths(database.get_summary_preset(workload)))
    representation = 'imas' if native else 'omas'
    ods = None
    handle = None
    try:
        if mode == 'eager':
            ods = database.load(shot, source=source, paths=paths, representation=representation, transport='canonical', cache=cache_dir or 'off')
        else:
            handle = database.open(shot, source=source, paths=paths, representation=representation)
            ods = handle.get('dataset_description' if workload == 'acquisition' else 'equilibrium') if native else handle
            if mode == 'prefetch':
                for name in paths:
                    try:
                        ods.prefetch(name)
                    except (KeyError, FileNotFoundError):
                        pass
        if native and workload == 'equilibrium':
            return native_equilibrium_probes(ods)
        if workload == 'acquisition':
            result = {}
            for path in ('pulse_time_begin', 'data_entry.machine', 'data_entry.pulse', 'data_entry.run', 'data_entry.user', 'ids_properties.homogeneous_time'):
                try:
                    if native:
                        leaf = ods
                        for name in path.split('.'):
                            leaf = getattr(leaf, name)
                        value = leaf.value
                    else:
                        value = ods[f'dataset_description.{path}']
                    result[f'dataset_description.{path}'] = digest(value)
                except (KeyError, AttributeError, ValueError) as exc:
                    if _fatal(exc):
                        raise
                    result[f'dataset_description.{path}'] = digest('MISSING')
            return result
        definition = database.get_summary_preset(workload)
        with provenance.recording() as recorder:
            rows = definition.extractor(ods, shot)
            date = summary._pulse_time_begin(ods)
        table = summary._shot_frame(rows, definition, workload, shot, source, date)
        if table is None:
            return {'summary_rows': digest(0)}
        record = summary._shot_record(recorder, table, definition, date)
        result = {f'summary.{column}': digest(table[column].to_numpy()) for column in table}
        for column in ('column', 'status', 'reason', 'inputs'):
            result[f'provenance.{column}'] = digest(record[column].to_numpy())
        return result
    finally:
        if handle is not None:
            handle.close()


def _reference_key(scenario, shot):
    if scenario.startswith('history_native_'):
        return (shot, 'history_' + scenario.removeprefix('history_native_').rsplit('_', 1)[0])
    if scenario.startswith('history_') and scenario != 'history_availability':
        return (shot, scenario.rsplit('_', 1)[0])
    return (shot, 'legacy')

#: IDS every scenario reads, and the probe values whose digests must agree.
IDS = ("equilibrium", "magnetics", "pf_active")
SCALARS = ("ip", "li_3", "beta_pol", "magnetic_axis.r", "magnetic_axis.z")


def digest(value: Any) -> str:
    array = np.asarray(value)
    payload = array.tobytes() if array.dtype != object else repr(value).encode()
    return hashlib.sha256(f"{array.dtype}|{array.shape}|".encode() + payload).hexdigest()[:16]


def _try(ods: Any, path: str, errors: list[str]) -> Any:
    """The value, or ``None`` when the shot lacks the path; any other failure is recorded."""
    try:
        return ods[path]
    except LookupError:  # absent from this shot: part of the data, not a failure
        return None
    except ValueError as exc:
        # OMAS's own word for an empty leaf ("`path` has no data"): absent too.
        if str(exc).endswith("has no data"):
            return None
        errors.append(f"{path}: ValueError: {exc}"[:200])
        return None
    except Exception as exc:  # a read that failed must not pass as "absent"
        errors.append(f"{path}: {type(exc).__name__}: {exc}"[:200])
        return None


def _count(ods: Any, path: str, errors: list[str]) -> int:
    value = _try(ods, path, errors)
    try:
        return len(value) if value is not None else 0
    except TypeError:
        return 0


#: Paths only the large probe set reads.
LARGE_ONLY = (".profiles_2d.", ".field.data")


def read_probes(ods: Any, *, large: bool, errors: list[str] | None = None) -> dict[str, str]:
    """Read the probe set from an ODS (lazy or eager) and return value digests.

    The large set is a superset of the small one, so every value a lazy
    scalar traversal reads is also read -- and compared -- by the eager runs.
    Reads that fail other than by absence are appended to ``errors``.
    """
    errors = [] if errors is None else errors
    digests: dict[str, str] = {}

    def keep(path: str) -> None:
        value = _try(ods, path, errors)
        if value is not None:
            digests[path] = digest(value)

    keep("equilibrium.time")
    keep("magnetics.ip.0.data")
    for i in range(_count(ods, "equilibrium.time_slice", errors)):
        for name in SCALARS:
            keep(f"equilibrium.time_slice.{i}.global_quantities.{name}")
        if large:
            keep(f"equilibrium.time_slice.{i}.profiles_2d.0.psi")
    for i in range(_count(ods, "pf_active.coil", errors)):
        keep(f"pf_active.coil.{i}.current.data")
    for i in range(_count(ods, "magnetics.b_field_pol_probe", errors)):
        keep(f"magnetics.b_field_pol_probe.{i}.position.r")
        if large:
            keep(f"magnetics.b_field_pol_probe.{i}.field.data")
    return digests


def _peak_rss_mb() -> float:
    """Peak resident memory of this process in MB.

    ``resource`` is POSIX-only (macOS reports bytes, Linux kB); Windows has the
    peak working set from ``GetProcessMemoryInfo`` instead.
    """
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # Declared, or ctypes truncates the 64-bit pseudo-handle to a C int and
        # the query fails (Package CI run 38159036002 read NaN).
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return float("nan")
        return counters.PeakWorkingSetSize / (1024 * 1024)
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def run_scenario(scenario: str, shot: int, source: str, cache_dir: str | None) -> dict[str, Any]:
    """One client: run ``scenario`` and return wall time, I/O summary, peak RSS and probe digests."""
    import vaft.database as database
    from vaft.database.instrumentation import record_io

    if scenario in HISTORY_SCENARIOS:
        # Match the original benchmark contract: workload-module imports happen
        # before timing, in every fresh client process.
        import pandas  # noqa: F401
        import vaft.database._summary  # noqa: F401
        import vaft.database._summary_provenance  # noqa: F401
        import vaft.database.history  # noqa: F401
    started = time.perf_counter()
    error = None
    digests: dict[str, str] = {}
    probe_errors: list[str] = []
    run_id = os.environ.get("VAFT_BENCHMARK_RUN_ID") or uuid.uuid4().hex[:12]
    cache_before = sum(p.stat().st_size for p in Path(cache_dir).rglob('*') if p.is_file()) if cache_dir and Path(cache_dir).exists() else 0
    ods = None
    with record_io(run_id=run_id) as recorder:
        try:
            if scenario in HISTORY_SCENARIOS:
                digests = history_workload(scenario, shot, source, cache_dir)
            elif scenario in EAGER:
                ods = database.load(shot, source, cache=cache_dir or "off", transport=EAGER[scenario])
                digests = read_probes(ods, large=True, errors=probe_errors)
            else:
                ods = database.open(shot, source=source)
                if scenario == "prefetch":
                    for ids in IDS:
                        try:
                            ods.prefetch(ids)
                        except (KeyError, FileNotFoundError):  # absent IDS only; auth/transport remain failures
                            pass
                digests = read_probes(ods, large=scenario == "lazy_large", errors=probe_errors)
        except Exception as exc:  # a failed client is a result, recorded with the rest
            error = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            close = getattr(ods, 'close', None)
            if close is not None:
                close()
    cache_after = sum(p.stat().st_size for p in Path(cache_dir).rglob('*') if p.is_file()) if cache_dir and Path(cache_dir).exists() else 0
    return {"wall_s": time.perf_counter() - started, "io": recorder.summary(), "peak_rss_mb": _peak_rss_mb(),
            "digests": digests, "probe_errors": probe_errors, "error": error, "pid": os.getpid(),
            "cache_growth_bytes": cache_after-cache_before, "retries": None}


def _client(args: tuple, barrier: Any, queue: Any, index: int) -> None:
    """One client process: wait for the others, run, and put ``(index, result)`` on ``queue``."""
    scenario, shot, source, cache_dir, run_id = args
    os.environ["VAFT_BENCHMARK_RUN_ID"] = run_id
    try:
        barrier.wait(timeout=600)
        result = run_scenario(scenario, shot, source, cache_dir)
    except Exception as exc:  # report, never hang the parent
        result = {"wall_s": 0.0, "io": {}, "peak_rss_mb": 0.0, "digests": {}, "probe_errors": [],
                  "error": f"client: {type(exc).__name__}: {exc}"[:300], "pid": os.getpid()}
    queue.put((index, result))


def run_group(scenario: str, shot: int, source: str, clients: int, cache_state: str, cache_root: Path,
              run_id: str, target: Callable[..., None] | None = None) -> list[dict[str, Any]]:
    """``clients`` child processes, one per client, released together by a barrier.

    A pool would let one fast worker take several queued jobs -- clients would
    then share a process, its caches and its HTTP session, and run one after
    another. Each client gets its own process and cache directory instead.
    """
    dirs = []
    for index in range(clients):
        d = cache_root / f"{scenario}-{shot}-c{clients}-{index}"
        if cache_state == "cold" and d.exists():
            shutil.rmtree(d)
        dirs.append(str(d) if scenario in EAGER else None)
    context = multiprocessing.get_context("spawn")
    barrier, queue = context.Barrier(clients), context.Queue()
    processes = [context.Process(target=target or _client, args=((scenario, shot, source, dirs[i], run_id), barrier, queue, i))
                 for i in range(clients)]
    for process in processes:
        process.start()
    results: dict[int, dict[str, Any]] = {}
    while len(results) < clients:
        try:
            index, result = queue.get(timeout=5)
            results[index] = result
        except Empty:
            if not any(process.is_alive() for process in processes) and queue.empty():
                break  # a client died without reporting (import failure, OOM kill): do not wait forever
    for process in processes:
        process.join()
    ordered = [results.get(i) or {"wall_s": 0.0, "io": {}, "peak_rss_mb": 0.0, "digests": {}, "probe_errors": [],
                                  "error": f"client exited with code {processes[i].exitcode} without a result",
                                  "pid": processes[i].pid}
               for i in range(clients)]
    if len({r["pid"] for r in ordered}) != clients:  # never report shared-process timings as N clients
        for r in ordered:
            r["error"] = r["error"] or "clients did not run in distinct processes"
    return ordered


def _git(path: Path, *args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def context_record(source: str, shots: Sequence[int], run_id: str) -> dict[str, Any]:
    """Who, what and against which server: enough to reproduce and to correlate server logs."""
    import h5pyd
    import omas

    import vaft

    root = Path(vaft.__file__).resolve().parents[1]
    server: dict[str, Any] = {}
    try:
        info = h5pyd.getServerInfo()
        server = {k: info.get(k) for k in ("hsds_version", "node_count", "state", "endpoint", "name", "about")}
    except Exception as exc:
        server = {"error": repr(exc)[:200]}
    identity: dict[str, Any] = {}
    for shot in shots:
        for ids in IDS:
            try:
                with h5pyd.File(f"/{source}/{shot}/{ids}.h5", "r") as handle:
                    identity[f"{shot}/{ids}"] = {"modified": handle.modified}
            except Exception:
                identity[f"{shot}/{ids}"] = None
    return {
        "run_id": run_id, "source": source, "shots": list(shots), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vaft_version": getattr(vaft, "__version__", None), "vaft_commit": _git(root, "rev-parse", "HEAD"),
        "vaft_dirty": bool(_git(root, "status", "--porcelain")), "h5pyd_version": h5pyd.__version__,
        "omas_version": omas.__version__, "python": platform.python_version(), "host": platform.node(),
        "server": server, "domains": identity,
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_code_tree": __import__('vaft.database.history', fromlist=['_code_identity'])._code_identity(),
        "source_bundle": json.loads((root / 'source-manifest.json').read_text()) if (root / 'source-manifest.json').exists() else None,
    }


def summarise(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """p50/p95 wall time and I/O per (scenario, shot, clients, cache_state), plus correctness.

    Correctness is judged against eager canonical for the same shot: values that
    differ (``mismatched_paths``), values the run should have read but did not
    (``missing_paths``), reads that failed (``probe_errors``), and whether a
    reference existed at all (``reference_available``). Canonical runs that
    disagree with each other are reported too.
    """
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        groups.setdefault((r["scenario"], r["shot"], r["clients"], r["cache_state"]), []).append(r)
    reference: dict[int, dict[str, str]] = {}
    disagreement: dict[int, set[str]] = {}
    for r in records:
        if (r["scenario"] == "eager_canonical" or (r["scenario"].startswith("history_") and r["scenario"].endswith("_eager"))) and not r["error"]:
            ref = reference.setdefault(_reference_key(r["scenario"], r["shot"]), {})
            for path, value in r["digests"].items():
                if path in ref and ref[path] != value:
                    disagreement.setdefault(_reference_key(r["scenario"], r["shot"]), set()).add(path)
                ref.setdefault(path, value)
    rows = []
    for (scenario, shot, clients, cache_state), rs in sorted(groups.items()):
        ok = [r for r in rs if not r["error"]]
        wall = np.asarray([r["wall_s"] for r in ok], dtype=float)
        ref = reference.get(_reference_key(scenario, shot), {})
        expected = {p for p in ref if scenario in EAGER or scenario == "lazy_large"
                    or not any(marker in p for marker in LARGE_ONLY)}
        mismatched = sorted({p for r in ok for p, d in r["digests"].items() if p in ref and ref[p] != d})
        missing = sorted({p for r in ok for p in expected if p not in r["digests"]})
        compared = sum(1 for r in ok for p in r["digests"] if p in ref)
        rows.append({
            "scenario": scenario, "shot": shot, "clients": clients, "cache_state": cache_state, "runs": len(rs),
            "errors": len(rs) - len(ok),
            "wall_p50_s": float(np.percentile(wall, 50)) if wall.size else None,
            "wall_p95_s": float(np.percentile(wall, 95)) if wall.size else None,
            "requests_median": float(np.median([r["io"]["request_count"] for r in ok])) if ok else None,
            "response_bytes_observed_median": float(np.median([r["io"]["response_bytes_observed"] for r in ok])) if ok else None,
            "subprocess_seconds_median": float(np.median([r["io"]["subprocess_seconds"] for r in ok])) if ok else None,
            "peak_rss_mb_max": max((r["peak_rss_mb"] for r in ok), default=None),
            "probe_values": len(ok[0]["digests"]) if ok else 0,
            "shots_per_s": len(ok)/sum(r["wall_s"] for r in ok) if ok and sum(r["wall_s"] for r in ok) else None,
            "cache_growth_bytes_max": max((r.get("cache_growth_bytes", 0) for r in ok), default=None),
            "reference_available": bool(ref),
            "compared_to_eager_canonical": compared, "mismatched_paths": mismatched, "missing_paths": missing,
            "probe_errors": sum(len(r.get("probe_errors", [])) for r in rs),
            "canonical_disagreement": sorted(disagreement.get(_reference_key(scenario, shot), set())) if scenario == "eager_canonical" or scenario.endswith("_eager") else [],
        })
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shots", default="39915", help="comma-separated shots")
    parser.add_argument("--source", default="main")
    parser.add_argument("--scenarios", default=",".join(DEFAULT_SCENARIOS))
    parser.add_argument("--clients", default="1", help="comma-separated client counts, e.g. 1,2,4,8")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--guard-local-writers", action="store_true", help="on the production HSDS host, stop if hsload/Snakemake is running")
    args = parser.parse_args(argv)

    shots = [int(s) for s in args.shots.split(",") if s.strip()]
    scenarios = [s for s in args.scenarios.split(",") if s.strip()]
    unknown = sorted(set(scenarios) - set(SCENARIOS))
    if unknown:
        parser.error(f"unknown scenarios {unknown}; choose from {SCENARIOS}")
    clients = [int(c) for c in args.clients.split(",") if c.strip()]
    if args.guard_local_writers and any(c > 4 for c in clients):
        parser.error('production client counts must be <= 4')
    def guard():
        if args.guard_local_writers:
            state = subprocess.run(['pgrep', '-f', r'(^|/)(hsload|snakemake)( |$)'], capture_output=True)
            if state.returncode != 1:
                raise RuntimeError('production writer active or writer state unknown; stop benchmark')
    guard()
    run_id = args.run_id or time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    args.output.mkdir(parents=True, exist_ok=True)
    context = context_record(args.source, shots, run_id)
    context['settings'] = {'scenarios': scenarios, 'clients': clients, 'repeat': args.repeat,
                           'prefetch_workers': os.environ.get('VAFT_HSDS_PREFETCH_WORKERS', 'default'),
                           'guard_local_writers': args.guard_local_writers,
                           'cache_scope': 'local materialization cache; server cache uncontrolled'}
    records: list[dict[str, Any]] = []
    results_path = args.output / "results.jsonl"
    with tempfile.TemporaryDirectory(prefix="vaft-hsds-bench-") as tmp, results_path.open("w", encoding="utf-8") as out:
        cache_root = Path(tmp)
        for shot in shots:
            for scenario in scenarios:
                states = ("cold", "warm") if scenario in EAGER else ("cold",)
                for n in clients:
                    for repeat in range(args.repeat):
                        for state in states:
                            guard()
                            for index, result in enumerate(run_group(scenario, shot, args.source, n, state, cache_root, run_id)):
                                record = {"run_id": run_id, "scenario": scenario, "shot": shot, "clients": n,
                                          "client_index": index, "repeat": repeat, "cache_state": state, **result}
                                records.append(record)
                                out.write(json.dumps(record) + "\n")
                                out.flush()
                            print(f"{scenario} shot={shot} clients={n} repeat={repeat} {state}: "
                                  f"{[round(r['wall_s'], 2) for r in records[-n:]]} s", flush=True)
    context["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary = {"context": context, "groups": summarise(records),
               "notes": ["requests and header latency are observed in-process; hsget/hsload traffic is timed per subprocess",
                         "response bytes are Content-Length values where the server sent one",
                         "correctness: probe digests compared with eager canonical for the same shot"]}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"{len(records)} client runs -> {results_path}; summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
