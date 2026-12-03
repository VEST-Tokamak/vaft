"""MCP tools that plan, submit, follow and compare VAFT workflow runs (#2568).

These are the state-changing tools, registered only when the server's user opts
in (``VAFT_MCP_EXECUTION=1`` with ``VAFT_EXECUTION_DIR`` set). They add no
execution engine of their own: a run is one Snakemake invocation of a
*registered* workflow, launched through a :mod:`vaft.code.execution` backend
(``local``, ``slurm`` or ``remote``), so the backends' resource accounting and
the execution policy (:mod:`vaft.code.policy`: limits, approvals, audit log)
apply exactly as they do to a script. Nothing here runs a caller-supplied
command.

The boundary, and what holds it:

* **Registered workflows, registered keys.** A caller names a workflow from
  :data:`WORKFLOWS` and may set only that workflow's ``run_keys`` in the run
  configuration. The rest -- executables, data sources, table directories --
  stays the server's (the workflow's ``config.yaml`` and environment). No
  caller string may carry ``$``: the workflow expands environment references in
  its configuration, which would otherwise reach paths and programs.
* **Plan, then submit by digest.** :func:`plan_workflow` validates the
  configuration, previews the policy's decision, optionally dry-runs
  Snakemake, and returns a plan id with a digest of everything the run will
  do; :func:`submit_workflow` runs that plan only when given the same digest
  back. The digest is a confirmation that the caller saw what runs, not a
  secret. At submit the stored plan, its configuration file and the
  workflow's code version are checked again, and a plan launches once:
  :func:`resume_workflow` re-runs an *ended* execution's plan, once per
  execution.
* **Approval belongs to the plan.** The approval id a cluster may require is
  chosen at plan time (``approval=`` or the server's
  ``VAFT_EXECUTION_APPROVAL``), shown in the policy preview and covered by the
  digest; the backend's policy gate makes the decision, as for a script.
* **Paths stay inside the roots.** ``base_dir`` and every path the result
  tools read must resolve -- after ``..`` and symlinks -- inside
  ``VAFT_EXECUTION_DIR`` or a directory listed in ``VAFT_EXECUTION_ROOTS``
  (``os.pathsep``-separated); the run is given the resolved path.
* **Cancel only what this server started.** :func:`cancel_execution` acts on
  the in-process handle of a submission made by this server process; it never
  takes a scheduler job id.

Every plan and execution is recorded in ``<VAFT_EXECUTION_DIR>/executions.sqlite``:
plan, configuration digest, code version, backend, requester, approval and job id.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._tools import ToolInputError, _finish

__all__ = ["EXECUTION_ENV", "EXECUTION_TOOLS", "WORKFLOWS", "execution_enabled"]

EXECUTION_ENV = "VAFT_MCP_EXECUTION"
DIR_ENV = "VAFT_EXECUTION_DIR"
ROOTS_ENV = "VAFT_EXECUTION_ROOTS"
WORKFLOW_ROOT_ENV = "VAFT_WORKFLOW_ROOT"
APPROVAL_ENV = "VAFT_EXECUTION_APPROVAL"
MAX_LOG_LINES = 400
MAX_SHOTS = 2000
MAX_CORES = 512
DRY_RUN_TIMEOUT_S = 300
_ID = re.compile(r"^[0-9a-f]{32}$")
#: Characters a run path may hold: the workflow interpolates paths into shell commands unquoted.
_SAFE_PATH = re.compile(r"^[A-Za-z0-9_./+=,@-]+$")
#: Most lane directories one benchmark report reads.
MAX_LANES = 32
_APPROVAL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
#: Execution states after which nothing more happens.
_ENDED = ("completed", "failed", "cancelled")


def execution_enabled(environ: dict | None = None) -> bool:
    """Whether the server's user opted in to the execution tools (both variables set)."""
    env = os.environ if environ is None else environ
    return env.get(EXECUTION_ENV, "").strip().lower() in ("1", "true", "yes") and bool(env.get(DIR_ENV, "").strip())


@dataclass(frozen=True)
class Workflow:
    """A workflow the execution tools may run: one Snakefile and the run keys a caller may set."""

    name: str
    directory: str  # relative to the workflow root
    description: str
    #: Top-level configuration keys a caller may set; everything else is the server's.
    run_keys: frozenset


WORKFLOWS = {
    "pipeline1": Workflow(
        name="pipeline1",
        directory="workflow/automatic_pipeline_1_routine_data_processing",
        description=(
            "Routine VEST processing per shot: raw dump, diagnostics, eddy, EFIT, CHEASE, linear MHD, "
            "ideal GPEC. `stages` narrows it (e.g. [raw, diagnostics, eddy, efit]); `validation_plots: false` "
            "leaves the PNGs for a later run; `resource_profile` books memory per rule; "
            "`equilibrium_family`/`refinement` name the lineage the run files its products under."
        ),
        run_keys=frozenset({
            "base_dir", "shots", "stages", "validation_plots", "resource_profile",
            "equilibrium_family", "refinement",
        }),
    ),
}

#: In-process handles of the executions this server process submitted.
_HANDLES: dict[str, Any] = {}
_LOCK = threading.Lock()


# -- storage -------------------------------------------------------------------

def _home() -> Path:
    configured = os.environ.get(DIR_ENV, "").strip()
    if not configured:
        raise ToolInputError(f"{DIR_ENV} is not set: the execution tools need a directory to keep their records in")
    home = Path(configured).expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    return home


def _db() -> sqlite3.Connection:
    connection = sqlite3.connect(_home() / "executions.sqlite", timeout=30)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS plans (plan_id TEXT PRIMARY KEY, digest TEXT, body TEXT, created REAL, "
        "submitted TEXT)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS executions (execution_id TEXT PRIMARY KEY, plan_id TEXT, parent TEXT, "
        "backend TEXT, job_id TEXT, requester TEXT, approval TEXT, status TEXT, created REAL, updated REAL, "
        "result TEXT, resumed_by TEXT)"
    )
    return connection


def _query(sql: str, parameters: tuple = ()) -> list[dict[str, Any]]:
    connection = _db()
    try:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(sql, parameters)]
    finally:
        connection.close()


def _write(sql: str, parameters: tuple = ()) -> int:
    """Run one statement in its own transaction; the number of rows it changed."""
    connection = _db()
    try:
        with connection:
            return connection.execute(sql, parameters).rowcount
    finally:
        connection.close()


def _roots() -> list[Path]:
    roots = [_home()]
    for entry in os.environ.get(ROOTS_ENV, "").split(os.pathsep):
        if entry.strip():
            roots.append(Path(entry.strip()).expanduser().resolve())
    return roots


def _inside_roots(path: Any, what: str) -> Path:
    """``path`` resolved (``..`` and symlinks followed), refused unless it lies inside a root.

    A relative path is taken relative to ``VAFT_EXECUTION_DIR``. Callers use the
    returned path, never the string they were given, so a link swapped after
    the check cannot redirect the run to the original spelling.
    """
    text = str(path)
    if not text.strip() or "$" in text or "\0" in text:
        raise ToolInputError(f"{what} must be a plain path (no '$' references), got {text!r}")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = _home() / candidate
    resolved = candidate.resolve()
    if not _SAFE_PATH.match(resolved.as_posix()):
        raise ToolInputError(
            f"{what} may hold only letters, digits and _ . / + = , @ - (the workflow passes paths to a shell), "
            f"got {text!r}"
        )
    for root in _roots():
        if resolved == root or root in resolved.parents:
            return resolved
    raise ToolInputError(f"{what} must lie inside {DIR_ENV} or a directory listed in {ROOTS_ENV}")


def _check_id(value: Any, what: str) -> str:
    text = str(value)
    if not _ID.match(text):
        raise ToolInputError(f"{what} must be a 32-character hex id, got {text!r}")
    return text


def _workflow_root() -> Path:
    configured = os.environ.get(WORKFLOW_ROOT_ENV, "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2]  # a checkout: <repo>/vaft/mcp/_execution.py


def _workflow(name: str) -> tuple[Workflow, Path]:
    if name not in WORKFLOWS:
        raise ToolInputError(f"unknown workflow {name!r}; list_workflows names the registered ones")
    spec = WORKFLOWS[name]
    directory = _workflow_root() / spec.directory
    if not (directory / "Snakefile").is_file():
        raise ToolInputError(f"workflow {name!r} is not installed here (set {WORKFLOW_ROOT_ENV} to a VAFT checkout)")
    return spec, directory


def _paths_module(directory: Path):
    from vaft.database.worker.status import load_pipeline_paths_module

    return load_pipeline_paths_module(directory)


def _code_version(directory: Path) -> str:
    """The checkout's commit, with ``+dirty:<hash>`` of its tracked local changes.

    Outside a git checkout it is the installed VAFT version, which does not see
    edits; the plan is then only as fixed as the installation.
    """
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True,
                                  timeout=10, check=False).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    sha = git("rev-parse", "HEAD")
    if sha:
        # Tracked files of the whole checkout: the run imports vaft/ as well as the
        # workflow. Untracked files are left out (plan records may live in the tree).
        top = git("rev-parse", "--show-toplevel")
        dirty = git("-C", top, "status", "--porcelain", "--untracked-files=no") + git("-C", top, "diff", "HEAD")
        return sha + ("+dirty:" + hashlib.sha256(dirty.encode()).hexdigest()[:12] if dirty else "")
    from vaft import __version__

    return f"vaft {__version__}"


def _requester() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return os.environ.get("USER", "")


def _digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- discovery and planning ------------------------------------------------------

def list_workflows() -> dict[str, Any]:
    """The workflows the execution tools may run, and whether each is installed here."""
    rows = []
    for spec in WORKFLOWS.values():
        installed = (_workflow_root() / spec.directory / "Snakefile").is_file()
        rows.append({"name": spec.name, "installed": installed, "description": spec.description,
                     "run_keys": sorted(spec.run_keys)})
    return _finish({"items": rows})


def describe_workflow(name: str) -> dict[str, Any]:
    """A workflow's stages, the configuration keys a run may set, and its code version."""
    spec, directory = _workflow(name)
    module = _paths_module(directory)
    return _finish({
        "name": spec.name, "description": spec.description,
        "stages": list(getattr(module, "SHOT_STAGES", ())),
        "run_keys": sorted(spec.run_keys),
        "required_run_keys": list(getattr(module, "RUN_CONFIG_REQUIRED_KEYS", ("base_dir", "shots"))),
        "code_version": _code_version(directory),
    })


def inspect_execution_capabilities() -> dict[str, Any]:
    """Which backends exist, which execution policy applies, and the directories runs may use."""
    from vaft.code.execution import BACKEND_NAMES
    from vaft.code.policy import load_policy

    policy = load_policy()
    clusters = {}
    approvals: list[str] = []
    if policy is not None:
        for name, rules in policy.clusters.items():
            clusters[name] = {"requires_approval": rules.requires_approval, "max_cpus": rules.max_cpus,
                              "max_mem_mb": rules.max_mem_mb, "max_concurrent": rules.max_concurrent,
                              "partitions": list(rules.partitions), "hosts": list(rules.hosts)}
        if policy.approvals_dir is not None and policy.approvals_dir.is_dir():
            approvals = sorted(p.stem for p in policy.approvals_dir.glob("*.json"))
    return _finish({
        "backends": list(BACKEND_NAMES),
        "policy": None if policy is None else {"source": str(policy.source), "clusters": clusters,
                                                "approvals": approvals},
        "roots": [str(root) for root in _roots()],
        "note": "Submissions go through the backend's policy gate; without a policy file they are unchecked.",
    })


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _server_layout(directory: Path) -> str:
    """The layout the server's ``config.yaml`` sets (``layout`` is not a run key)."""
    import yaml

    try:
        defaults = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8")) or {}
    except OSError:
        defaults = {}
    return str(defaults.get("layout", "filedb"))


def _rule_names(directory: Path) -> frozenset:
    text = (directory / "Snakefile").read_text(encoding="utf-8")
    return frozenset(re.findall(r"^(?:rule|checkpoint)\s+(\w+)\s*:", text, flags=re.MULTILINE))


def _config_problems(spec: Workflow, directory: Path, config: Any) -> list[str]:
    if not isinstance(config, dict):
        return ["config must be a mapping"]
    module = _paths_module(directory)
    problems = []
    for key in getattr(module, "RUN_CONFIG_REQUIRED_KEYS", ("base_dir", "shots")):
        if key not in config:
            problems.append(f"missing required key {key!r}")
    unknown = sorted(set(map(str, config)) - spec.run_keys)
    if unknown:
        problems.append(f"keys {unknown} are not run keys of {spec.name!r} (allowed: {sorted(spec.run_keys)}); "
                        "the rest of the configuration is the server's")
    if any("$" in text for text in _strings(config)):
        problems.append("configuration strings may not contain '$' (the workflow expands environment references)")
    from vaft.database.filedb import EquilibriumFamily, Refinement

    layout = _server_layout(directory)
    checks = [
        ("stages", lambda: module.stage_scope(config.get("stages"))),
        ("validation_plots", lambda: getattr(module, "validation_plots_enabled", lambda c, l: True)(
            config, layout)),
        ("resource_profile", lambda: getattr(module, "resource_profile_args", lambda c: [])(config)),
        ("equilibrium_family", lambda: EquilibriumFamily(config["equilibrium_family"])
            if "equilibrium_family" in config else None),
        ("refinement", lambda: Refinement(config["refinement"]) if "refinement" in config else None),
    ]
    for key, check in checks:
        try:
            check()
        except (ValueError, TypeError) as error:
            problems.append(f"{key}: {error}")
    profile = config.get("resource_profile")
    if isinstance(profile, dict):
        rules = _rule_names(directory)
        unknown_rules = sorted(str(rule) for rule in profile if rule not in rules)
        if unknown_rules:
            problems.append(f"resource_profile names rules the workflow does not have: {unknown_rules}")
    shots = config.get("shots", [])
    if not isinstance(shots, list) or not shots or not all(
            isinstance(shot, int) and not isinstance(shot, bool) and shot > 0 for shot in shots):
        problems.append("shots must be a non-empty list of positive integers")
    elif len(shots) > MAX_SHOTS:
        problems.append(f"{len(shots)} shots; one run takes at most {MAX_SHOTS} (split the campaign into lanes)")
    if "base_dir" in config:
        try:
            _inside_roots(config["base_dir"], "base_dir")
        except ToolInputError as error:
            problems.append(str(error))
    return problems


def validate_workflow_config(workflow: str, config: dict) -> dict[str, Any]:
    """Check a run configuration the way the workflow and the server will: keys, stages, plots, resources, paths."""
    spec, directory = _workflow(workflow)
    problems = _config_problems(spec, directory, config)
    return _finish({"valid": not problems, "problems": problems})


def _approval_id(approval: str | None) -> str | None:
    chosen = approval if approval else (os.environ.get(APPROVAL_ENV, "").strip() or None)
    if chosen is not None and not _APPROVAL_ID.match(str(chosen)):
        raise ToolInputError(f"approval must be an approval id (letters, digits, '_', '.', '-'), got {chosen!r}")
    return chosen


def plan_workflow(
    workflow: str,
    config: dict,
    backend: str = "local",
    cores: int = 4,
    memory_mb: int | None = None,
    timeout_s: float | None = None,
    approval: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Plan one run: the exact command, resources, approval and policy verdict, with a digest to submit by.

    Nothing is launched (``dry_run=true`` asks Snakemake what it would do,
    which reads the inputs but writes nothing but its own metadata in the
    plan's directory). ``approval`` names a recorded approval for a cluster
    that requires one (default: the server's ``VAFT_EXECUTION_APPROVAL``); it
    is part of the plan. Pass the returned ``plan_id`` and ``digest`` to
    ``submit_workflow``.
    """
    from vaft.code.execution import BACKEND_NAMES
    from vaft.code.policy import load_policy

    spec, directory = _workflow(workflow)
    if backend not in BACKEND_NAMES:
        raise ToolInputError(f"backend must be one of {list(BACKEND_NAMES)}, got {backend!r}")
    try:
        cores = int(cores)
        memory_mb = None if memory_mb is None else int(memory_mb)
        timeout_s = None if timeout_s is None else float(timeout_s)
    except (TypeError, ValueError) as error:
        raise ToolInputError(f"cores, memory_mb and timeout_s must be numbers ({error})") from None
    if not 1 <= cores <= MAX_CORES:
        raise ToolInputError(f"cores must be between 1 and {MAX_CORES}")
    if memory_mb is not None and memory_mb < 1024:
        raise ToolInputError("memory_mb must be at least 1024 (or omitted)")
    if timeout_s is not None and not timeout_s > 0:
        raise ToolInputError("timeout_s must be positive (or omitted)")
    approval_id = _approval_id(approval)
    problems = _config_problems(spec, directory, config)
    if problems:
        raise ToolInputError("invalid config: " + "; ".join(problems))
    module = _paths_module(directory)
    # The run gets the resolved base_dir, not the caller's spelling of it.
    run_config = {**config, "base_dir": str(_inside_roots(config["base_dir"], "base_dir")), "conda": None}
    plan_id = uuid.uuid4().hex
    plan_dir = _home() / "plans" / plan_id
    workdir = plan_dir / "work"  # Snakemake's --directory: its metadata, shared by a resume
    workdir.mkdir(parents=True)
    import yaml

    configfile = plan_dir / "config.yaml"
    configfile.write_text(yaml.safe_dump(run_config, sort_keys=True), encoding="utf-8")
    command = [
        sys.executable, "-m", "snakemake", "--snakefile", str(directory / "Snakefile"),
        "--directory", str(workdir), "--configfile", str(configfile), "--cores", str(cores),
        "--scheduler", "greedy", "--keep-going", "--rerun-incomplete",
        *getattr(module, "resource_profile_args", lambda c: [])(run_config),
    ]
    if memory_mb is not None:
        # Leave Snakemake's own process and the shell 2 GiB of the booking.
        command += ["--resources", f"mem_mb={max(memory_mb - 2048, 1024)}"]
    body = {
        "workflow": spec.name, "backend": backend, "cores": cores, "memory_mb": memory_mb,
        "timeout_s": timeout_s, "approval": approval_id, "command": command, "config": run_config,
        "config_sha256": _file_digest(configfile), "code_version": _code_version(directory),
        "shots": len(config["shots"]), "workdir": str(workdir),
    }
    digest = _digest(body)
    preview = None
    policy = load_policy()
    if policy is not None and backend in ("slurm", "remote"):
        target = _backend(backend, approval_id)
        cluster = getattr(target, "cluster", None) or getattr(getattr(target, "host", None), "name", None) or backend
        decision = policy.check(cluster=str(cluster), cpus=cores, mem_mb=memory_mb,
                                partition=getattr(target, "partition", None) or None,
                                approval_id=approval_id or "")
        preview = {"cluster": decision.cluster, "allowed": decision.allowed, "reasons": list(decision.reasons),
                   "limits": dict(decision.limits)}
    dry = None
    if dry_run:
        try:
            done = subprocess.run([*command, "-n"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                  timeout=DRY_RUN_TIMEOUT_S, check=False, cwd=str(workdir))
            dry = {"returncode": done.returncode, "output": (done.stdout + done.stderr).splitlines()[-60:]}
        except subprocess.TimeoutExpired:
            dry = {"returncode": None, "output": [f"dry run stopped after {DRY_RUN_TIMEOUT_S} s"]}
    (plan_dir / "plan.json").write_text(json.dumps({**body, "digest": digest}, indent=1, default=str),
                                        encoding="utf-8")
    _write("INSERT INTO plans (plan_id, digest, body, created) VALUES (?, ?, ?, ?)",
           (plan_id, digest, json.dumps(body, sort_keys=True, default=str), time.time()))
    return _finish({"plan_id": plan_id, "digest": digest, "command": command, "backend": backend,
                    "resources": {"cores": cores, "memory_mb": memory_mb, "timeout_s": timeout_s},
                    "approval": approval_id, "policy_preview": preview, "dry_run": dry,
                    "next": "submit_workflow(plan_id, confirm_digest=digest) launches exactly this, once"})


# -- execution ----------------------------------------------------------------

def _backend(name: str, approval: str | None):
    from vaft.code.execution import LocalBackend

    if name == "local":
        return LocalBackend()
    if name == "slurm":
        from vaft.code.slurm import SlurmBackend

        backend = SlurmBackend.from_environment()
        backend.mode = "batch"  # step mode runs srun to completion inside submit
        backend.approval = approval
        return backend
    from vaft.code.remote import RemoteSlurmBackend

    backend = RemoteSlurmBackend.from_environment()
    backend.approval = approval
    return backend


def _verified_plan(plan_id: str, confirm_digest: str) -> dict[str, Any]:
    """The stored plan, refused unless the digest, its config file and the code version still match."""
    rows = _query("SELECT digest, body, submitted FROM plans WHERE plan_id = ?", (plan_id,))
    if not rows:
        raise ToolInputError(f"no plan {plan_id!r}; plan_workflow makes one")
    digest, body = rows[0]["digest"], json.loads(rows[0]["body"])
    if str(confirm_digest) != digest:
        raise ToolInputError("confirm_digest does not match the plan; re-read the plan before submitting")
    if _digest(body) != digest:
        raise ToolInputError("the stored plan no longer matches its digest; plan the run again")
    configfile = _home() / "plans" / plan_id / "config.yaml"
    try:
        same_config = _file_digest(configfile) == body["config_sha256"]
    except OSError:
        same_config = False
    if not same_config:
        raise ToolInputError("the plan's configuration file changed since it was planned; plan the run again")
    _, directory = _workflow(body["workflow"])
    if _code_version(directory) != body["code_version"]:
        raise ToolInputError("the workflow's code changed since the plan was made; plan the run again")
    return {**body, "submitted": rows[0]["submitted"]}


class _NotLaunched(Exception):
    """Wraps what the backend raised before anything was launched."""

    def __init__(self, error: BaseException) -> None:
        super().__init__(str(error))
        self.error = error


def _launch(plan_id: str, body: dict[str, Any], parent: str | None) -> dict[str, Any]:
    from vaft.code.execution import ExecutionRequest, ResourceRequest, submit_request

    execution_id = uuid.uuid4().hex
    run_dir = _home() / "executions" / execution_id
    run_dir.mkdir(parents=True)
    request = ExecutionRequest(
        # stdin="" keeps the run off the server's stdin, which is the JSON-RPC stream.
        command=tuple(body["command"]), workdir=Path(body["workdir"]), timeout=body.get("timeout_s"), stdin="",
        log_path=run_dir / "snakemake.log", label=f"mcp-{execution_id[:8]}",
        resources=ResourceRequest(threads_per_task=body["cores"], memory_mb=body.get("memory_mb")),
    )
    try:
        handle = submit_request(_backend(body["backend"], body.get("approval")), request)
    except BaseException as error:
        raise _NotLaunched(error) from error
    job_id = getattr(handle, "job_id", None)
    with _LOCK:
        _HANDLES[execution_id] = handle
    now = time.time()
    # From here the run exists: a failure to record it keeps the plan's claim.
    _write("INSERT INTO executions (execution_id, plan_id, parent, backend, job_id, requester, approval, status, "
           "created, updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
           (execution_id, plan_id, parent, body["backend"], job_id, _requester(), body.get("approval"),
            "submitted", now, now))
    return _finish({"execution_id": execution_id, "plan_id": plan_id, "job_id": job_id, "backend": body["backend"],
                    "log": str(request.log_path)})


def submit_workflow(plan_id: str, confirm_digest: str) -> dict[str, Any]:
    """Launch a planned run, once; refused unless ``confirm_digest`` is the plan's digest.

    The backend's execution policy decides before anything reaches a scheduler:
    a cluster that requires an approval refuses a plan made without one. A
    refused submission leaves the plan unused.
    """
    plan_id = _check_id(plan_id, "plan_id")
    body = _verified_plan(plan_id, confirm_digest)
    if body["submitted"]:
        raise ToolInputError("this plan was already submitted; resume_workflow re-runs it after that execution ends")
    claim = uuid.uuid4().hex
    if _write("UPDATE plans SET submitted = ? WHERE plan_id = ? AND submitted IS NULL", (claim, plan_id)) != 1:
        raise ToolInputError("this plan was already submitted")
    try:
        return _launch(plan_id, body, parent=None)
    except _NotLaunched as failure:
        _write("UPDATE plans SET submitted = NULL WHERE plan_id = ? AND submitted = ?", (plan_id, claim))
        raise failure.error from None


def resume_workflow(execution_id: str, confirm_digest: str) -> dict[str, Any]:
    """Run an ended execution's plan again, once; Snakemake skips what is done and reruns what was incomplete.

    Refused while the execution may still be running, including when this
    server cannot tell (it was restarted): plan the run again then.
    """
    execution_id = _check_id(execution_id, "execution_id")
    record = _execution(execution_id)
    state = _status(execution_id, record)["state"]
    if state not in _ENDED:
        raise ToolInputError(f"execution {execution_id} is {state}; only an ended execution can be resumed")
    body = _verified_plan(record["plan_id"], confirm_digest)
    claim = uuid.uuid4().hex
    if _write("UPDATE executions SET resumed_by = ? WHERE execution_id = ? AND resumed_by IS NULL",
              (claim, execution_id)) != 1:
        raise ToolInputError(f"execution {execution_id} was already resumed; resume the newer execution")
    try:
        result = _launch(record["plan_id"], body, parent=execution_id)
    except _NotLaunched as failure:
        _write("UPDATE executions SET resumed_by = NULL WHERE execution_id = ? AND resumed_by = ?",
               (execution_id, claim))
        raise failure.error from None
    _write("UPDATE executions SET resumed_by = ? WHERE execution_id = ?", (result["execution_id"], execution_id))
    return result


def cancel_execution(execution_id: str, confirm: str) -> dict[str, Any]:
    """Cancel an execution this server process submitted; ``confirm`` must repeat its id.

    Executions started by another server, another user or before a restart
    are refused: this tool never cancels by scheduler job id.
    """
    execution_id = _check_id(execution_id, "execution_id")
    if confirm != execution_id:
        raise ToolInputError("confirm must repeat the execution id")
    record = _execution(execution_id)
    with _LOCK:
        handle = _HANDLES.get(execution_id)
    if handle is None or record["requester"] != _requester():
        raise ToolInputError("this server did not submit that execution (or was restarted); it cannot cancel it")
    cancelled = bool(handle.cancel())
    if cancelled:
        _update(execution_id, "cancelled", {"cancelled_by": _requester()})
    return _finish({"execution_id": execution_id, "cancelled": cancelled})


# -- monitoring -----------------------------------------------------------------

def _execution(execution_id: str) -> dict[str, Any]:
    rows = _query("SELECT * FROM executions WHERE execution_id = ?", (_check_id(execution_id, "execution_id"),))
    if not rows:
        raise ToolInputError(f"no execution {execution_id!r}; list_executions names them")
    return rows[0]


def _update(execution_id: str, status: str, result: dict) -> None:
    _write("UPDATE executions SET status = ?, result = ?, updated = ? WHERE execution_id = ?",
           (status, json.dumps(result, default=str), time.time(), execution_id))


def _status(execution_id: str, record: dict[str, Any]) -> dict[str, Any]:
    if record.get("result"):
        return {"state": record["status"], **json.loads(record["result"])}
    with _LOCK:
        handle = _HANDLES.get(execution_id)
    if handle is None:
        return {"state": "unknown", "recorded_state": record["status"],
                "note": "not followed by this server (restarted?); the job id is in the record"}
    if not handle.done():
        return {"state": "running"}
    try:
        result = handle.result()
    except Exception as error:  # noqa: BLE001 - a refused, failed or cancelled launch is a state
        summary = {"error": f"{type(error).__name__}: {error}"}
        state = "cancelled" if getattr(handle, "cancelled", False) else "failed"
        _update(execution_id, state, summary)
        return {"state": state, **summary}
    summary = {
        "runtime_status": result.runtime_status, "returncode": result.returncode, "elapsed_s": result.elapsed_s,
        "job_id": result.job_id, "usage": result.usage.as_dict() if result.usage is not None else None,
    }
    state = "completed" if result.runtime_status == "completed" and result.returncode == 0 else "failed"
    _update(execution_id, state, summary)
    return {"state": state, **summary}


def list_executions(limit: int = 50) -> dict[str, Any]:
    """The executions this directory records, newest first."""
    rows = _query(
        "SELECT execution_id, plan_id, parent, backend, job_id, requester, approval, status, created, resumed_by "
        "FROM executions ORDER BY created DESC LIMIT ?", (max(1, min(int(limit), 500)),))
    return _finish({"items": rows})


def get_execution_status(execution_id: str) -> dict[str, Any]:
    """Running, completed, failed or cancelled, with the runtime status and resource usage once it ended."""
    return _finish({"execution_id": execution_id, **_status(execution_id, _execution(execution_id))})


def get_resource_usage(execution_id: str) -> dict[str, Any]:
    """CPU seconds, utilization (CPU-s / wall x booked CPUs) and peak memory, as the backend measured them."""
    status = _status(execution_id, _execution(execution_id))
    return _finish({"execution_id": execution_id, "state": status["state"], "usage": status.get("usage")})


def _log_text(execution_id: str) -> str:
    _execution(execution_id)  # validates the id and that the record exists
    log = _home() / "executions" / execution_id / "snakemake.log"
    try:
        return log.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def get_execution_logs(execution_id: str, lines: int = 200) -> dict[str, Any]:
    """The last ``lines`` lines of the run's Snakemake log (bounded, secrets redacted)."""
    text = _log_text(execution_id).splitlines()
    keep = max(1, min(int(lines), MAX_LOG_LINES))
    return _finish({"execution_id": execution_id, "lines": text[-keep:], "total_lines": len(text)})


def _failed_jobs(log: str) -> list[dict[str, Any]]:
    """``Error in rule X:`` blocks with the wildcards Snakemake printed in them."""
    jobs = []
    lines = log.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"^Error in rule (\w+):", line)
        if not match:
            continue
        wildcards = None
        for follower in lines[index + 1:index + 30]:
            if follower and not follower.startswith((" ", "\t")):
                break
            if follower.strip().startswith("wildcards:"):
                wildcards = follower.split(":", 1)[1].strip()
                break
        jobs.append({"rule": match.group(1), "wildcards": wildcards})
    return jobs


def inspect_failures(execution_id: str) -> dict[str, Any]:
    """Failed rules and the run's verdict (per-shot failures vs a failed run), from its log."""
    from vaft.database.campaign import WorkflowSpec, chunk_verdict

    record = _execution(execution_id)
    text = _log_text(execution_id)
    failed = _failed_jobs(text)
    status = _status(execution_id, record)
    scoped: frozenset = frozenset()
    plan = _query("SELECT body FROM plans WHERE plan_id = ?", (record["plan_id"],))
    if plan:
        try:
            scoped = WorkflowSpec.load(_workflow(json.loads(plan[0]["body"])["workflow"])[1]).run_scoped_rules
        except (ToolInputError, FileNotFoundError):
            pass
    verdict = None
    if status["state"] in ("completed", "failed") and status.get("returncode") is not None:
        verdict = chunk_verdict(int(status["returncode"]), text, run_scoped_rules=scoped)
    return _finish({"execution_id": execution_id, "state": status["state"], "failed_jobs": failed[:200],
                    "failed_count": len(failed), "run_finished": None if verdict is None else verdict.done,
                    "reason": None if verdict is None else verdict.reason})


def get_execution_provenance(execution_id: str) -> dict[str, Any]:
    """Plan, configuration digest, code version, backend, requester, approval and the policy's audit entries."""
    from vaft.code.policy import load_policy

    record = _execution(execution_id)
    plan = _query("SELECT digest, body FROM plans WHERE plan_id = ?", (record["plan_id"],))
    audit = []
    policy = load_policy()
    if policy is not None and record.get("job_id"):
        audit = [entry for entry in policy._audit_entries() if str(entry.get("job_id")) == str(record["job_id"])]
    return _finish({"execution": record, "plan_digest": plan[0]["digest"] if plan else None,
                    "plan": json.loads(plan[0]["body"]) if plan else None, "audit": audit})


# -- results -------------------------------------------------------------------

def compare_execution_results(
    workflow: str, new_root: str, ref_roots: list[str], shots: list[int]
) -> dict[str, Any]:
    """Whether two runs' products are the same science: per product, same / provenance / differs."""
    from vaft.database.campaign import WorkflowSpec, compare_products, summarize

    _, directory = _workflow(workflow)
    if not ref_roots:
        raise ToolInputError("ref_roots names at least one reference root")
    if len(shots) > MAX_SHOTS:
        raise ToolInputError(f"at most {MAX_SHOTS} shots per comparison")
    new = _inside_roots(new_root, "new_root")
    refs = [_inside_roots(root, "ref_roots") for root in ref_roots]
    try:
        report = compare_products(new, refs[0], [int(s) for s in shots], spec=WorkflowSpec.load(directory),
                                  ref_roots=refs)
    except ValueError as error:
        raise ToolInputError(str(error)) from None
    differing = {str(shot): {name: entry for name, entry in products.items() if entry["verdict"] == "differs"}
                 for shot, products in report.items()}
    differing = {shot: products for shot, products in differing.items() if products}
    return _finish({"summary": summarize(report), "differing": dict(list(differing.items())[:50]),
                    "differing_shots": len(differing)})


def get_benchmark_report(lanes: list[str]) -> dict[str, Any]:
    """Cost of one or more lane directories (``label=path`` or ``path``): utilization, CPU-h per shot, shots/h, per rule."""
    from vaft.database.campaign import compare_reports, lane_report

    if len(lanes) > MAX_LANES:
        raise ToolInputError(f"at most {MAX_LANES} lanes per report")
    reports = {}
    for entry in lanes:
        text = str(entry)
        label, sep, path = text.partition("=")
        if not sep or not re.match(r"^\w+$", label):  # no label: the whole entry is the path
            label, path = text, text
        reports[label] = lane_report(_inside_roots(path, "lane"))
    return _finish({"table": compare_reports(reports),
                    "rules": {label: report["rules"] for label, report in reports.items()}})


#: MCP annotations of each execution tool: reads are read-only; submissions
#: change the world outside the server; a cancel destroys work in progress.
_READ = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
_WRITE = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True}
_CANCEL = {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True, "openWorldHint": True}

EXECUTION_TOOLS = (
    (list_workflows, _READ),
    (describe_workflow, _READ),
    (inspect_execution_capabilities, _READ),
    (validate_workflow_config, _READ),
    (plan_workflow, {**_WRITE, "openWorldHint": False}),  # writes its plan record only
    (submit_workflow, _WRITE),
    (resume_workflow, _WRITE),
    (cancel_execution, _CANCEL),
    (list_executions, _READ),
    (get_execution_status, _READ),
    (get_resource_usage, _READ),
    (get_execution_logs, _READ),
    (inspect_failures, _READ),
    (get_execution_provenance, _READ),
    (compare_execution_results, _READ),
    (get_benchmark_report, _READ),
)
