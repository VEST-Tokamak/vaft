"""SlurmBackend against fake Slurm commands.

No cluster is needed: ``sbatch``, ``squeue``, ``sacct``, ``scancel`` and
``srun`` are small Python programs put first on ``PATH``. They behave the way
the real ones do where the backend depends on it:

* ``sbatch`` prints the job id at once and runs the job script asynchronously
  (``run_job.py``), resolving ``--output``/``--error`` against ``--chdir``, so
  ``squeue`` sees it ``RUNNING`` first. ``FAKE_SLURM_OUTCOME`` changes what
  happens: ``TERM_AFTER=<s>`` sends the script ``TERM`` after that many seconds
  (a walltime kill); a terminal state such as ``NODE_FAIL`` or ``PENDING``
  never runs it; ``QUEUE_FOR=<s>`` holds it ``PENDING`` that long first.
  ``FAKE_SLURM_REJECT`` makes it refuse the job, with ``FAKE_SLURM_REJECT_MESSAGE``
  as the text it prints.
* ``scancel`` records ``CANCELLED`` and sends a running job script ``TERM``.
* ``squeue -j`` keeps listing a finished job with its final state, as a real
  controller does until ``MinJobAge``; ``FAKE_SQUEUE_FLAKY=<n>`` makes the first
  ``n`` polls fail with a socket timeout.
* ``sacct`` reports the recorded state unless ``FAKE_SLURM_NO_SACCT`` is set;
  ``FAKE_SACCT_LAG=<n>`` makes its first ``n`` answers a stale ``RUNNING``.

Every invocation is appended to ``calls.jsonl`` so tests can assert on options.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from vaft.compat import IS_WINDOWS
from vaft.code import ExecutableNotLaunchable, ExecutionRequest, ResourceRequest
from vaft.code.execution import BACKEND_ENV, LocalBackend, default_backend, resolve_backend
from vaft.code.slurm import SCRATCH_DIRECTORY, SlurmBackend, exported_environment, walltime

pytestmark = pytest.mark.skipif(IS_WINDOWS, reason="Slurm and its job scripts are POSIX")

_COMMON = textwrap.dedent(
    """
    import json, os, sys
    from pathlib import Path
    state = Path(os.environ["FAKE_SLURM_DIR"])
    with (state / "calls.jsonl").open("a") as log:
        log.write(json.dumps([Path(sys.argv[0]).name, *sys.argv[1:]]) + "\\n")
    def record(job, text):
        # Atomic: write_text truncates first, and a reader landing in between
        # would see an empty state (PR #2065 follow-up review).
        partial = state / f".{job}.state.{os.getpid()}"
        partial.write_text(text)
        os.replace(partial, state / f"{job}.state")
    """
)

_FAKES = {
    "sbatch": """
        import subprocess
        options = dict(a.split("=", 1) for a in sys.argv[1:-1] if a.startswith("--") and "=" in a)
        if os.environ.get("FAKE_SLURM_REJECT"):
            # FAKE_SLURM_REJECT_MESSAGE stands in for a site login banner
            # sharing stderr with the controller's own message.
            print(os.environ.get("FAKE_SLURM_REJECT_MESSAGE",
                                 "sbatch: error: invalid partition specified"), file=sys.stderr)
            sys.exit(1)
        if os.environ.get("FAKE_SLURM_BANNER_ONLY"):
            print("Welcome to the cluster")
            sys.exit(0)
        (state / "sbatch_env.json").write_text(json.dumps(dict(os.environ)))
        counter = state / "next_id"
        job = int(counter.read_text()) if counter.exists() else 1000
        counter.write_text(str(job + 1))
        outcome = os.environ.get("FAKE_SLURM_OUTCOME", "")
        if outcome in ("NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "CANCELLED"):
            record(job, outcome + "|0:9")
        elif outcome == "PENDING":
            record(job, "PENDING|0:0")
        else:
            # QUEUE_FOR=<s>: run_job.py holds the job PENDING that long first.
            record(job, "PENDING|0:0" if outcome.startswith("QUEUE_FOR=") else "RUNNING|0:0")
            # Run the job asynchronously, as a controller does.
            subprocess.Popen([sys.executable, str(state / "run_job.py"), str(job), json.dumps(options),
                              sys.argv[-1], outcome], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.environ.get("FAKE_SLURM_BANNER"):
            print("Submitted to the cluster; have a nice day")
        cluster = os.environ.get("FAKE_SLURM_CLUSTER")
        print(f"{job};{cluster}" if cluster else str(job))
    """,
    "squeue": """
        flaky = state / "flaky"
        if os.environ.get("FAKE_SQUEUE_FLAKY"):
            count = int(flaky.read_text()) if flaky.exists() else 0
            if count < int(os.environ["FAKE_SQUEUE_FLAKY"]):
                flaky.write_text(str(count + 1))
                print("slurm_load_jobs error: Socket timed out on send/recv operation", file=sys.stderr)
                sys.exit(1)
        job = sys.argv[sys.argv.index("-j") + 1]
        path = state / f"{job}.state"
        if not path.exists():
            print("slurm_load_jobs error: Invalid job id specified", file=sys.stderr)
            sys.exit(1)
        print(path.read_text().split("|")[0])
    """,
    "sacct": """
        if os.environ.get("FAKE_SLURM_NO_SACCT"):
            print("sacct: error: Slurm accounting storage is disabled", file=sys.stderr)
            sys.exit(1)
        lag = state / "sacct_lag"
        if os.environ.get("FAKE_SACCT_LAG"):
            count = int(lag.read_text()) if lag.exists() else 0
            if count < int(os.environ["FAKE_SACCT_LAG"]):
                lag.write_text(str(count + 1))
                print("RUNNING|0:0")  # slurmdbd has not caught up yet
                sys.exit(0)
        job = sys.argv[sys.argv.index("-j") + 1]
        print((state / f"{job}.state").read_text())
    """,
    "scancel": """
        import signal
        job = sys.argv[-1]
        record(job, "CANCELLED by 501|0:15")
        pid = state / f"{job}.pid"
        if pid.exists():  # a running job script gets TERM, as from slurmstepd
            try:
                os.killpg(int(pid.read_text()), signal.SIGTERM)
            except ProcessLookupError:
                pass
    """,
    "srun": """
        (state / "srun_env.json").write_text(json.dumps(dict(os.environ)))
        command = sys.argv[sys.argv.index("--") + 1:]
        os.execvp(command[0], command)
    """,
}


_RUN_JOB = """
import json, os, signal, subprocess, sys, time
from pathlib import Path
state = Path(os.environ["FAKE_SLURM_DIR"])
job, options, script, outcome = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]
def record(job, text):  # atomic, as the fake tools' record()
    partial = state / f".{job}.state.{os.getpid()}"
    partial.write_text(text)
    os.replace(partial, state / f"{job}.state")
chdir = Path(options.get("--chdir", "."))
def where(key):
    return chdir / options[key].replace("%%", "%")
env = dict(os.environ)
if os.environ.get("FAKE_JOB_END_NOW"):
    env["SLURM_JOB_END_TIME"] = str(int(time.time()))
if outcome.startswith("QUEUE_FOR="):
    time.sleep(float(outcome.split("=")[1]))
    record(job, "RUNNING|0:0")
out = open(where("--output"), "w")
err = open(where("--error"), "w") if "--error" in options else subprocess.STDOUT
child = subprocess.Popen(["bash", script], cwd=chdir, stdout=out, stderr=err, env=env, start_new_session=True)
pid_partial = state / f".{job}.pid.{os.getpid()}"
pid_partial.write_text(str(child.pid))
os.replace(pid_partial, state / f"{job}.pid")  # never seen empty by scancel or a test gate
if outcome.startswith("TERM_AFTER="):
    time.sleep(float(outcome.split("=")[1]))
    os.killpg(child.pid, signal.SIGTERM)
    child.wait()
    final = "TIMEOUT|0:15"
else:
    rc = child.wait()
    final = ("COMPLETED" if rc == 0 else "FAILED") + f"|{rc}:0"
if not (state / f"{job}.state").read_text().startswith("CANCELLED"):
    record(job, final)
if os.environ.get("FAKE_SLURM_ACK_REAP"):  # opt-in: the job script was actually reaped
    (state / f"{job}.reaped").touch()
"""


@pytest.fixture
def slurm(tmp_path, monkeypatch):
    """Fake Slurm on PATH; returns a reader for the recorded calls."""
    bin_dir = tmp_path / "fake-slurm"
    bin_dir.mkdir()
    for name, body in _FAKES.items():
        tool = bin_dir / name
        tool.write_text(f"#!{sys.executable}\n{_COMMON}\n{textwrap.dedent(body)}", encoding="utf-8")
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    (bin_dir / "run_job.py").write_text(_RUN_JOB, encoding="utf-8")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SLURM_DIR", str(bin_dir))
    for name in (
        "SLURM_JOB_ID", "SLURM_STEP_ID", "FAKE_SLURM_OUTCOME", "FAKE_SLURM_REJECT",
        "FAKE_SLURM_NO_SACCT", "FAKE_SQUEUE_FLAKY", "FAKE_SLURM_CLUSTER", "FAKE_SLURM_BANNER",
        "FAKE_SLURM_BANNER_ONLY", "FAKE_JOB_END_NOW", "FAKE_SACCT_LAG",
        "FAKE_SLURM_REJECT_MESSAGE", "VAFT_EXECUTION_POLICY", "VAFT_EXECUTION_APPROVAL",
        "VAFT_SLURM_CLUSTER", "SLURM_CLUSTER_NAME",
    ):
        monkeypatch.delenv(name, raising=False)

    def calls(tool=None):
        lines = (bin_dir / "calls.jsonl").read_text().splitlines()
        records = [json.loads(line) for line in lines]
        return [r for r in records if tool is None or r[0] == tool]

    calls.directory = bin_dir
    return calls


def _workdir(tmp_path: Path) -> Path:
    work = tmp_path / "case"
    work.mkdir()
    return work


def _python(work, code: str, **request) -> ExecutionRequest:
    return ExecutionRequest(command=(sys.executable, "-c", code), workdir=work, **request)


def _batch(**options) -> SlurmBackend:
    backend = SlurmBackend(mode="batch", poll_interval=0.01, **options)
    backend.status_grace = backend.accounting_grace = 0.2
    backend.cancel_grace = 0.5
    return backend


# -- pure helpers -------------------------------------------------------------


def test_walltime_rounds_up_to_whole_minutes():
    assert [walltime(s) for s in (1, 60, 61, 600.5)] == ["1", "1", "2", "11"]


def test_only_the_changed_part_of_the_environment_is_exported():
    parent = {"PATH": "/usr/bin", "HOME": "/home/u"}
    overlay = {
        "PATH": "/usr/bin", "HOME": "/elsewhere", "EFIT_FLAG": "1",
        "SLURM_MEM_PER_CPU": "1000", "SBATCH_ACCOUNT": "x", "BASH_FUNC_ml%%": "() { :; }",
    }
    assert exported_environment(overlay, parent) == {"HOME": "/elsewhere", "EFIT_FLAG": "1"}


def test_constructor_rejects_bad_options():
    with pytest.raises(ValueError):
        SlurmBackend(mode="cluster")
    with pytest.raises(ValueError):
        SlurmBackend(max_wait=0)
    with pytest.raises(ValueError, match="array"):
        SlurmBackend(extra_args=["--array=1-4"])


# -- batch mode ---------------------------------------------------------------


def test_batch_job_captures_output_and_exit_status(tmp_path, slurm):
    work = _workdir(tmp_path)
    result = _batch(partition="short", account="vest").run(
        _python(
            work,
            "import os, sys; print(os.getcwd()); print('err', file=sys.stderr); sys.exit(3)",
            timeout=90,
            resources=ResourceRequest(ntasks=4, threads_per_task=2, memory_mb=2048),
            label="efit",
        )
    )
    assert (result.returncode, result.timed_out, result.job_id) == (3, False, "1000")
    assert Path(result.stdout.strip()).resolve() == work.resolve()
    assert result.stderr.strip() == "err"
    (sbatch,) = slurm("sbatch")
    assert {
        "--parsable", "--no-requeue", "--export=ALL", "--job-name=vaft-efit",
        "--nodes=1", "--ntasks=1", "--cpus-per-task=8", "--mem=2048M", "--time=2",
        "--partition=short", "--account=vest",
    } <= set(sbatch)
    assert result.launcher[1:] == tuple(sbatch[1:])
    # A failed job keeps its scratch, script private, for inspection.
    (scratch,) = (work / SCRATCH_DIRECTORY).iterdir()
    assert stat.S_IMODE((scratch / "job.sh").stat().st_mode) == 0o700


def test_a_label_that_is_not_one_path_component_is_refused(tmp_path, slurm):
    # The label names the scratch directory under the working directory;
    # a separator or ``..`` in it would create (and remove) one elsewhere
    # (cold review 0.8.0 plot-gui-packaging F2).
    work = _workdir(tmp_path)
    with pytest.raises(ValueError, match="label"):
        _batch().run(_python(work, "pass", label="../../escape"))
    assert not (work / SCRATCH_DIRECTORY).exists()
    assert not (tmp_path / SCRATCH_DIRECTORY).exists()
    assert not (slurm.directory / "calls.jsonl").exists()  # sbatch never ran


def test_clean_batch_job_removes_its_scratch(tmp_path, slurm):
    work = _workdir(tmp_path)
    result = _batch().run(_python(work, "print('ok')"))
    assert (result.returncode, result.stdout.strip()) == (0, "ok")
    assert not (work / SCRATCH_DIRECTORY).exists()


def test_a_relative_workdir_is_resolved_before_submission(tmp_path, slurm, monkeypatch):
    _workdir(tmp_path)
    monkeypatch.chdir(tmp_path)
    result = _batch().run(_python(Path("case"), "print('ok')"))
    assert (result.returncode, result.stdout.strip()) == (0, "ok")
    (sbatch,) = slurm("sbatch")
    assert f"--chdir={(tmp_path / 'case').resolve()}" in sbatch


def test_batch_job_gets_stdin_env_delta_and_thread_defaults(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "1000")  # an enclosing allocation's
    work = _workdir(tmp_path)
    code = (
        "import os, sys; print(sys.stdin.read().split());"
        "print(os.environ['VAFT_FLAG'], os.environ['OMP_NUM_THREADS'], os.environ['MKL_NUM_THREADS'])"
    )
    overlay = {**os.environ, "VAFT_FLAG": "it's quoted"}  # a full snapshot, as EFIT passes
    result = _batch().run(
        _python(work, code, stdin="2\n1\nk039915.00319\n", env=overlay,
                resources=ResourceRequest(threads_per_task=1))
    )
    lines = result.stdout.splitlines()
    assert lines[0] == "['2', '1', 'k039915.00319']"
    assert lines[1] == "it's quoted 8 1"
    submitted = json.loads((slurm.directory / "sbatch_env.json").read_text())
    assert "SLURM_MEM_PER_CPU" not in submitted


def test_a_pinned_thread_count_is_exported_even_when_the_parent_matches():
    """Under a remote cluster --export=ALL carries *its* environment."""
    from vaft.code.slurm import _job_script

    request = ExecutionRequest(
        command=("solver",), workdir=Path("/w"),
        env={"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "HOME": os.environ.get("HOME", "")},
        resources=ResourceRequest(threads_per_task=4),
    )
    os.environ["OMP_NUM_THREADS"] = "4"
    try:
        script = _job_script(request, "/w", None, "/w/.s")
    finally:
        del os.environ["OMP_NUM_THREADS"]
    assert "export OMP_NUM_THREADS=4" in script and "export MKL_NUM_THREADS=4" in script
    assert "export HOME=" not in script  # unrelated values equal to the parent still travel by --export


def test_log_mode_merges_streams_into_the_log(tmp_path, slurm):
    work = _workdir(tmp_path)
    log = work / "logs" / "neo.log"
    result = _batch().run(
        _python(work, "import sys; print('out', flush=True); print('err', file=sys.stderr)", log_path=log)
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert result.log_path == log.resolve()
    assert log.read_text().split() == ["out", "err"]
    (sbatch,) = slurm("sbatch")
    assert not any(option.startswith("--error=") for option in sbatch)


def test_a_percent_in_the_path_is_escaped_for_slurm(tmp_path, slurm):
    work = tmp_path / "run%j"
    work.mkdir()
    result = _batch().run(_python(work, "print('ok')"))
    assert result.stdout.strip() == "ok"
    (sbatch,) = slurm("sbatch")
    assert any("run%%j" in option for option in sbatch if option.startswith("--output="))


def test_a_finished_job_still_listed_by_squeue_ends_the_wait(tmp_path, slurm):
    """A real controller lists COMPLETED jobs until MinJobAge; that is not live."""
    result = _batch(max_wait=30).run(_python(_workdir(tmp_path), "print('ok')"))
    assert (result.returncode, result.timed_out) == (0, False)
    assert not slurm("scancel")


def test_a_transient_squeue_failure_is_not_read_as_completion(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SQUEUE_FLAKY", "3")
    result = _batch().run(_python(_workdir(tmp_path), "print('ok')"))
    assert (result.returncode, result.stdout.strip()) == (0, "ok")
    assert len(slurm("squeue")) >= 4


def test_a_walltime_kill_is_a_timeout(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "TERM_AFTER=0.5")
    result = _batch().run(_python(_workdir(tmp_path), "import time; time.sleep(30)", timeout=30))
    assert result.timed_out
    assert result.returncode is None
    assert result.runtime_status == "timeout"


def test_a_walltime_kill_is_a_timeout_without_accounting(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "TERM_AFTER=1.2")
    monkeypatch.setenv("FAKE_SLURM_NO_SACCT", "1")
    result = _batch().run(_python(_workdir(tmp_path), "import time; time.sleep(30)", timeout=1))
    assert result.timed_out
    assert result.returncode is None


def test_a_termination_short_of_the_walltime_is_not_a_timeout(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "TERM_AFTER=0.5")
    monkeypatch.setenv("FAKE_SLURM_NO_SACCT", "1")
    result = _batch().run(_python(_workdir(tmp_path), "import time; time.sleep(30)", timeout=600))
    assert not result.timed_out
    assert result.returncode == 143
    assert "state unknown" in result.stderr


def test_max_wait_cancels_a_job_stuck_in_the_queue(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "PENDING")
    result = _batch(max_wait=0.05).run(_python(_workdir(tmp_path), "pass"))
    assert result.timed_out
    assert result.returncode is None
    # Never started: a queue wait, not "timed out after N s" of running.
    assert result.runtime_status == "queue_timeout"
    assert "max_wait" in result.stderr and "never started" in result.stderr
    assert slurm("scancel") == [["scancel", result.job_id]]


def test_max_wait_on_a_job_that_had_started_is_a_run_timeout(tmp_path, slurm):
    result = _batch(max_wait=1.5).run(
        _python(_workdir(tmp_path), "import time; time.sleep(30)", timeout=600)
    )
    assert result.timed_out and result.returncode is None
    assert result.runtime_status == "timeout"
    assert "max_wait" in result.stderr and "never started" not in result.stderr


class _HeldClock:
    """``time`` for ``vaft.code.slurm`` that holds a deadline until the job is ready.

    The fake controller runs in real time (subprocesses), so a test that pits a
    wall-clock ``max_wait`` against it races the machine's load (CI flake,
    2026-10-12: the cancel landed while the job was starting and the run read
    "completed"). ``monotonic`` follows real time but stays just short of
    ``hold_at`` until ``ready()`` holds; the backend then reaches its deadline
    with the job where the test needs it, however slow the machine is. If
    ``ended()`` reports the job finished first, that is raised at once rather
    than after the timeout.
    """

    def __init__(self, ready, hold_at, *, ended=lambda: None, timeout=60.0):
        import time as real

        self._real, self._ready, self._ended, self._hold_at = real, ready, ended, hold_at
        self._origin = real.monotonic()
        self._deadline = self._origin + timeout
        self._released = False

    def monotonic(self):
        elapsed = self._real.monotonic() - self._origin
        if not self._released and elapsed >= self._hold_at:
            if not self._ready():
                gone = self._ended()
                if gone is not None:
                    raise AssertionError(f"the fake job ended before it was ready: {gone}")
                if self._real.monotonic() > self._deadline:
                    raise AssertionError("the fake job never reached the state the test waits for")
                return self._origin + self._hold_at - 1e-3
            self._released = True
        return self._origin + elapsed

    def __getattr__(self, name):
        return getattr(self._real, name)


class _VirtualClock:
    """``time`` for ``vaft.code.slurm`` that counts the time the backend asks to wait.

    ``sleep`` advances a virtual clock instead of sleeping, so ``now`` is the
    total the backend chose to wait, independent of how slow its subprocess
    polls are on a loaded machine.
    """

    def __init__(self):
        import time as real

        self._real, self.now = real, 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_a_queued_jobs_running_time_leaves_out_the_queue_wait(tmp_path, slurm, monkeypatch):
    """cold review 0.8.0 execution-backend F2: elapsed_s counts from submission;
    the reason line reports the program's own run time from the job's stamps.

    max_wait is held until the program itself has written ``ready`` -- it runs
    only after the job script installed its TERM trap -- and the controller's
    pid file exists, so scancel can reach it: on a loaded runner a wall-clock
    cancel landed before the trap and the run read "completed"."""
    import vaft.code.slurm as slurm_module
    from vaft.code.execution import timeout_reason

    work = _workdir(tmp_path)

    def ready():
        return any(slurm.directory.glob("*.pid")) and (work / "ready").exists()

    def ended():
        for path in slurm.directory.glob("*.state"):
            state = path.read_text().split("|")[0]
            if state and state not in ("PENDING", "RUNNING"):
                return f"job {path.stem} is {state}"
        return None

    monkeypatch.setattr(slurm_module, "time", _HeldClock(ready, hold_at=3.0, ended=ended))
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "QUEUE_FOR=2.0")
    backend = _batch(max_wait=3.0)
    # Upper bounds, not sleeps: each loop ends as soon as its record appears.
    backend.status_grace = backend.accounting_grace = backend.cancel_grace = 30.0
    program = "import time; open('ready', 'w').close(); time.sleep(30)"
    result = backend.run(_python(work, program, timeout=600))
    assert result.runtime_status == "timeout"
    assert result.elapsed_s >= 3.0
    # The 2 s queue wait is in elapsed_s and not in run_s; the margin covers the
    # whole-second stamps run_s is computed from.
    assert result.run_s is not None and 0.0 <= result.run_s < result.elapsed_s - 1.0
    reason = timeout_reason("X", result, 600.0)
    assert reason == f"X timed out after {result.run_s:.3g} s of running"


def test_a_queue_cancel_does_not_wait_the_status_grace(tmp_path, slurm, monkeypatch):
    """cold review 0.8.0 execution-backend F5: a job that never started has no
    exit record to wait for -- nor any other grace. Measured as the time the
    backend chose to wait (a virtual clock), not wall time, which slow
    subprocess polls on a loaded machine inflate."""
    import vaft.code.slurm as slurm_module

    clock = _VirtualClock()
    monkeypatch.setattr(slurm_module, "time", clock)
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "PENDING")
    backend = _batch(max_wait=0.05)
    # Long enough that entering any of them would dominate the waited time.
    backend.status_grace, backend.accounting_grace, backend.cancel_grace = 5.0, 30.0, 60.0
    waited = []
    monkeypatch.setattr(backend, "_recorded", lambda status: waited.append(status))
    result = backend.run(_python(_workdir(tmp_path), "pass"))
    assert result.runtime_status == "queue_timeout"
    assert waited == []
    # max_wait plus a few poll intervals; any grace would add seconds.
    assert clock.now <= backend.max_wait + 10 * backend.poll_interval


def test_an_interrupt_while_waiting_cancels_the_job(tmp_path, slurm, monkeypatch):
    import vaft.code.slurm as slurm_module

    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "PENDING")

    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(slurm_module.time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _batch().run(_python(_workdir(tmp_path), "pass"))
    assert slurm("scancel") == [["scancel", "1000"]]


@pytest.mark.parametrize(
    ("state", "status"),
    [
        ("NODE_FAIL", "node_fail"),
        ("OUT_OF_MEMORY", "memory_limit"),
        ("PREEMPTED", "node_fail"),
        ("BOOT_FAIL", "node_fail"),
        ("CANCELLED", "cancelled"),
    ],
)
def test_a_job_ended_around_the_program_carries_why(tmp_path, slurm, monkeypatch, state, status):
    # The program did not exit on its own: the scheduler's reason is the
    # status (an administrator's scancel was a "cancelled", not a "137").
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", state)
    result = _batch().run(_python(_workdir(tmp_path), "pass"))
    assert result.timed_out
    assert result.runtime_status == status
    assert result.returncode is None
    assert state in result.stderr


def test_a_job_ended_around_the_program_without_accounting(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "NODE_FAIL")
    monkeypatch.setenv("FAKE_SLURM_NO_SACCT", "1")
    result = _batch().run(_python(_workdir(tmp_path), "pass"))
    assert (result.timed_out, result.returncode) == (False, 1)
    assert "state unknown" in result.stderr


def test_accounting_lag_is_waited_out(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "TERM_AFTER=0.5")
    monkeypatch.setenv("FAKE_SACCT_LAG", "2")
    backend = _batch()
    backend.accounting_grace = 10
    result = backend.run(_python(_workdir(tmp_path), "import time; time.sleep(30)", timeout=600))
    assert result.timed_out  # TIMEOUT, once slurmdbd caught up, not a 143


def test_the_job_end_time_decides_a_walltime_kill_without_accounting(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "TERM_AFTER=0.5")
    monkeypatch.setenv("FAKE_SLURM_NO_SACCT", "1")
    monkeypatch.setenv("FAKE_JOB_END_NOW", "1")
    result = _batch().run(_python(_workdir(tmp_path), "import time; time.sleep(30)", timeout=600))
    assert result.timed_out


def test_a_squeue_that_never_answers_raises_rather_than_hanging(tmp_path, slurm, monkeypatch):
    import vaft.code.slurm as slurm_module

    monkeypatch.setattr(slurm_module, "_UNKNOWN_POLLS", 3)
    monkeypatch.setenv("FAKE_SQUEUE_FLAKY", "1000")
    monkeypatch.setenv("FAKE_SLURM_NO_SACCT", "1")
    with pytest.raises(RuntimeError, match="may still be running"):
        _batch().run(_python(_workdir(tmp_path), "pass"))


def test_the_job_id_is_the_last_line_sbatch_prints(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_BANNER", "1")  # a site wrapper's banner first
    result = _batch().run(_python(_workdir(tmp_path), "pass"))
    assert (result.returncode, result.job_id) == (0, "1000")


def test_an_sbatch_that_prints_no_job_id_is_a_launch_failure(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_BANNER_ONLY", "1")
    with pytest.raises(ExecutableNotLaunchable, match="no job id"):
        _batch().run(_python(_workdir(tmp_path), "pass"))


def test_scheduler_variables_do_not_reach_sbatch(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("SRUN_CPUS_PER_TASK", "16")
    monkeypatch.setenv("SBATCH_ACCOUNT", "outer")
    monkeypatch.setenv("SLURM_CONF", "/etc/slurm/slurm.conf")
    _batch().run(_python(_workdir(tmp_path), "pass"))
    submitted = json.loads((slurm.directory / "sbatch_env.json").read_text())
    assert "SRUN_CPUS_PER_TASK" not in submitted and "SBATCH_ACCOUNT" not in submitted
    assert submitted["SLURM_CONF"] == "/etc/slurm/slurm.conf"


def test_exit_status_does_not_need_accounting(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_NO_SACCT", "1")
    result = _batch().run(_python(_workdir(tmp_path), "import sys; sys.exit(5)"))
    assert result.returncode == 5


def test_a_federated_job_id_queries_its_cluster(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_CLUSTER", "other")
    result = _batch().run(_python(_workdir(tmp_path), "pass"))
    assert (result.returncode, result.job_id) == (0, "1000")
    assert all(call[1:3] == ["-M", "other"] for call in slurm("squeue") + slurm("sacct"))


def test_a_rejected_submission_is_a_launch_failure(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_REJECT", "1")
    with pytest.raises(ExecutableNotLaunchable, match="invalid partition"):
        _batch(partition="nope").run(_python(_workdir(tmp_path), "pass"))


def test_missing_slurm_is_a_launch_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(ExecutableNotLaunchable, match="sbatch"):
        _batch().run(_python(_workdir(tmp_path), "pass"))


# -- step mode ----------------------------------------------------------------


def test_step_mode_inside_an_allocation_runs_srun(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    work = _workdir(tmp_path)
    backend = SlurmBackend()
    assert backend.resolved_mode() == "step"
    result = backend.run(
        _python(
            work, "import sys; print(sys.stdin.read().strip())", stdin="hello", timeout=120,
            resources=ResourceRequest(ntasks=4, threads_per_task=2), label="neo",
        )
    )
    assert (result.returncode, result.stdout.strip(), result.job_id) == (0, "hello", "4242")
    (srun,) = slurm("srun")
    assert {
        "--nodes=1", "--ntasks=1", "--cpus-per-task=8", "--time=2",
        f"--chdir={work.resolve()}", "--export=ALL",
    } <= set(srun)
    # Unique per step, so a step whose srun had to be killed can be found.
    assert any(option.startswith("--job-name=vaft-neo-") for option in srun)
    assert "--overlap" not in srun
    assert not slurm("sbatch")


def test_a_step_launched_from_a_step_overlaps(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURM_STEP_ID", "0")
    SlurmBackend().run(_python(_workdir(tmp_path), "pass"))
    (srun,) = slurm("srun")
    assert "--overlap" in srun


def test_a_step_does_not_inherit_the_enclosing_steps_binding(tmp_path, slurm, monkeypatch):
    """`srun python driver.py` exports its own CPU mask; the new step must not reuse it."""
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURM_STEP_ID", "0")
    for name, value in {
        "SLURM_CPU_BIND": "quiet,mask_cpu:0xFF", "SLURM_CPU_BIND_LIST": "0xFF",
        "SLURM_MEM_PER_CPU": "1000", "SLURM_CPUS_PER_TASK": "8", "SRUN_CPUS_PER_TASK": "8",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("SLURM_DISTRIBUTION", "cyclic")
    work = _workdir(tmp_path)
    inherited = ("SLURM_CPU_BIND", "SLURM_CPU_BIND_LIST", "SLURM_CPUS_PER_TASK", "SRUN_CPUS_PER_TASK", "SLURM_DISTRIBUTION")

    SlurmBackend().run(_python(work, "pass", resources=ResourceRequest(memory_mb=512)))
    environment = json.loads((slurm.directory / "srun_env.json").read_text())
    assert not set(inherited + ("SLURM_MEM_PER_CPU",)) & set(environment)
    assert environment["SLURM_JOB_ID"] == "4242"

    # A full os.environ snapshot as the overlay (GACODE/GPEC/EFIT pass one)
    # must not smuggle the enclosing binding back in.
    SlurmBackend().run(_python(work, "pass", env=dict(os.environ)))
    environment = json.loads((slurm.directory / "srun_env.json").read_text())
    assert not set(inherited) & set(environment)

    # Without --mem the job's memory default is kept; an explicit overlay wins.
    SlurmBackend().run(_python(work, "pass", env={"SLURM_CPU_BIND": "none"}))
    environment = json.loads((slurm.directory / "srun_env.json").read_text())
    assert environment["SLURM_MEM_PER_CPU"] == "1000"
    assert environment["SLURM_CPU_BIND"] == "none"
    assert "SLURM_CPU_BIND_LIST" not in environment


def test_a_step_timeout_interrupts_srun_and_is_returned(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    backend = SlurmBackend(step_grace=10)
    result = backend.run(
        _python(_workdir(tmp_path), "import time; print('started', flush=True); time.sleep(30)", timeout=5)
    )
    assert result.timed_out
    assert result.returncode is None
    assert "started" in result.stdout


def test_step_log_mode_writes_the_log(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    work = _workdir(tmp_path)
    log = work / "gpec.log"
    result = SlurmBackend().run(_python(work, "print('out')", log_path=log))
    assert (result.returncode, result.stdout) == (0, "")
    assert log.read_text().strip() == "out"


# -- selection and adapters ---------------------------------------------------


def test_auto_mode_outside_an_allocation_is_batch(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert SlurmBackend().resolved_mode() == "batch"


def test_environment_selects_the_default_backend(monkeypatch):
    for name in ("VAFT_SLURM_MODE", "VAFT_SLURM_QOS", "VAFT_SLURM_ACCOUNT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    assert isinstance(default_backend(), LocalBackend)
    monkeypatch.setenv(BACKEND_ENV, "slurm")
    monkeypatch.setenv("VAFT_SLURM_PARTITION", "short")
    monkeypatch.setenv("VAFT_SLURM_MAX_WAIT", "600")
    backend = resolve_backend(None)
    assert isinstance(backend, SlurmBackend)
    assert (backend.partition, backend.max_wait) == ("short", 600.0)
    monkeypatch.setenv(BACKEND_ENV, "pbs")
    with pytest.raises(ValueError, match=BACKEND_ENV):
        default_backend()


def test_a_python_task_runs_as_a_batch_job(tmp_path, slurm, monkeypatch):
    """The request ``python_task_request`` builds runs unchanged as a batch job."""
    from vaft.code import python_task_request

    monkeypatch.delenv("VAFT_PYTHON", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    source = tmp_path / "src"
    source.mkdir()
    (source / "vaft_task_probe.py").write_text(
        "import json, os, sys\n"
        "spec = json.load(open(sys.argv[-1]))\n"
        "print(spec['shot'], os.environ['OMP_NUM_THREADS'], os.environ['VAFT_TASK_FLAG'])\n",
        encoding="utf-8",
    )
    work = _workdir(tmp_path)
    request = python_task_request(
        "vaft_task_probe", workdir=work, spec={"shot": 39915}, pythonpath=[source],
        resources=ResourceRequest(threads_per_task=2, memory_mb=1000), timeout=60,
        env={"VAFT_TASK_FLAG": "set"}, label="unit-39915",
    )
    result = _batch().run(request)
    assert (result.returncode, result.stdout.split()) == (0, ["39915", "2", "set"])
    (sbatch,) = slurm("sbatch")
    assert {"--cpus-per-task=2", "--mem=1000M", "--job-name=vaft-unit-39915"} <= set(sbatch)
def test_batch_submit_queues_every_job_before_any_wait(tmp_path, slurm):
    """Submit is sbatch alone; result() polls and collects."""
    work = _workdir(tmp_path)
    backend = _batch()
    handles = [
        backend.submit(_python(work, f"import time; time.sleep(0.3); print({index})", label=f"case{index}"))
        for index in range(3)
    ]
    assert [handle.job_id for handle in handles] == ["1000", "1001", "1002"]
    assert len(slurm("sbatch")) == 3 and not slurm("squeue")  # nothing waited for yet
    results = [backend.wait(handle) for handle in handles]
    assert [(r.returncode, r.stdout.strip(), r.job_id) for r in results] == [
        (0, "0", "1000"), (0, "1", "1001"), (0, "2", "1002"),
    ]
    assert all(handle.done() for handle in handles)


def test_cancelling_a_submitted_batch_job_scancels_it(tmp_path, slurm, monkeypatch):
    from concurrent.futures import CancelledError

    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "PENDING")
    work = _workdir(tmp_path)
    backend = _batch()
    handle = backend.submit(_python(work, "print('never')"))
    assert not handle.done()
    assert backend.cancel(handle)
    assert slurm("scancel")[-1][-1] == handle.job_id
    with pytest.raises(CancelledError):
        handle.result()
    assert not handle.cancel()


def test_a_polled_handle_applies_max_wait_to_a_queued_job(tmp_path, slurm, monkeypatch):
    """max_wait is not deferred until the job's turn to be collected."""
    import time

    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "PENDING")
    work = _workdir(tmp_path)
    backend = _batch(max_wait=0.3)
    handle = backend.submit(_python(work, "print('never')"))
    time.sleep(0.4)
    assert not handle.done()  # still listed; but now cancelled for max_wait
    assert slurm("scancel")
    result = handle.result()
    assert (result.timed_out, result.runtime_status) == (True, "queue_timeout")


def test_a_polled_handle_applies_max_wait_to_a_running_job(tmp_path, slurm):
    """A running head-of-line job is not exempt from max_wait."""
    import time

    work = _workdir(tmp_path)
    backend = _batch(max_wait=0.5)
    handle = backend.submit(_python(work, "import time; time.sleep(60)"))
    deadline = time.monotonic() + 30
    while not handle.done() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert handle.done() and slurm("scancel")
    result = handle.result()
    assert result.timed_out and result.runtime_status == "timeout"


def test_a_handle_whose_squeue_never_answers_raises_instead_of_spinning(tmp_path, slurm, monkeypatch):
    import time

    monkeypatch.setenv("FAKE_SQUEUE_FLAKY", "100000")
    monkeypatch.setenv("FAKE_SLURM_NO_SACCT", "1")
    monkeypatch.setenv("FAKE_SLURM_ACK_REAP", "1")
    work = _workdir(tmp_path)
    handle = _batch().submit(_python(work, "import time; time.sleep(30)"))
    reaped = slurm.directory / f"{handle.job_id}.reaped"
    try:
        deadline = time.monotonic() + 60
        while not handle.done() and time.monotonic() < deadline:
            pass
        assert handle.done()
        with pytest.raises(RuntimeError, match="could not be followed"):
            handle.result()
        # the tracking failure cancels the job; fake scancel already sent TERM
        assert slurm("scancel")[-1][-1] == handle.job_id
        assert (slurm.directory / f"{handle.job_id}.state").read_text().startswith("CANCELLED")
    finally:
        settle = time.monotonic() + 30
        while not reaped.exists() and time.monotonic() < settle:
            time.sleep(0.05)
        assert reaped.exists()  # the job script was reaped, not merely marked cancelled


def test_a_batch_handle_polls_squeue_at_most_once_per_interval(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("FAKE_SLURM_OUTCOME", "PENDING")
    work = _workdir(tmp_path)
    backend = SlurmBackend(mode="batch", poll_interval=60)
    handle = backend.submit(_python(work, "pass"))
    assert not any(handle.done() for _ in range(20))
    assert len(slurm("squeue")) == 1
    assert backend.cancel(handle)


def test_cancelling_a_finished_uncollected_job_does_not_scancel(tmp_path, slurm):
    import time

    work = _workdir(tmp_path)
    backend = _batch()
    handle = backend.submit(_python(work, "print('ok')"))
    deadline = time.monotonic() + 30
    while not handle.done() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not backend.cancel(handle)
    assert not slurm("scancel")
    assert handle.result().stdout.strip() == "ok"


def test_step_mode_submit_is_eager(tmp_path, slurm, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    work = _workdir(tmp_path)
    handle = SlurmBackend().submit(_python(work, "print('step')"))
    assert handle.done() and handle.result().stdout.strip() == "step"
    assert slurm("srun") and not slurm("sbatch")


def test_an_adapter_runs_unchanged_through_slurm(tmp_path, slurm):
    """End to end: TES, with only `backend=` changed, as a batch job."""
    from vaft.code.tes.config import TESConfig, TESInputs
    from vaft.code.tes.runner import run_tes

    work = _workdir(tmp_path)
    cinput = work / "rtes.in"
    cinput.write_text("DUMMY")
    program = work / "rtes"
    # a converged rtes leaves a g-file behind; run_tes fails a run without one
    program.write_text("#!/bin/sh\necho solved $1\necho stub > g039915.00325\n", encoding="utf-8")
    program.chmod(0o755)
    result = run_tes(
        TESInputs(workdir=work, cinput=cinput),
        TESConfig(executable=str(program), timeout=120, backend=_batch()),
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "solved rtes.in"
    assert slurm("sbatch")


# ---------------------------------------------------------------------------
# Execution policy (vaft.code.policy): checked before sbatch, audited after
# ---------------------------------------------------------------------------

def _policy(tmp_path, *, approval=None, **cluster):
    import yaml

    approvals = tmp_path / "approvals"
    approvals.mkdir(exist_ok=True)
    if approval is not None:
        (approvals / f"{approval['id']}.json").write_text(json.dumps(approval))
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump({
        "approvals_dir": "approvals", "audit_log": "audit.jsonl",
        "clusters": {"cluster-a": {"requires_approval": True, **cluster}},
    }))
    return path


def test_a_cluster_that_requires_approval_refuses_before_sbatch(tmp_path, slurm, monkeypatch):
    from vaft.code.policy import SubmissionRefused

    monkeypatch.setenv("VAFT_EXECUTION_POLICY", str(_policy(tmp_path)))
    with pytest.raises(SubmissionRefused, match="requires a recorded approval"):
        _batch(cluster="cluster-a").run(_python(_workdir(tmp_path), "pass"))
    assert not (slurm.directory / "calls.jsonl").exists() or slurm("sbatch") == []
    (entry,) = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert entry["event"] == "refused" and entry["cluster"] == "cluster-a" and entry["job_id"] is None


def test_an_approved_submission_within_its_limits_is_audited_with_its_job_id(tmp_path, slurm, monkeypatch):
    approval = {"id": "cluster-a-1", "cluster": "cluster-a", "approver": "admin", "max_cpus": 16, "max_mem_mb": 65536}
    monkeypatch.setenv("VAFT_EXECUTION_POLICY", str(_policy(tmp_path, approval=approval, partitions=["g1"])))
    request = _python(_workdir(tmp_path), "pass", resources=ResourceRequest(threads_per_task=16, memory_mb=65536))
    result = _batch(cluster="cluster-a", approval="cluster-a-1", partition="g1").run(request)
    assert result.returncode == 0
    entries = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [(e["event"], e["approval"], e["job_id"]) for e in entries] == [("submitted", "cluster-a-1", result.job_id)]


@pytest.mark.parametrize(
    ("resources", "partition", "message"),
    [
        (dict(threads_per_task=32, memory_mb=65536), "g1", "32 CPUs requested, limit 16"),
        (dict(threads_per_task=16, memory_mb=220000), "g1", "limit 65536 MiB"),
        (dict(threads_per_task=16), "g1", "no memory requested"),
        (dict(threads_per_task=16, memory_mb=65536), "gpu", "partition 'gpu' not in"),
    ],
)
def test_an_approval_does_not_widen_the_limits(tmp_path, slurm, monkeypatch, resources, partition, message):
    from vaft.code.policy import SubmissionRefused

    approval = {"id": "cluster-a-1", "cluster": "cluster-a", "approver": "admin", "max_cpus": 64, "max_mem_mb": 65536}
    monkeypatch.setenv(
        "VAFT_EXECUTION_POLICY", str(_policy(tmp_path, approval=approval, max_cpus=16, partitions=["g1"]))
    )
    request = _python(_workdir(tmp_path), "pass", resources=ResourceRequest(**resources))
    with pytest.raises(SubmissionRefused, match=message):
        _batch(cluster="cluster-a", approval="cluster-a-1", partition=partition).run(request)
    assert not (slurm.directory / "calls.jsonl").exists() or slurm("sbatch") == []


def test_a_refused_batch_job_leaves_nothing_behind(tmp_path, slurm, monkeypatch):
    from vaft.code.policy import SubmissionRefused

    monkeypatch.setenv("VAFT_EXECUTION_POLICY", str(_policy(tmp_path)))
    work = _workdir(tmp_path)
    with pytest.raises(SubmissionRefused):
        _batch(cluster="cluster-a").run(_python(work, "pass"))
    assert not (work / SCRATCH_DIRECTORY).exists()


def test_a_step_outside_an_allocation_is_gated_too(tmp_path, slurm, monkeypatch):
    from vaft.code.policy import SubmissionRefused

    monkeypatch.setenv("VAFT_EXECUTION_POLICY", str(_policy(tmp_path)))
    with pytest.raises(SubmissionRefused):
        SlurmBackend(mode="step", cluster="cluster-a").run(_python(_workdir(tmp_path), "pass"))
    assert not (slurm.directory / "calls.jsonl").exists() or slurm("srun") == []
