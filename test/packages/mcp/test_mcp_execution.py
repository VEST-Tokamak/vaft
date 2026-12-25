"""MCP execution tools (vaft.mcp._execution, #2568): opt-in registration, annotations that
match each tool's effect, plan -> digest -> submit, the policy gate, path confinement,
cancel and monitoring through a stub backend (no Snakemake is launched here)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from vaft.code.accounting import ResourceUsage
from vaft.code.execution import ExecutionResult, finished_handle
from vaft.mcp import _execution as ex
from vaft.mcp._tools import TOOLS, ToolInputError
from vaft.mcp.server import INSTRUCTIONS, instructions, registered_tools


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv(ex.EXECUTION_ENV, "1")
    monkeypatch.setenv(ex.DIR_ENV, str(tmp_path / "exec"))
    for name in ("VAFT_EXECUTION_POLICY", ex.APPROVAL_ENV, ex.ROOTS_ENV, "VAFT_SLURM_CLUSTER", ex.WORKFLOW_ROOT_ENV):
        monkeypatch.delenv(name, raising=False)
    # The checkout under test may carry uncommitted edits; the code version is pinned per test.
    monkeypatch.setattr(ex, "_code_version", lambda directory: "test-version")
    ex._HANDLES.clear()
    return (tmp_path / "exec").resolve()


def _config(home, **extra):
    return {"base_dir": str(home / "filedb"), "shots": [39915], "stages": ["raw", "diagnostics"], **extra}


class _StubBackend:
    def __init__(self, result=None):
        self.requests = []
        self.result = result

    def submit(self, request):
        self.requests.append(request)
        result = self.result or ExecutionResult(
            returncode=0, elapsed_s=12.0, job_id="4242",
            usage=ResourceUsage(wall_s=10.0, cpu_s=32.0, booked_cpus=4, source="cgroup", peak_mem_mb=900.0),
        )
        return finished_handle(request, lambda: result)


# -- registration ----------------------------------------------------------------

def test_execution_tools_are_off_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv(ex.EXECUTION_ENV, raising=False)
    monkeypatch.delenv(ex.DIR_ENV, raising=False)
    names = [function.__name__ for function, _ in registered_tools()]
    assert names == [function.__name__ for function in TOOLS]
    assert all(annotations["readOnlyHint"] for _, annotations in registered_tools())
    assert instructions(False) == INSTRUCTIONS and "Nothing here writes data" in INSTRUCTIONS
    assert not ex.execution_enabled({})
    # Either variable alone is not an opt-in.
    monkeypatch.setenv(ex.EXECUTION_ENV, "1")
    assert len(registered_tools()) == len(TOOLS), "opt-in also needs VAFT_EXECUTION_DIR"
    monkeypatch.delenv(ex.EXECUTION_ENV)
    monkeypatch.setenv(ex.DIR_ENV, str(tmp_path))
    assert len(registered_tools()) == len(TOOLS), "VAFT_EXECUTION_DIR alone is not an opt-in"
    monkeypatch.setenv(ex.EXECUTION_ENV, "0")
    assert len(registered_tools()) == len(TOOLS)


def test_opting_in_registers_the_execution_tools_with_their_annotations(monkeypatch, tmp_path):
    monkeypatch.setenv(ex.EXECUTION_ENV, "1")
    monkeypatch.setenv(ex.DIR_ENV, str(tmp_path))
    by_name = {function.__name__: annotations for function, annotations in registered_tools()}
    assert len(by_name) == len(TOOLS) + len(ex.EXECUTION_TOOLS)
    assert by_name["submit_workflow"]["readOnlyHint"] is False and by_name["submit_workflow"]["openWorldHint"] is True
    assert by_name["plan_workflow"]["readOnlyHint"] is False and by_name["plan_workflow"]["openWorldHint"] is False
    assert by_name["cancel_execution"]["destructiveHint"] is True
    assert by_name["get_execution_status"]["readOnlyHint"] is True
    text = instructions(True)
    assert "no arbitrary commands" in text and "Read-only access" not in text


def test_the_real_server_lists_the_execution_tools_only_on_opt_in(monkeypatch, tmp_path):
    pytest.importorskip("mcp")
    import asyncio

    from vaft.mcp.server import build_server

    monkeypatch.delenv(ex.EXECUTION_ENV, raising=False)
    assert "submit_workflow" not in {tool.name for tool in asyncio.run(build_server().list_tools())}
    monkeypatch.setenv(ex.EXECUTION_ENV, "1")
    monkeypatch.setenv(ex.DIR_ENV, str(tmp_path))
    listed = {tool.name: tool for tool in asyncio.run(build_server().list_tools())}
    assert listed["submit_workflow"].annotations.readOnlyHint is False
    assert listed["cancel_execution"].annotations.destructiveHint is True


# -- plan and submit ----------------------------------------------------------------

def test_a_plan_carries_the_command_and_a_digest_and_submit_needs_it(home, monkeypatch):
    backend = _StubBackend()
    monkeypatch.setattr(ex, "_backend", lambda name, approval: backend)
    plan = ex.plan_workflow("pipeline1", _config(home), backend="local", cores=4, memory_mb=8000)
    assert "--snakefile" in plan["command"] and plan["command"][plan["command"].index("--cores") + 1] == "4"
    assert "mem_mb=5952" in plan["command"]
    with pytest.raises(ToolInputError, match="confirm_digest does not match"):
        ex.submit_workflow(plan["plan_id"], "0" * 16)
    assert backend.requests == []
    run = ex.submit_workflow(plan["plan_id"], plan["digest"])
    (request,) = backend.requests
    stored = json.loads((home / "plans" / plan["plan_id"] / "plan.json").read_text())
    # The tool result redacts the home directory; the run uses the stored plan.
    assert list(request.command) == stored["command"] and request.resources.threads_per_task == 4
    assert Path(request.workdir) == home / "plans" / plan["plan_id"] / "work"
    status = ex.get_execution_status(run["execution_id"])
    assert status["state"] == "completed" and status["usage"]["utilization"] == pytest.approx(0.8)
    assert ex.get_resource_usage(run["execution_id"])["usage"]["peak_mem_mb"] == 900.0
    listed = ex.list_executions()["items"]
    assert [row["execution_id"] for row in listed] == [run["execution_id"]] and listed[0]["requester"]
    provenance = ex.get_execution_provenance(run["execution_id"])
    assert provenance["plan_digest"] == plan["digest"] and provenance["plan"]["workflow"] == "pipeline1"


def test_a_plan_launches_once_and_a_digest_cannot_be_replayed(home, monkeypatch):
    backend = _StubBackend()
    monkeypatch.setattr(ex, "_backend", lambda name, approval: backend)
    plan = ex.plan_workflow("pipeline1", _config(home))
    ex.submit_workflow(plan["plan_id"], plan["digest"])
    with pytest.raises(ToolInputError, match="already submitted"):
        ex.submit_workflow(plan["plan_id"], plan["digest"])
    assert len(backend.requests) == 1
    # A digest belongs to its plan: another plan's digest does not launch it.
    other = ex.plan_workflow("pipeline1", _config(home, shots=[39916]))
    with pytest.raises(ToolInputError, match="confirm_digest does not match"):
        ex.submit_workflow(other["plan_id"], plan["digest"])


def test_a_plan_changed_after_planning_is_refused(home, monkeypatch):
    backend = _StubBackend()
    monkeypatch.setattr(ex, "_backend", lambda name, approval: backend)
    plan = ex.plan_workflow("pipeline1", _config(home))
    configfile = home / "plans" / plan["plan_id"] / "config.yaml"
    configfile.write_text(configfile.read_text() + "efit: {executable: /bin/sh}\n")
    with pytest.raises(ToolInputError, match="configuration file changed"):
        ex.submit_workflow(plan["plan_id"], plan["digest"])
    plan = ex.plan_workflow("pipeline1", _config(home))
    monkeypatch.setattr(ex, "_code_version", lambda directory: "another-version")
    with pytest.raises(ToolInputError, match="code changed"):
        ex.submit_workflow(plan["plan_id"], plan["digest"])
    assert backend.requests == []


def test_a_refused_launch_leaves_the_plan_unused(home, monkeypatch):
    def refusing(name, approval):
        raise RuntimeError("scheduler unreachable")

    monkeypatch.setattr(ex, "_backend", refusing)
    plan = ex.plan_workflow("pipeline1", _config(home))
    with pytest.raises(RuntimeError):
        ex.submit_workflow(plan["plan_id"], plan["digest"])
    backend = _StubBackend()
    monkeypatch.setattr(ex, "_backend", lambda name, approval: backend)
    ex.submit_workflow(plan["plan_id"], plan["digest"])
    assert len(backend.requests) == 1


# -- what a caller may set ----------------------------------------------------------------

def test_only_run_keys_and_no_environment_references(home):
    bad = ex.validate_workflow_config("pipeline1", _config(home, efit={"executable": "/bin/sh"}))
    assert not bad["valid"] and any("not run keys" in p for p in bad["problems"])
    bad = ex.validate_workflow_config("pipeline1", _config(home, equilibrium_family="${HOME}"))
    assert any("'$'" in p for p in bad["problems"])
    bad = ex.validate_workflow_config("pipeline1", _config(home, shots=[True]))
    assert any("shots" in p for p in bad["problems"])
    with pytest.raises(ToolInputError, match="invalid config"):
        ex.plan_workflow("pipeline1", _config(home, conda="evil"))
    with pytest.raises(ToolInputError, match="approval must be"):
        ex.plan_workflow("pipeline1", _config(home), approval="../other")


def test_invalid_stages_and_unknown_workflows_are_refused(home):
    bad = ex.validate_workflow_config("pipeline1", _config(home, stages=["raw", "efit"]))
    assert any("stages" in p for p in bad["problems"])
    with pytest.raises(ToolInputError, match="unknown workflow"):
        ex.describe_workflow("rm -rf /")


# -- path confinement ----------------------------------------------------------------

def test_a_run_config_writing_outside_the_roots_is_refused(home, tmp_path, monkeypatch):
    outside = {"base_dir": str(tmp_path / "elsewhere"), "shots": [1]}
    result = ex.validate_workflow_config("pipeline1", outside)
    assert not result["valid"] and any("base_dir must lie inside" in p for p in result["problems"])
    with pytest.raises(ToolInputError, match="invalid config"):
        ex.plan_workflow("pipeline1", outside)
    monkeypatch.setenv(ex.ROOTS_ENV, str(tmp_path / "elsewhere"))
    (tmp_path / "elsewhere").mkdir()
    assert ex.validate_workflow_config("pipeline1", outside)["valid"]


@pytest.mark.parametrize("spelling", ["../escape", "filedb/../../escape", "${HOME}/x", "$HOME"])
def test_dot_dot_and_environment_spellings_cannot_leave_the_roots(home, spelling):
    result = ex.validate_workflow_config("pipeline1", {"base_dir": spelling, "shots": [1]})
    assert not result["valid"], spelling


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_symlink_out_of_the_roots_is_refused_and_the_run_gets_the_resolved_path(home, tmp_path, monkeypatch):
    home.mkdir(parents=True, exist_ok=True)
    (tmp_path / "outside").mkdir()
    (home / "link").symlink_to(tmp_path / "outside")
    result = ex.validate_workflow_config("pipeline1", {"base_dir": str(home / "link" / "filedb"), "shots": [1]})
    assert any("must lie inside" in p for p in result["problems"])
    # A link that stays inside is fine, and the run is given the link's target.
    (home / "real").mkdir()
    (home / "inner").symlink_to(home / "real")
    monkeypatch.setattr(ex, "_backend", lambda name, approval: _StubBackend())
    plan = ex.plan_workflow("pipeline1", {"base_dir": str(home / "inner"), "shots": [1]})
    stored = json.loads((home / "plans" / plan["plan_id"] / "plan.json").read_text())
    assert stored["config"]["base_dir"] == str(home / "real")


def test_result_tools_read_only_inside_the_roots(home, tmp_path):
    with pytest.raises(ToolInputError, match="must lie inside"):
        ex.get_benchmark_report([str(tmp_path / "outside")])
    with pytest.raises(ToolInputError, match="must lie inside"):
        ex.get_benchmark_report([f"label={home}/../outside"])
    with pytest.raises(ToolInputError, match="must lie inside"):
        ex.compare_execution_results("pipeline1", str(tmp_path / "x"), [str(home)], [1])
    with pytest.raises(ToolInputError, match="must lie inside"):
        ex.compare_execution_results("pipeline1", str(home), [str(tmp_path / "x")], [1])


def test_ids_are_checked_before_they_touch_the_filesystem(home):
    with pytest.raises(ToolInputError, match="hex id"):
        ex.get_execution_logs("../../etc/passwd")
    with pytest.raises(ToolInputError, match="hex id"):
        ex.submit_workflow("../x", "0")


# -- policy and approval ----------------------------------------------------------------

def test_the_slurm_policy_gate_refuses_a_submission_without_approval(home, tmp_path, monkeypatch):
    import yaml

    from vaft.code.policy import SubmissionRefused
    from vaft.code.slurm import SlurmBackend

    policy = tmp_path / "policy.yaml"
    policy.write_text(yaml.safe_dump({"audit_log": "audit.jsonl", "approvals_dir": "approvals",
                                      "clusters": {"tdst": {"requires_approval": True}}}))
    monkeypatch.setenv("VAFT_EXECUTION_POLICY", str(policy))
    monkeypatch.setenv("VAFT_SLURM_CLUSTER", "tdst")
    monkeypatch.setattr(SlurmBackend, "_tool", staticmethod(lambda name: "/bin/false"))
    plan = ex.plan_workflow("pipeline1", _config(home), backend="slurm", cores=16, memory_mb=65536)
    assert plan["policy_preview"]["allowed"] is False and plan["approval"] is None
    with pytest.raises(SubmissionRefused, match="requires a recorded approval"):
        ex.submit_workflow(plan["plan_id"], plan["digest"])
    entries = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [entry["event"] for entry in entries] == ["refused"]
    assert ex.list_executions()["items"] == []


def test_the_approval_is_part_of_the_plan_and_its_digest(home, monkeypatch):
    seen = []

    def backend(name, approval):
        seen.append(approval)
        return _StubBackend()

    monkeypatch.setattr(ex, "_backend", backend)
    monkeypatch.setenv(ex.APPROVAL_ENV, "server-approval")
    from_env = ex.plan_workflow("pipeline1", _config(home))
    named = ex.plan_workflow("pipeline1", _config(home), approval="run-42")
    assert from_env["approval"] == "server-approval" and named["approval"] == "run-42"
    ex.submit_workflow(named["plan_id"], named["digest"])
    assert seen == ["run-42"]
    assert ex.list_executions()["items"][0]["approval"] == "run-42"


# -- cancel, resume, logs ----------------------------------------------------------------

def test_cancel_needs_its_own_id_and_its_own_handle(home, monkeypatch):
    monkeypatch.setattr(ex, "_backend", lambda name, approval: _StubBackend())
    plan = ex.plan_workflow("pipeline1", _config(home))
    run = ex.submit_workflow(plan["plan_id"], plan["digest"])
    with pytest.raises(ToolInputError, match="confirm must repeat"):
        ex.cancel_execution(run["execution_id"], "yes")
    ex._HANDLES.clear()  # as after a restart, or for a run another server submitted
    with pytest.raises(ToolInputError, match="did not submit"):
        ex.cancel_execution(run["execution_id"], run["execution_id"])
    assert "cancel_by_job_id" not in {function.__name__ for function, _ in ex.EXECUTION_TOOLS}


def test_cancel_refuses_a_record_of_another_requester(home, monkeypatch):
    monkeypatch.setattr(ex, "_backend", lambda name, approval: _StubBackend())
    plan = ex.plan_workflow("pipeline1", _config(home))
    run = ex.submit_workflow(plan["plan_id"], plan["digest"])
    ex._write("UPDATE executions SET requester = 'someone-else' WHERE execution_id = ?", (run["execution_id"],))
    with pytest.raises(ToolInputError, match="did not submit"):
        ex.cancel_execution(run["execution_id"], run["execution_id"])


def test_resume_reruns_the_plan_of_an_ended_execution_once(home, monkeypatch):
    backend = _StubBackend(ExecutionResult(returncode=1, job_id="1"))
    monkeypatch.setattr(ex, "_backend", lambda name, approval: backend)
    plan = ex.plan_workflow("pipeline1", _config(home))
    run = ex.submit_workflow(plan["plan_id"], plan["digest"])
    assert ex.get_execution_status(run["execution_id"])["state"] == "failed"
    with pytest.raises(ToolInputError, match="confirm_digest does not match"):
        ex.resume_workflow(run["execution_id"], "0" * 16)
    again = ex.resume_workflow(run["execution_id"], plan["digest"])
    assert again["plan_id"] == plan["plan_id"] and len(backend.requests) == 2
    record = ex.get_execution_provenance(again["execution_id"])["execution"]
    assert record["parent"] == run["execution_id"]
    with pytest.raises(ToolInputError, match="already resumed"):
        ex.resume_workflow(run["execution_id"], plan["digest"])


def test_resume_refuses_an_execution_this_server_cannot_follow(home, monkeypatch):
    monkeypatch.setattr(ex, "_backend", lambda name, approval: _StubBackend())
    plan = ex.plan_workflow("pipeline1", _config(home))
    run = ex.submit_workflow(plan["plan_id"], plan["digest"])
    ex._HANDLES.clear()
    assert ex.get_execution_status(run["execution_id"])["state"] == "unknown"
    with pytest.raises(ToolInputError, match="only an ended execution"):
        ex.resume_workflow(run["execution_id"], plan["digest"])


def test_logs_and_failures_come_from_the_run_log(home, monkeypatch):
    monkeypatch.setattr(ex, "_backend", lambda name, approval: _StubBackend(ExecutionResult(returncode=1)))
    plan = ex.plan_workflow("pipeline1", _config(home))
    run = ex.submit_workflow(plan["plan_id"], plan["digest"])
    log = home / "executions" / run["execution_id"] / "snakemake.log"
    log.write_text("[Tue Nov  3 12:00:00 2026]\nrule generate_diagnostics_ods:\n    jobid: 2\n"
                   "    wildcards: shot=39915\n[Tue Nov  3 12:01:00 2026]\nError in rule generate_diagnostics_ods:\n"
                   "    jobid: 2\n    wildcards: shot=39915\nExiting because a job execution failed.\nWorkflowError:\n"
                   "At least one job did not complete successfully.\n")
    assert ex.get_execution_logs(run["execution_id"], lines=3)["total_lines"] == 11
    failures = ex.inspect_failures(run["execution_id"])
    assert failures["failed_jobs"] == [{"rule": "generate_diagnostics_ods", "wildcards": "shot=39915"}]
    assert failures["run_finished"] is True


# -- cold-review findings: argv and shell injection, launch bookkeeping ----------------------

@pytest.mark.parametrize("rule", ["--config=efit={executable: /tmp/x} #", "-n", "a b", "no_such_rule"])
def test_resource_profile_keys_cannot_become_snakemake_options(home, rule):
    result = ex.validate_workflow_config("pipeline1", _config(home, resource_profile={rule: {"threads": 1}}))
    assert not result["valid"], rule
    with pytest.raises(ToolInputError, match="invalid config"):
        ex.plan_workflow("pipeline1", _config(home, resource_profile={rule: {"threads": 1}}))


@pytest.mark.parametrize("value", [0, -1, True, "4", 1.5])
def test_resource_profile_values_are_positive_integers(home, value):
    result = ex.validate_workflow_config("pipeline1", _config(home, resource_profile={"run_chease": {"mem_mb": value}}))
    assert not result["valid"], value


def test_a_known_rule_profile_is_accepted(home):
    assert ex.validate_workflow_config("pipeline1", _config(home, resource_profile={"run_chease": {"mem_mb": 4000}}))[
        "valid"]


@pytest.mark.parametrize("suffix", ["x;touch PWN;#", "`id>PWN`", "a b", "x|y", "x&y", "x\ny", "x'y", 'x"y'])
def test_shell_metacharacters_in_paths_are_refused(home, suffix):
    result = ex.validate_workflow_config("pipeline1", {"base_dir": str(home / suffix), "shots": [1]})
    assert not result["valid"], suffix


def test_lineage_keys_must_name_known_values(home):
    result = ex.validate_workflow_config("pipeline1", _config(home, equilibrium_family="nonsense"))
    assert any("equilibrium_family" in p for p in result["problems"])
    result = ex.validate_workflow_config("pipeline1", _config(home, refinement="nonsense"))
    assert any("refinement" in p for p in result["problems"])


def test_a_launched_run_that_cannot_be_recorded_keeps_its_plan_claimed(home, monkeypatch):
    backend = _StubBackend()
    monkeypatch.setattr(ex, "_backend", lambda name, approval: backend)
    plan = ex.plan_workflow("pipeline1", _config(home))
    real_write = ex._write

    def failing_insert(sql, parameters=()):
        if sql.startswith("INSERT INTO executions"):
            raise RuntimeError("database is locked")
        return real_write(sql, parameters)

    monkeypatch.setattr(ex, "_write", failing_insert)
    with pytest.raises(RuntimeError, match="locked"):
        ex.submit_workflow(plan["plan_id"], plan["digest"])
    monkeypatch.setattr(ex, "_write", real_write)
    with pytest.raises(ToolInputError, match="already submitted"):
        ex.submit_workflow(plan["plan_id"], plan["digest"])
    assert len(backend.requests) == 1


def test_a_run_does_not_read_the_servers_stdin(home, monkeypatch):
    backend = _StubBackend()
    monkeypatch.setattr(ex, "_backend", lambda name, approval: backend)
    plan = ex.plan_workflow("pipeline1", _config(home))
    ex.submit_workflow(plan["plan_id"], plan["digest"])
    assert backend.requests[0].stdin == ""


def test_benchmark_labels_and_lane_count(home):
    with pytest.raises(ToolInputError, match="at most"):
        ex.get_benchmark_report([str(home)] * (ex.MAX_LANES + 1))
    lane = home / "a=b"
    lane.mkdir(parents=True)
    report = ex.get_benchmark_report([str(lane), f"c1={lane}"])
    assert set(report["rules"]) == {str(lane).replace(str(Path.home()), "~"), "c1"}
