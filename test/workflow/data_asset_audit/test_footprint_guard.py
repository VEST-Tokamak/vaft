"""workflow/data_asset_audit/footprint_guard.py on synthetic repositories (#207).

Every test builds a throwaway Git repository, commits a base, applies one
change and judges ``base..head`` (or the staged index). The threshold is
lowered to 1,000 bytes so the fixtures stay small; the rules are the same.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "workflow" / "data_asset_audit" / "footprint_guard.py"
T = 1_000  # threshold used by these tests

LFS_POINTER = (
    "version https://git-lfs.github.com/spec/v1\n"
    "oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n"
    "size 12345\n"
)


@pytest.fixture(scope="module")
def guard():
    spec = importlib.util.spec_from_file_location("footprint_guard", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class Repo:
    def __init__(self, root: Path):
        self.root = root
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(
            GIT_AUTHOR_NAME="t",
            GIT_AUTHOR_EMAIL="t@example.invalid",
            GIT_COMMITTER_NAME="t",
            GIT_COMMITTER_EMAIL="t@example.invalid",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
        )
        self.env = env
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=self.root,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def write(self, path: str, data: bytes | str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data.encode() if isinstance(data, str) else data)

    def mv(self, src: str, dst: str) -> None:
        (self.root / dst).parent.mkdir(parents=True, exist_ok=True)
        self.git("mv", src, dst)

    def commit(self, message: str = "c") -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")


def text(n: int, seed: str = "x") -> str:
    """``n`` bytes of incompressible-enough, distinct text."""
    line = (seed * 63)[:63] + "\n"
    body = (line * (n // 64 + 1))[:n]
    return body


@pytest.fixture
def repo(tmp_path):
    r = Repo(tmp_path)
    r.write("README.md", "base\n")
    r.commit("base")
    return r


def judge(guard, repo: Repo, base: str, head: str = "HEAD"):
    return guard.judge(repo.root, base, head, threshold=T)


def rules(report) -> list[tuple[str, str]]:
    return sorted((v.rule, v.path) for v in report.violations)


def allowlist(repo: Repo, files=(), directories=()) -> None:
    repo.write(
        "workflow/data_asset_audit/footprint_allowlist.json",
        json.dumps({"files": list(files), "directories": list(directories)}),
    )


# ------------------------------------------------------------------ large-blob


def test_small_change_passes(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    repo.write("a/small.txt", text(500))
    repo.commit()
    report = judge(guard, repo, base)
    assert report.ok and report.changes == 1


def test_large_new_file_fails(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    repo.write("data/big.bin", text(T))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("large-blob", "data/big.bin")]


def test_regenerating_tracked_large_file_fails(guard, repo):
    """Legacy debt is fine until it is touched: a regeneration stores a new blob."""
    repo.write("data/sample.json", text(2 * T, "a"))
    base = repo.commit()
    report = judge(guard, repo, repo.git("rev-parse", "HEAD~1"))
    assert rules(report) == [("large-blob", "data/sample.json")]  # its own PR
    # an unrelated later PR passes despite the debt
    repo.write("other.txt", "unrelated\n")
    repo.commit()
    assert judge(guard, repo, base).ok
    # regenerating it, even at the same size, is judged again
    repo.write("data/sample.json", text(2 * T, "b"))
    head = repo.commit()
    assert rules(judge(guard, repo, base, head)) == [("large-blob", "data/sample.json")]


def test_growth_past_threshold_of_tracked_file_fails(guard, repo):
    repo.write("data/grow.csv", text(T - 100))
    base = repo.commit()
    repo.write("data/grow.csv", text(T + 100))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("large-blob", "data/grow.csv")]


def test_allow_list_admits_up_to_max_bytes(guard, repo):
    allowlist(
        repo,
        files=[
            {"path": "data/ok.nc", "max_bytes": 2 * T, "reason": "r", "issue": "#1"}
        ],
    )
    base = repo.commit()
    repo.write("data/ok.nc", text(2 * T))
    repo.commit()
    assert judge(guard, repo, base).ok
    repo.write("data/ok.nc", text(2 * T + 1, "y"))
    repo.commit()
    report = judge(guard, repo, base)
    assert rules(report) == [("large-blob", "data/ok.nc")]
    assert "max_bytes" in report.violations[0].message


def test_allow_list_read_from_head_and_edit_is_noticed(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    allowlist(
        repo,
        files=[
            {"path": "data/new.nc", "max_bytes": 2 * T, "reason": "r", "issue": "#1"}
        ],
    )
    repo.write("data/new.nc", text(2 * T))
    repo.commit()
    report = judge(guard, repo, base)
    assert report.ok
    assert any("footprint_allowlist.json" in n for n in report.notices)


def test_allow_list_is_exact_path(guard, repo):
    allowlist(
        repo,
        files=[
            {"path": "data/ok.nc", "max_bytes": 2 * T, "reason": "r", "issue": "#1"}
        ],
    )
    base = repo.commit()
    repo.write("data/sub/ok.nc", text(2 * T))
    repo.commit()
    assert ("large-blob", "data/sub/ok.nc") in rules(judge(guard, repo, base))


# --------------------------------------------------------- renames, deletions


def test_pure_rename_of_large_file_passes(guard, repo):
    repo.write("old/big.h5", text(3 * T))
    base = repo.commit()
    repo.mv("old/big.h5", "new/big.h5")
    repo.commit()
    report = judge(guard, repo, base)
    assert report.ok, rules(report)


def test_rename_with_edit_is_judged_as_new_content(guard, repo):
    repo.write("old/big.txt", text(3 * T))
    base = repo.commit()
    repo.mv("old/big.txt", "new/big.txt")
    repo.write("new/big.txt", text(3 * T) + "one more line\n")
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("large-blob", "new/big.txt")]


def test_deletion_always_passes(guard, repo):
    repo.write("vaft/data/legacy/raw.h5", b"\x89HDF\r\n\x1a\n" + b"\0" * (3 * T))
    repo.write("data/big.bin", text(3 * T))
    base = repo.commit()
    repo.git("rm", "-q", "vaft/data/legacy/raw.h5", "data/big.bin")
    repo.commit()
    assert judge(guard, repo, base).ok


# ------------------------------------------------------------------------ LFS


def test_new_lfs_pointer_fails(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    repo.write("tables/rv.ddd", LFS_POINTER)
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("lfs-pointer", "tables/rv.ddd")]


def test_modified_lfs_pointer_fails_and_rename_passes(guard, repo):
    repo.write("tables/rv.ddd", LFS_POINTER)
    base = repo.commit()
    repo.mv("tables/rv.ddd", "tables/moved.ddd")
    mid = repo.commit()
    assert judge(guard, repo, base, mid).ok
    repo.write("tables/moved.ddd", LFS_POINTER.replace("12345", "99999"))
    repo.commit()
    assert rules(judge(guard, repo, mid)) == [("lfs-pointer", "tables/moved.ddd")]


def test_text_that_mentions_lfs_is_not_a_pointer(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    repo.write("docs/lfs.md", "We used " + LFS_POINTER)
    repo.commit()
    assert judge(guard, repo, base).ok


def test_new_lfs_rule_fails_existing_and_removed_pass(guard, repo):
    repo.write(".gitattributes", "*.ddd filter=lfs diff=lfs merge=lfs -text\n")
    base = repo.commit()
    repo.write(
        ".gitattributes",
        "*.ddd filter=lfs diff=lfs merge=lfs -text\n*.sh text eol=lf\n",
    )
    mid = repo.commit()
    assert judge(guard, repo, base, mid).ok  # unchanged LFS rule, non-LFS addition
    repo.write(".gitattributes", "*.sh text eol=lf\n")
    after_removal = repo.commit()
    assert judge(guard, repo, mid, after_removal).ok
    repo.write(
        ".gitattributes",
        "*.sh text eol=lf\n*.h5  filter=lfs diff=lfs merge=lfs -text\n",
    )
    repo.write("sub/.gitattributes", "# comment filter=lfs\n*.nc filter=lfs -text\n")
    repo.commit()
    assert rules(judge(guard, repo, after_removal)) == [
        ("lfs-rule", ".gitattributes"),
        ("lfs-rule", "sub/.gitattributes"),
    ]


# ------------------------------------------------------------ directory growth


def test_many_small_files_in_one_directory_fail(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    for i in range(6):
        repo.write(f"out/run/part{i}.csv", text(T // 5, str(i)))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("directory-growth", "out/run/")]


def test_growth_spread_over_subdirectories_reports_common_parent(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    for i in range(6):
        repo.write(f"results/case{i}/x.csv", text(T // 5, str(i)))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("directory-growth", "results/")]


def test_directory_growth_is_net_of_deletions(guard, repo):
    for i in range(6):
        repo.write(f"out/old{i}.csv", text(T // 5, str(i)))
    base = repo.commit()
    for i in range(6):
        repo.git("rm", "-q", f"out/old{i}.csv")
        repo.write(f"out/new{i}.csv", text(T // 5, chr(97 + i)))
    repo.commit()
    assert judge(guard, repo, base).ok


def test_directory_allow_list_budget(guard, repo):
    allowlist(
        repo,
        directories=[
            {
                "path": "fixtures/kinetic",
                "max_growth_bytes": 2 * T,
                "reason": "r",
                "issue": "#1",
            }
        ],
    )
    base = repo.commit()
    for i in range(6):
        repo.write(f"fixtures/kinetic/f{i}.txt", text(T // 5, str(i)))
    mid = repo.commit()
    assert judge(guard, repo, base, mid).ok
    for i in range(6, 16):
        repo.write(f"fixtures/kinetic/f{i}.txt", text(T // 5, str(i)))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [
        ("directory-growth", "fixtures/kinetic/")
    ]


def test_large_blob_not_reported_twice(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    repo.write("d/big.csv", text(2 * T))
    repo.write("d/small.csv", text(100))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("large-blob", "d/big.csv")]


# -------------------------------------------------------------------- legacy


REGISTRY = "docs/architecture/data_assets/legacy_registry.json"


def _resource(path: str, max_bytes: int = 300) -> dict:
    return {"path": path, "role": "runtime_resource", "retention": "keep_in_git", "max_bytes": max_bytes}


def legacy_registry(repo: Repo, *extra: dict) -> None:
    """The #2598 registry shape (generated by legacy_registry.py), minimal."""
    repo.write(
        REGISTRY,
        json.dumps(
            {
                "directory": "vaft/data/legacy",
                "limits": {"retained_file_bytes": 5242880, "retained_roles": ["runtime_resource"]},
                "files": [
                    _resource("vaft/data/legacy/table.csv"),
                    _resource("vaft/data/legacy/blob.dat"),
                    {
                        "path": "vaft/data/legacy/digitizer_1_2.csv",
                        "role": "raw_acquisition",
                        "retention": "migrate_release",
                    },
                    *extra,
                ],
            }
        ),
    )


def test_legacy_registered_text_resource_passes(guard, repo):
    legacy_registry(repo)
    base = repo.commit()
    repo.write("vaft/data/legacy/table.csv", "a,b\n1,2\n")
    repo.commit()
    assert judge(guard, repo, base).ok


def test_legacy_unregistered_text_fails_regardless_of_extension(guard, repo):
    legacy_registry(repo)
    base = repo.commit()
    repo.write("vaft/data/legacy/notes.txt", "tiny\n")
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("legacy", "vaft/data/legacy/notes.txt")]


def test_legacy_registered_dataset_rejected_even_as_small_text(guard, repo):
    legacy_registry(repo)
    repo.write("vaft/data/legacy/digitizer_1_2.csv", "t,v\n0,1\n")
    base = repo.commit()
    repo.write("vaft/data/legacy/digitizer_1_2.csv", "t,v\n0,1\n1,2\n")
    repo.commit()
    report = judge(guard, repo, base)
    assert rules(report) == [("legacy", "vaft/data/legacy/digitizer_1_2.csv")]
    assert "raw_acquisition" in report.violations[0].message


def test_legacy_binary_under_registered_name_fails(guard, repo):
    legacy_registry(repo)
    base = repo.commit()
    repo.write("vaft/data/legacy/blob.dat", b"\x1f\x8b\x08\x00compressed")
    repo.commit()
    report = judge(guard, repo, base)
    assert rules(report) == [("legacy", "vaft/data/legacy/blob.dat")]
    assert "binary" in report.violations[0].message


def test_legacy_resource_over_max_bytes_fails(guard, repo):
    legacy_registry(repo)
    base = repo.commit()
    repo.write("vaft/data/legacy/table.csv", text(400))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("legacy", "vaft/data/legacy/table.csv")]


def test_legacy_rule_scoped_to_repository_directory(guard, repo):
    """A FileDB-like legacy layout elsewhere is not the repository fixture directory."""
    legacy_registry(repo)
    base = repo.commit()
    repo.write("filedb/legacy/45531/raw.bin", b"\0\1\2")
    repo.commit()
    assert judge(guard, repo, base).ok


def test_rename_into_legacy_is_judged(guard, repo):
    legacy_registry(repo)
    repo.write("elsewhere/frame.png", b"\x89PNG\r\n\x1a\n" + b"\0" * 50)
    base = repo.commit()
    repo.mv("elsewhere/frame.png", "vaft/data/legacy/frame.png")
    repo.commit()
    # A pure rename adds no bytes to history, but it does put an unregistered
    # binary into the legacy directory.
    assert rules(judge(guard, repo, base)) == [("legacy", "vaft/data/legacy/frame.png")]


# ----------------------------------------------------------- modes and CLI


def test_merge_base_ignores_base_branch_progress(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    repo.git("checkout", "-q", "-b", "feature")
    repo.write("f.txt", "feature\n")
    repo.commit()
    repo.git("checkout", "-q", "main")
    repo.write("main_big.bin", text(3 * T))
    repo.commit()
    report = judge(guard, repo, "main", "feature")
    assert report.ok and report.changes == 1 and report.base == base


def test_staged_mode(guard, repo):
    repo.write("staged/big.bin", text(2 * T))
    repo.git("add", "staged/big.bin")
    report = guard.judge(repo.root, None, None, threshold=T)
    assert rules(report) == [("large-blob", "staged/big.bin")]
    assert report.head == "index"


def test_staged_mode_in_empty_repository(guard, tmp_path):
    r = Repo(tmp_path)
    r.write("a.txt", "x\n")
    r.git("add", "a.txt")
    assert guard.judge(r.root, None, None, threshold=T).ok


def test_cli_exit_codes(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    repo.write("big.bin", text(2 * T))
    repo.commit()
    run = [
        sys.executable,
        str(SCRIPT),
        "--repo",
        str(repo.root),
        "--threshold-bytes",
        str(T),
    ]
    ok = subprocess.run(
        [*run, "--base", "HEAD", "--head", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr
    bad = subprocess.run(
        [*run, "--base", base, "--head", "HEAD", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 1
    assert json.loads(bad.stdout)["violations"][0]["rule"] == "large-blob"
    err = subprocess.run(
        [*run, "--base", "no-such-ref", "--head", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert err.returncode == 2


def test_committed_registries_are_well_formed(guard):
    allow = json.loads((REPO_ROOT / guard.ALLOWLIST_PATH).read_text())
    for entry in allow["files"]:
        assert {"path", "max_bytes", "reason", "issue"} <= entry.keys()
    for entry in allow["directories"]:
        assert {"path", "max_growth_bytes", "reason", "issue"} <= entry.keys()
    registry = json.loads((REPO_ROOT / guard.LEGACY_REGISTRY_PATH).read_text())
    assert guard._norm_dir(registry["directory"]) == guard.LEGACY_DIR
    resources, datasets = guard.legacy_roles(registry)
    assert resources and datasets and not set(resources) & set(datasets)
    for path, entry in resources.items():
        assert {"path", "role", "retention", "max_bytes", "lineage"} <= entry.keys()
        assert path.startswith(guard.LEGACY_DIR)
    assert not (REPO_ROOT / "workflow/data_asset_audit/legacy_text_registry.json").exists()


# ------------------------------------------------- cold-review edge cases


def test_mode_only_change_is_not_new_content(guard, repo):
    repo.write("data/big.bin", text(3 * T))
    legacy_registry(repo)
    repo.write("vaft/data/legacy/digitizer_1_2.csv", "t,v\n0,1\n")
    base = repo.commit()
    repo.git(
        "update-index",
        "--chmod=+x",
        "data/big.bin",
        "vaft/data/legacy/digitizer_1_2.csv",
    )
    repo.git("commit", "-q", "-m", "chmod")
    report = judge(guard, repo, base)
    assert report.changes == 2 and report.ok, rules(report)


@pytest.mark.skipif(
    sys.platform == "win32", reason="symlinks need a privilege on Windows"
)
def test_type_change_symlink_to_large_file_is_judged(guard, repo):
    os.symlink("README.md", repo.root / "link")
    base = repo.commit()
    (repo.root / "link").unlink()
    repo.write("link", text(2 * T))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("large-blob", "link")]


def test_submodule_in_legacy_fails_elsewhere_passes(guard, repo):
    legacy_registry(repo)
    base = repo.commit()
    commit = repo.git("rev-parse", "HEAD")
    for path in ("vaft/data/legacy/sub", "external/sub"):
        repo.git("update-index", "--add", "--cacheinfo", f"160000,{commit},{path}")
    repo.git("commit", "-q", "-m", "gitlinks")
    assert rules(judge(guard, repo, base)) == [("legacy", "vaft/data/legacy/sub")]


def test_unusual_file_names(guard, repo):
    legacy_registry(repo)
    base = repo.commit()
    # Windows forbids newlines in file names.
    separator = " " if sys.platform == "win32" else "\n"
    name = f"vaft/data/legacy/new{separator}line é.txt"
    repo.write(name, "x\n")
    repo.write("data/é space/big.bin", text(2 * T))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [
        ("large-blob", "data/é space/big.bin"),
        ("legacy", name),
    ]


def test_parse_raw_preserves_newline_in_unicode_path(guard):
    name = "vaft/data/legacy/new\nline é.txt"
    sha = "a" * 40
    raw = f":000000 100644 {guard.ZERO_SHA} {sha} A\0{name}\0".encode("utf-8")
    assert guard._parse_raw(raw) == [guard.Change("A", name, None, None, sha)]


def test_gitattributes_moved_to_another_directory_rescopes_its_rules(guard, repo):
    repo.write("a/.gitattributes", "*.nc filter=lfs -text\n")
    base = repo.commit()
    repo.mv("a/.gitattributes", "b/.gitattributes")
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("lfs-rule", "b/.gitattributes")]


def test_registry_cannot_redirect_the_legacy_rule(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    repo.write(
        REGISTRY,
        json.dumps({"directory": "elsewhere/", "files": []}),
    )
    repo.write("vaft/data/legacy/frame.png", b"\x89PNG\r\n\x1a\n\0")
    repo.commit()
    assert sorted(rules(judge(guard, repo, base))) == [
        ("legacy", REGISTRY),
        ("legacy", "vaft/data/legacy/frame.png"),
    ]


def test_legacy_lfs_spec_line_is_a_pointer(guard, repo):
    base = repo.git("rev-parse", "HEAD")
    repo.write("t.ddd", LFS_POINTER.replace("git-lfs.github.com", "hawser.github.com"))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("lfs-pointer", "t.ddd")]


def test_no_merge_base_is_an_error(guard, repo):
    repo.git("checkout", "-q", "--orphan", "other")
    repo.write("o.txt", "o\n")
    repo.commit()
    with pytest.raises(guard.GuardError, match="no merge base"):
        judge(guard, repo, "main", "other")


def test_shallow_clone_with_parent_base(guard, repo, tmp_path_factory):
    """CI's case: a two-commit fetch of a merge commit, judged against HEAD^1."""
    repo.write("x.txt", "1\n")
    repo.commit()
    repo.write("big.bin", text(2 * T))
    repo.commit()
    clone = tmp_path_factory.mktemp("shallow")
    subprocess.run(
        ["git", "clone", "-q", "--depth", "2", f"file://{repo.root}", str(clone)],
        env=repo.env,
        check=True,
        capture_output=True,
    )
    report = guard.judge(clone, "HEAD^1", "HEAD", threshold=T)
    assert rules(report) == [("large-blob", "big.bin")] and report.changes == 1


# ------------------------------------------- notebook budget delegation (#2597)


def test_notebook_defers_to_the_notebook_budget_when_present(guard, repo):
    repo.write("notebooks/atlas.ipynb", text(2 * T, "a"))
    repo.write("docs/other.ipynb", text(2 * T, "a"))
    base = repo.commit()
    repo.write("notebooks/atlas.ipynb", text(2 * T, "b"))
    repo.write("docs/other.ipynb", text(2 * T, "b"))
    without = repo.commit()
    # No budget module in the head tree: the 5 MB rule applies to notebooks too.
    assert rules(judge(guard, repo, base, without)) == [
        ("large-blob", "docs/other.ipynb"),
        ("large-blob", "notebooks/atlas.ipynb"),
    ]
    repo.write("notebooks/_clean_outputs.py", "NOTEBOOK_BUDGET_BYTES = 3_000_000\n")
    repo.commit()
    report = judge(guard, repo, base)
    # Only notebooks/**/*.ipynb are the budget's; other notebooks stay here.
    assert rules(report) == [("large-blob", "docs/other.ipynb")]
    assert any("notebook output budget" in n for n in report.notices)


def test_delegated_notebook_still_counts_for_directory_growth(guard, repo):
    repo.write("notebooks/_clean_outputs.py", "NOTEBOOK_BUDGET_BYTES = 3_000_000\n")
    base = repo.commit()
    repo.write("notebooks/new_big.ipynb", text(2 * T))
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("directory-growth", "notebooks/")]


def test_legacy_role_outside_retained_roles_is_a_dataset(guard, repo):
    """keep_in_git alone is not enough: the role must be one the policy retains."""
    legacy_registry(
        repo,
        {"path": "vaft/data/legacy/fixture.csv", "role": "minimal_fixture",
         "retention": "keep_in_git", "max_bytes": 300},
    )
    base = repo.commit()
    repo.write("vaft/data/legacy/fixture.csv", "a\n1\n")
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("legacy", "vaft/data/legacy/fixture.csv")]


def test_legacy_resource_without_max_bytes_fails(guard, repo):
    entry = _resource("vaft/data/legacy/nolimit.csv")
    del entry["max_bytes"]
    legacy_registry(repo, entry)
    base = repo.commit()
    repo.write("vaft/data/legacy/nolimit.csv", "a\n")
    repo.commit()
    assert rules(judge(guard, repo, base)) == [("legacy", "vaft/data/legacy/nolimit.csv")]


def test_committed_registry_retains_exactly_the_runtime_resources(guard):
    """The real registry: only the four #2598 runtime text resources may be edited."""
    registry = json.loads((REPO_ROOT / guard.LEGACY_REGISTRY_PATH).read_text())
    resources, datasets = guard.legacy_roles(registry)
    assert sorted(resources) == [
        "vaft/data/legacy/diagnostic-trigger-settings.yaml",
        "vaft/data/legacy/langmuir_probe_positions.csv",
        "vaft/data/legacy/sql_table.txt",
        "vaft/data/legacy/sxr_te_ratio_be_al.csv",
    ]
    assert "vaft/data/legacy/digitizer_22577_45531.csv" in datasets
    assert "vaft/data/legacy/39915_bmp.txt" in datasets
