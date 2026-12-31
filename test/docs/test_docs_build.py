"""Unit tests for ``docs/build.py``.

The parts that need Ruby and Jekyll live in ``test_docs_site.py`` and skip
without them.  What is covered here is everything that decides whether the
published site is correct and whether a failure can damage anything:
composition, the composed-tree invariants, provenance, and the publish step.

Publishing is exercised against a real git repository created in ``tmp_path``.
That is offline, takes well under a second, and is the only way to prove the
properties that matter -- that a publish is exactly one commit on the previous
tip, that a concurrent publish is refused rather than forced, and that nothing
outside the temporary directory is touched.
"""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "docs" / "build.py"

pytestmark = pytest.mark.skipif(not BUILD.is_file(), reason="this branch has no docs/build.py")


@pytest.fixture(scope="module")
def build():
    """Load docs/build.py by path; it is a script, not an installed module."""
    spec = importlib.util.spec_from_file_location("vaft_docs_build", BUILD)
    module = importlib.util.module_from_spec(spec)
    # Registered before execution: build.py uses `from __future__ import
    # annotations`, and dataclasses resolves those string annotations through
    # sys.modules[cls.__module__].
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# synthetic tracks
# --------------------------------------------------------------------------

STABLE_PAGE = """<!DOCTYPE html><html><head><title>Stable</title></head>
<body><a href="/vaft/guide/">guide</a><img src="/vaft/assets/x.png"></body></html>
"""

DEVELOP_PAGE = """<!DOCTYPE html><html><head><meta name="robots" content="noindex, nofollow">
<title>Development</title></head>
<body><a href="/vaft/develop/guide/">guide</a></body></html>
"""


def _track(build, name, tmp_path, commit):
    spec = build.TRACKS[name]
    site = tmp_path / f"site-{name}"
    (site / "guide").mkdir(parents=True)
    page = STABLE_PAGE if name == "stable" else DEVELOP_PAGE
    (site / "index.html").write_text(page, encoding="utf-8")
    (site / "guide" / "index.html").write_text(page, encoding="utf-8")
    if name == "stable":
        (site / "assets").mkdir()
        (site / "assets" / "x.png").write_bytes(b"\x89PNG")
    return build.Track(
        spec=spec,
        ref=spec.default_ref,
        commit=commit,
        commit_date="2026-01-01T00:00:00+00:00",
        root=tmp_path / f"src-{name}",
        site=site,
        vaft_version="0.6.0",
        pages=2,
        outputs=["_data/vest_diagnostics.yml"],
    )


@pytest.fixture
def tracks(build, tmp_path):
    return [
        _track(build, "stable", tmp_path, "a" * 40),
        _track(build, "development", tmp_path, "b" * 40),
    ]


@pytest.fixture
def composed(build, tracks, tmp_path):
    return build.compose(tracks, tmp_path / "composed")


# --------------------------------------------------------------------------
# composition
# --------------------------------------------------------------------------


def test_compose_puts_the_stable_track_at_the_root_and_develop_beneath_it(composed):
    assert (composed / "index.html").is_file()
    assert (composed / "develop" / "index.html").is_file()
    assert "Stable" in (composed / "index.html").read_text(encoding="utf-8")
    assert "Development" in (composed / "develop" / "index.html").read_text(encoding="utf-8")


def test_compose_writes_the_files_that_make_the_branch_publishable(composed):
    assert (composed / ".nojekyll").is_file(), "without it Pages would try to build the output"
    assert (composed / "provenance.yml").is_file()
    readme = (composed / "README.md").read_text(encoding="utf-8")
    assert "generated output" in readme and "docs/" in readme


def test_provenance_names_both_tracks_and_their_commits(composed, tracks):
    recorded = yaml.safe_load((composed / "provenance.yml").read_text(encoding="utf-8"))["tracks"]
    assert recorded["stable"]["commit"] == "a" * 40
    assert recorded["development"]["commit"] == "b" * 40
    assert recorded["stable"]["prefix"] == "/"
    assert recorded["development"]["prefix"] == "/develop/"
    assert recorded["development"]["baseurl"] == "/vaft/develop"


def test_compose_is_repeatable(build, tracks, tmp_path):
    first = build.compose(tracks, tmp_path / "one")
    names = sorted(p.relative_to(first).as_posix() for p in first.rglob("*"))
    second = build.compose(tracks, tmp_path / "one")  # same destination, rebuilt
    assert sorted(p.relative_to(second).as_posix() for p in second.rglob("*")) == names


# --------------------------------------------------------------------------
# the composed-tree invariants, one broken thing at a time
# --------------------------------------------------------------------------


def test_a_good_tree_validates(build, composed, tracks):
    size_mib = build.validate_composed(composed, tracks)
    assert 0 < size_mib < build.MAX_SITE_MIB


def _expect_failure(build, composed, tracks, fragment):
    with pytest.raises(build.BuildError) as failure:
        build.validate_composed(composed, tracks)
    assert fragment in str(failure.value)


def test_a_missing_track_index_is_caught(build, composed, tracks):
    (composed / "develop" / "index.html").unlink()
    _expect_failure(build, composed, tracks, "no index.html")


def test_a_missing_nojekyll_is_caught(build, composed, tracks):
    (composed / ".nojekyll").unlink()
    _expect_failure(build, composed, tracks, "missing .nojekyll")


def test_provenance_that_disagrees_with_the_build_is_caught(build, composed, tracks):
    data = yaml.safe_load((composed / "provenance.yml").read_text(encoding="utf-8"))
    data["tracks"]["development"]["commit"] = "f" * 40
    (composed / "provenance.yml").write_text(yaml.safe_dump(data), encoding="utf-8")
    _expect_failure(build, composed, tracks, "provenance.yml records")


def test_a_dangling_absolute_link_is_caught(build, composed, tracks):
    page = composed / "index.html"
    page.write_text(page.read_text(encoding="utf-8").replace("/vaft/guide/", "/vaft/gone/"), encoding="utf-8")
    _expect_failure(build, composed, tracks, "unresolved link")


def test_a_development_page_without_noindex_is_caught(build, composed, tracks):
    page = composed / "develop" / "index.html"
    page.write_text(page.read_text(encoding="utf-8").replace('<meta name="robots" content="noindex, nofollow">', ""), encoding="utf-8")
    _expect_failure(build, composed, tracks, "development page without noindex")


def test_a_stable_page_carrying_noindex_is_caught(build, composed, tracks):
    page = composed / "index.html"
    page.write_text(page.read_text(encoding="utf-8").replace("<head>", '<head><meta name="robots" content="noindex">'), encoding="utf-8")
    _expect_failure(build, composed, tracks, "stable page carries noindex")


def test_a_stable_page_linking_into_the_development_track_is_caught(build, composed, tracks):
    page = composed / "index.html"
    page.write_text(page.read_text(encoding="utf-8").replace('href="/vaft/guide/"', 'href="/vaft/develop/guide/"'), encoding="utf-8")
    _expect_failure(build, composed, tracks, "links into the development track")


@pytest.mark.parametrize("leaked", ["Gemfile", "package.json", "build.py", "generators.yml"])
def test_leaked_tooling_is_caught(build, composed, tracks, leaked):
    (composed / leaked).write_text("x", encoding="utf-8")
    _expect_failure(build, composed, tracks, "tooling leaked")


def test_an_oversized_tree_is_caught(build, composed, tracks, monkeypatch):
    monkeypatch.setattr(build, "MAX_SITE_MIB", 0)
    _expect_failure(build, composed, tracks, "over the")


# --------------------------------------------------------------------------
# particle-motion artifacts against each track's own manifest (#2117, #2132)
# --------------------------------------------------------------------------

PM = Path("assets") / "particle-motion"
PM_MEDIA = {"orbit.gif": b"GIF89a-orbit-frames", "orbit.gif.json": b'{"frames": 12}'}


def _write_manifest(track, data):
    path = track.root / "docs" / PM / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _artifacts(media):
    return {
        name: {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body), "kind": "render"}
        for name, body in media.items()
    }


@pytest.fixture
def pm_tracks(build, tmp_path):
    """Stable carries a schema-2 manifest with no artifacts table; develop declares its media."""
    stable = _track(build, "stable", tmp_path, "a" * 40)
    develop = _track(build, "development", tmp_path, "b" * 40)
    for track in (stable, develop):
        (track.site / PM).mkdir(parents=True)
        for name, body in PM_MEDIA.items():
            (track.site / PM / name).write_bytes(body)
    _write_manifest(stable, {"schema_version": 2, "sources": []})
    _write_manifest(develop, {"schema_version": 2, "artifacts": _artifacts(PM_MEDIA)})
    return [stable, develop]


@pytest.fixture
def pm_composed(build, pm_tracks, tmp_path):
    return build.compose(pm_tracks, tmp_path / "composed-pm")


def _develop_media(tree, name="orbit.gif"):
    return tree / "develop" / PM / name


def test_legacy_and_current_particle_manifests_validate(build, pm_composed, pm_tracks):
    assert build.validate_composed(pm_composed, pm_tracks) > 0


def test_a_same_size_artifact_mutation_is_caught(build, pm_composed, pm_tracks):
    target = _develop_media(pm_composed)
    body = bytearray(target.read_bytes())
    body[-1] ^= 0x01
    target.write_bytes(bytes(body))
    _expect_failure(build, pm_composed, pm_tracks, "development: particle-motion artifact orbit.gif digest mismatch")


def test_an_artifact_size_change_is_caught(build, pm_composed, pm_tracks):
    with _develop_media(pm_composed, "orbit.gif.json").open("ab") as handle:
        handle.write(b" ")
    _expect_failure(build, pm_composed, pm_tracks, "development: particle-motion artifact orbit.gif.json size mismatch")


def test_a_missing_artifact_is_caught(build, pm_composed, pm_tracks):
    _develop_media(pm_composed).unlink()
    _expect_failure(build, pm_composed, pm_tracks, "development: particle-motion artifact orbit.gif is missing")


def test_an_artifact_under_the_wrong_track_prefix_is_caught(build, tmp_path):
    stable = _track(build, "stable", tmp_path, "a" * 40)
    develop = _track(build, "development", tmp_path, "b" * 40)
    # Develop declares the media, but only the stable build carries them.
    (stable.site / PM).mkdir(parents=True)
    for name, body in PM_MEDIA.items():
        (stable.site / PM / name).write_bytes(body)
    _write_manifest(develop, {"artifacts": _artifacts(PM_MEDIA)})
    tree = build.compose([stable, develop], tmp_path / "composed-wrong")
    _expect_failure(build, tree, [stable, develop], "is missing at develop/assets/particle-motion/orbit.gif")


@pytest.mark.parametrize(
    "artifacts, fragment",
    [
        ({}, "non-empty mapping"),
        ([], "non-empty mapping"),
        (None, "non-empty mapping"),
        ({"orbit.gif": "deadbeef"}, "orbit.gif is not a mapping"),
        ({"orbit.gif": {"sha256": "ab" * 31, "bytes": 1}}, "orbit.gif has invalid sha256"),
        ({"orbit.gif": {"sha256": "AB" * 32, "bytes": 1}}, "orbit.gif has invalid sha256"),
        ({"orbit.gif": {"sha256": "ab" * 32, "bytes": True}}, "orbit.gif has invalid bytes"),
        ({"orbit.gif": {"sha256": "ab" * 32, "bytes": -1}}, "orbit.gif has invalid bytes"),
        ({"orbit.gif": {"sha256": "ab" * 32, "bytes": "19"}}, "orbit.gif has invalid bytes"),
        ({"orbit.gif": {"sha256": "ab" * 32}}, "orbit.gif has invalid bytes"),
    ],
)
def test_malformed_artifact_metadata_is_caught(build, pm_composed, pm_tracks, artifacts, fragment):
    _write_manifest(pm_tracks[1], {"schema_version": 2, "artifacts": artifacts})
    _expect_failure(build, pm_composed, pm_tracks, "development: particle-motion manifest")
    _expect_failure(build, pm_composed, pm_tracks, fragment)


def test_an_unparseable_particle_manifest_is_caught(build, pm_composed, pm_tracks):
    (pm_tracks[1].root / "docs" / PM / "manifest.json").write_text("{not json", encoding="utf-8")
    _expect_failure(build, pm_composed, pm_tracks, "development: particle-motion manifest is unreadable")


@pytest.mark.parametrize("name", ["../index.html", "/etc/passwd", "sub/orbit.gif", "sub\\orbit.gif", "..", ".", ""])
def test_an_unsafe_artifact_name_is_refused(build, pm_composed, pm_tracks, name):
    entry = _artifacts({"x": PM_MEDIA["orbit.gif"]})["x"]
    _write_manifest(pm_tracks[1], {"artifacts": {**_artifacts(PM_MEDIA), name: entry}})
    _expect_failure(build, pm_composed, pm_tracks, "unsafe artifact name")


def test_an_artifact_symlink_escaping_the_track_is_refused(build, pm_composed, pm_tracks, tmp_path):
    outside = tmp_path / "outside.gif"
    outside.write_bytes(PM_MEDIA["orbit.gif"])  # identical bytes: only the link is wrong
    target = _develop_media(pm_composed)
    target.unlink()
    _symlink_or_skip(target, outside)
    _expect_failure(build, pm_composed, pm_tracks, "develop/assets/particle-motion/orbit.gif escapes through a symlink")


@pytest.mark.parametrize("data", [[], [{"artifacts": {}}], "artifacts", 2, None])
def test_a_particle_manifest_that_is_not_an_object_is_caught(build, pm_composed, pm_tracks, data):
    _write_manifest(pm_tracks[1], data)
    _expect_failure(build, pm_composed, pm_tracks, "development: particle-motion manifest is malformed")


def test_a_legacy_manifest_without_artifacts_is_still_not_checked(build, pm_composed, pm_tracks):
    stable = pm_tracks[0]
    _write_manifest(stable, {"schema_version": 2, "sources": []})
    assert build._particle_motion_artifact_problems(pm_composed, stable) == []


def _symlink_or_skip(link, target, *, target_is_directory=False):
    """Create a symlink; skip only when the platform or permissions refuse it."""
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (NotImplementedError, PermissionError) as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    except OSError as exc:
        # 1314: ERROR_PRIVILEGE_NOT_HELD on Windows without developer mode.
        unsupported = {getattr(errno, code) for code in ("ENOSYS", "EOPNOTSUPP", "ENOTSUP") if hasattr(errno, code)}
        if getattr(exc, "winerror", None) == 1314 or exc.errno in unsupported:
            pytest.skip(f"symlink creation unavailable: {exc}")
        raise


def test_a_track_prefix_symlinked_outside_the_composed_root_is_refused(build, pm_composed, pm_tracks, tmp_path):
    # The whole develop/ directory is moved out of the composed root and linked
    # back in; the media bytes are identical, only the location is wrong.
    outside = tmp_path / "outside-develop"
    shutil.move(str(pm_composed / "develop"), str(outside))
    _symlink_or_skip(pm_composed / "develop", outside, target_is_directory=True)
    # Exercise the track-level helper directly: other composed-tree checks are
    # not concerned with this case and may object for unrelated reasons.
    problems = build._particle_motion_artifact_problems(pm_composed, pm_tracks[1])
    assert any(
        "development: particle-motion artifact develop/assets/particle-motion/orbit.gif escapes through a symlink"
        in problem
        for problem in problems
    ), problems
    assert all("escapes through a symlink" in problem for problem in problems), problems


# --------------------------------------------------------------------------
# the command line refuses what it cannot do safely
# --------------------------------------------------------------------------


def test_publishing_a_single_track_is_refused(build, capsys):
    assert build.main(["--track", "development", "--publish"]) == build.EXIT_REFUSED
    message = capsys.readouterr().err
    assert "refusing to publish a single track" in message
    assert "would delete the other" in message


def test_the_script_never_runs_a_destructive_git_command():
    """The repository-wide promise: tooling does not discard anyone's work.

    ``git worktree add`` would have been the obvious way to get an isolated
    source tree, and it is not used, partly for this reason and partly because
    the repository already has many worktrees registered.
    """
    destructive = (r"git\s+reset", r"git\s+clean", r"git\s+checkout", r"git\s+stash", r"git\s+restore")
    source = re.sub(r"(?m)#.*$", "", BUILD.read_text(encoding="utf-8"))
    for pattern in destructive:
        assert not re.search(pattern, source), f"docs/build.py contains `{pattern}`"


def test_publishing_only_ever_forces_with_a_pinned_lease():
    """Replacing gh-pages is forced, but always leased on the tip read before the build.

    A lease with an explicit expected value is what keeps a concurrent publish
    detectable. ``git add --force`` is used and is fine: it stages the
    composed tree past docs/.gitignore. What must never appear is an
    unconditional forced push: a bare ``--force``/``-f``, ``+refspec``, or a
    lease with no expected value, which only protects against a stale fetch.
    """
    # Whole-line comments only: a trailing "#" strip would also cut string literals.
    source = re.sub(r"(?m)^\s*#.*$", "", BUILD.read_text(encoding="utf-8"))
    assert not re.search(r"""["']\+[^"']*:refs/""", source), "forced refspec"
    leases = re.findall(r"--force-with-lease[^\s\"']*", source)
    assert leases, "no leased push found in docs/build.py"
    for lease in leases:
        assert re.fullmatch(r"--force-with-lease=refs/heads/\{branch\}:\{expected_tip\}", lease), lease
    pushes = [line for line in source.splitlines() if '"push"' in line]
    assert pushes, "no push found in docs/build.py"
    for line in pushes:
        assert re.search(r"\[\"git\", \"push\", lease,", line), f"push without the pinned lease: {line.strip()}"
        assert not re.search(r"""["'](--force|-f)["']""", line), f"unconditional forced push: {line.strip()}"


# --------------------------------------------------------------------------
# source export
# --------------------------------------------------------------------------

pytest_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest_git
@pytest.mark.parametrize("name", ["stable", "development"])
def test_export_source_omits_only_legacy_efit_tables(build, tmp_path, monkeypatch, name):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    repo = tmp_path / "repo"
    repo.mkdir()
    build._git(repo, "init", "--quiet")

    keep = {
        "docs/index.md": "# Docs\n",
        "vaft/version.py": '__version__ = "1.0"\n',
        "vaft/data/efit/other.ddd": "other",
        "vaft/data/efit/rfcoil.txt": "coil",
        "vaft/data/efit/nested/ec129129.ddd": "nested",
        "vaft/data/other/rfcoil.ddd": "outside",
    }
    files = keep.copy()
    if name == "stable":  # Development already removed these tables in #2639.
        for table in ("ec129129", "ep129129", "rfcoil", "rv129129"):
            files[f"vaft/data/efit/{table}.ddd"] = "legacy"
    for relative, content in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    build._git(repo, "add", ".")
    tree = build._git(repo, "write-tree").stdout.strip()
    track = build.Track(spec=build.TRACKS[name], ref="fixture", commit=tree, commit_date="")
    (repo / "docs/index.md").write_text("uncommitted", encoding="utf-8")

    root = build.export_source(track, tmp_path / "export", repo)
    assert {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in root.rglob("*") if path.is_file()
    } == keep
    assert track.root == root and track.vaft_version == "1.0"


# --------------------------------------------------------------------------
# publishing, against a real repository
# --------------------------------------------------------------------------


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A work repository and a bare origin, isolated from the developer's git."""
    for name, value in (
        ("GIT_CONFIG_GLOBAL", os.devnull),
        ("GIT_CONFIG_SYSTEM", os.devnull),
        ("GIT_AUTHOR_NAME", "Test"), ("GIT_AUTHOR_EMAIL", "test@example.invalid"),
        ("GIT_COMMITTER_NAME", "Test"), ("GIT_COMMITTER_EMAIL", "test@example.invalid"),
    ):
        monkeypatch.setenv(name, value)

    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(origin)], check=True, capture_output=True)
    work = tmp_path / "work"
    subprocess.run(["git", "init", "-b", "main", str(work)], check=True, capture_output=True)

    def git(*args, cwd=work, check=True):
        return subprocess.run(["git", *args], cwd=str(cwd), check=check,
                              capture_output=True, text=True)

    (work / "seed.txt").write_text("seed\n", encoding="utf-8")
    git("add", "seed.txt")
    git("commit", "-m", "seed")
    git("remote", "add", "origin", str(origin))
    git("push", "-q", "origin", "main")
    # a starting point for gh-pages, standing in for the site as published today
    git("push", "-q", "origin", "main:refs/heads/gh-pages")
    return work, origin, git


@pytest_git
def test_publish_leaves_exactly_one_parentless_commit(build, sandbox, composed, tmp_path):
    work, origin, git = sandbox

    for attempt in range(2):
        before = build.remote_tip(work, "origin", "gh-pages")
        commit = build.publish(
            composed, work, before, "docs: publish site (main aaaaaaa, develop bbbbbbb)\n",
            scratch=tmp_path / f"scratch-publish-{attempt}",
        )
        log = git("log", "--format=%H %P", "gh-pages", cwd=origin).stdout.strip().splitlines()
        assert log == [commit], "gh-pages holds one commit, with no parent"
    assert git("rev-parse", "main", cwd=origin).stdout.strip(), "other branches are untouched"

    listing = git("ls-tree", "-r", "--name-only", "gh-pages", cwd=origin).stdout.split()
    assert "index.html" in listing and "develop/index.html" in listing
    assert ".nojekyll" in listing and "provenance.yml" in listing
    assert "seed.txt" not in listing, "the published tree replaces the branch wholesale"


@pytest_git
def test_a_concurrent_publish_is_reported_and_nothing_is_overwritten(build, sandbox, composed, tmp_path):
    work, origin, git = sandbox
    stale = build.remote_tip(work, "origin", "gh-pages")

    # someone else publishes while our build is running
    (work / "other.txt").write_text("other\n", encoding="utf-8")
    git("add", "other.txt")
    git("commit", "-m", "another publish")
    git("push", "-q", "origin", "HEAD:refs/heads/gh-pages")
    theirs = build.remote_tip(work, "origin", "gh-pages")
    assert theirs != stale

    with pytest.raises(build.PublishRace) as race:
        build.publish(composed, work, stale, "docs: publish\n", scratch=tmp_path / "scratch-race")
    message = str(race.value)
    assert "moved while this build was running" in message
    assert stale in message and theirs in message
    assert build.remote_tip(work, "origin", "gh-pages") == theirs, "their publish survived"


@pytest_git
def test_a_server_refusal_is_not_reported_as_a_race(build, sandbox, composed, tmp_path):
    work, origin, git = sandbox
    hook = origin / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho protected >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    tip = build.remote_tip(work, "origin", "gh-pages")

    with pytest.raises(build.BuildError) as refused:
        build.publish(composed, work, tip, "docs: publish\n", scratch=tmp_path / "scratch-refused")
    assert not isinstance(refused.value, build.PublishRace)
    assert build.remote_tip(work, "origin", "gh-pages") == tip


@pytest_git
def test_publishing_leaves_the_checkout_and_its_index_alone(build, sandbox, composed, tmp_path):
    work, origin, git = sandbox
    before_status = git("status", "--porcelain", "--untracked-files=all").stdout
    before_worktrees = git("worktree", "list").stdout

    # Read the index immediately either side of the publish and run nothing
    # else in between: `git status` refreshes the index's stat cache itself, so
    # asking git anything after publishing would rewrite the very file this is
    # checking publish did not touch.
    index = work / ".git" / "index"
    before_index = index.read_bytes() if index.exists() else None
    build.publish(composed, work, build.remote_tip(work, "origin", "gh-pages"),
                  "docs: publish\n", scratch=tmp_path / "scratch-clean")
    after_index = index.read_bytes() if index.exists() else None
    assert after_index == before_index, "the repository index was written to"

    assert git("status", "--porcelain", "--untracked-files=all").stdout == before_status
    assert git("worktree", "list").stdout == before_worktrees


@pytest_git
def test_the_commit_message_names_both_source_commits(build, tracks):
    message = build._commit_message(tracks, "c" * 40)
    assert message.startswith("docs: publish site (main aaaaaaa, develop bbbbbbb)")
    assert "a" * 40 in message and "b" * 40 in message
    assert f"replaces    {'c' * 40}" in message, "the replaced tip stays traceable"
    assert "output only" in message


# --------------------------------------------------------------------------
# snapshot sources whose bytes live on the Release (#2331)
# --------------------------------------------------------------------------

def _sample_track(build, tmp_path, *, pinned: str):
    import hashlib

    import yaml

    root = tmp_path / "src"
    (root / "vaft" / "data" / "samples" / "11111").mkdir(parents=True)
    (root / "vaft" / "pkg.py").write_bytes(b"x = 1\n")
    lock = {
        "references": [
            {"reference_id": "old", "shot": 11111, "manifest": "samples/11111/manifest.yaml",
             "current": False, "status": "published",
             "assets": [{"path": "omas.json.gz", "sha256": "0" * 64}]},
            {"reference_id": "new", "shot": 11111, "manifest": "samples/11111/manifest.yaml",
             "current": True, "status": "published",
             "assets": [{"path": "omas.json.gz", "sha256": pinned}]},
        ]
    }
    (root / "vaft" / "data" / "samples" / "release_lock.yaml").write_text(yaml.safe_dump(lock))
    track = build.Track(spec=build.TRACKS["development"], ref="HEAD", commit="a" * 40,
                        commit_date="2026-01-01T00:00:00+00:00", root=root)
    code = hashlib.sha256(b"x = 1\n").hexdigest()
    snapshot = tmp_path / "plot.yml"
    snapshot.write_text(
        "source:\n"
        f"- path: vaft/pkg.py\n  sha256: {code}\n"
        f"- path: vaft/data/samples/11111/omas.json.gz\n  sha256: {'a' * 64}\n",
        encoding="utf-8",
    )
    return track, snapshot


def test_a_released_sample_absent_from_the_tree_is_verified_against_the_lock(build, tmp_path):
    track, snapshot = _sample_track(build, tmp_path, pinned="a" * 64)
    build._verify_generated_from_track(track, snapshot, "vaft.plot.docs_catalog")


def test_a_released_sample_the_lock_does_not_pin_is_refused(build, tmp_path):
    track, snapshot = _sample_track(build, tmp_path, pinned="b" * 64)
    with pytest.raises(build.BuildError, match="release lock pins"):
        build._verify_generated_from_track(track, snapshot, "vaft.plot.docs_catalog")
