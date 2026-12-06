#!/bin/bash
# Build (or re-pin) a regeneration environment on the cluster. Site settings: site.sh.
#   PIN=<develop SHA or ref> bash $REGEN_ROOT/setup_env.sh
#   PIN=<sha> PIN_BRANCH=ops/<name> ...   a pin that is not on develop: a reviewed ops branch
#                                          (e.g. a frozen pin plus cherry-picked fixes)
# One variable re-pins everything: a private ref refs/regen/pin in our own clone,
# a detached worktree src-<sha9>, a uv venv env-<sha9> (Python 3.14 from REGEN_PYTHON),
# the real EFIT .ddd tables (no git-lfs here), and $REGEN_ROOT/{src,env} -> that pin.
# Never touches any other checkout.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=site.sh
. "$HERE/site.sh"
ROOT=${REGEN_ROOT:?set REGEN_ROOT in $VAFT_REGEN_ENV (see site.example.env)}
PIN=${PIN:?set PIN=<develop sha or ref>}
PY=${REGEN_PYTHON:?set REGEN_PYTHON (a Python 3.14 with uv beside it)}
UV=$(dirname "$PY")/uv
REPO=$ROOT/repo
# Versions matched to the production server's environment (the env the consolidation was qualified in on raw data); omas is the
# pyproject pin (==0.95.2), not vaft-ml's 0.94.2.
PINS="numpy==2.5.3 scipy==1.18.1 snakemake==9.27.0 snakemake-executor-plugin-cluster-generic"

if ! git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
  git clone -q --no-checkout https://github.com/VEST-Tokamak/vaft.git "$REPO"
fi
git -C "$REPO" fetch -q --no-write-fetch-head origin '+refs/heads/develop:refs/remotes/origin/develop'
BASE=origin/develop
if [ -n "${PIN_BRANCH:-}" ]; then
  case "$PIN_BRANCH" in ops/*) ;; *) echo "PIN_BRANCH must be an ops/* branch, not $PIN_BRANCH" >&2; exit 2 ;; esac
  git -C "$REPO" fetch -q --no-write-fetch-head origin "+refs/heads/$PIN_BRANCH:refs/remotes/origin/$PIN_BRANCH"
  BASE=origin/$PIN_BRANCH
fi
SHA=$(git -C "$REPO" rev-parse --verify "${PIN}^{commit}")
git -C "$REPO" merge-base --is-ancestor "$SHA" "$BASE" \
  || { echo "PIN $PIN ($SHA) is not on $BASE" >&2; exit 2; }
git -C "$REPO" update-ref refs/regen/pin "$SHA"
S9=${SHA:0:9}
SRC=$ROOT/src-$S9 ENV=$ROOT/env-$S9
if [ ! -d "$SRC" ]; then
  git -C "$REPO" worktree add -q --detach "$SRC" refs/regen/pin
fi
[ "$(git -C "$SRC" rev-parse HEAD)" = "$SHA" ] || { echo "worktree $SRC is not at $SHA" >&2; exit 2; }
if [ ! -x "$ENV/bin/python" ]; then
  "$UV" venv -q -p "$PY" "$ENV"
fi
VIRTUAL_ENV=$ENV "$UV" pip install -q --python "$ENV/bin/python" --no-sources -e "$SRC" $PINS
# Real Green tables (#2331): not in the Git tree; the efit-baseline-v1 Release
# assets the pin's vaft/data/efit/baseline_lock.yaml records, materialized into
# the worktree so run_lane.sh stages a complete table into the FileDB. Copies
# pre-staged in $ROOT/efit-ddd are used when they hash to the lock (hosts
# without network); otherwise the resolver downloads and verifies them once
# into $ROOT/vaft-cache.
VAFT_CACHE_DIR=$ROOT/vaft-cache "$ENV/bin/python" - "$SRC/vaft/data/efit" "$ROOT/efit-ddd" <<'PY' || exit 2
import shutil, sys
from pathlib import Path
from vaft.code.efit import tables
checkout, staged = Path(sys.argv[1]), Path(sys.argv[2])
assets = tables.load_baseline_lock(checkout / tables.LOCK_NAME)["baseline"]["assets"]
for asset in assets:
    if (staged / asset["path"]).is_file():
        shutil.copyfile(staged / asset["path"], checkout / asset["path"])
resolved = tables.resolve_green_table(table_dir=checkout)
if resolved.source != "checkout":
    for asset in assets:
        shutil.copyfile(resolved.directory / asset["path"], checkout / asset["path"])
    resolved = tables.resolve_green_table(table_dir=checkout)
if resolved.source != "checkout":
    sys.exit(f"{checkout} does not hold the locked baseline tables")
print(f"Green tables: {checkout} matches the baseline lock")
PY
ln -sfn "src-$S9" "$ROOT/src"
ln -sfn "env-$S9" "$ROOT/env"
echo "$SHA" > "$ROOT/PIN_SHA"
# Record the exact environment next to the pin.
"$ENV/bin/python" -m pip --version >/dev/null 2>&1 || true
VIRTUAL_ENV=$ENV "$UV" pip freeze --python "$ENV/bin/python" > "$ROOT/env-$S9.freeze.txt"
( cd /; PYTHONNOUSERSITE=1 "$ENV/bin/python" -c "
import sys, vaft, numpy, scipy, omas, snakemake
assert vaft.__file__.startswith('$SRC/'), vaft.__file__
print('python', sys.version.split()[0], 'vaft', vaft.__file__, 'numpy', numpy.__version__,
      'scipy', scipy.__version__, 'omas', omas.__version__, 'snakemake', snakemake.__version__)" ) | tee "$ROOT/env-$S9.versions.txt"
echo "pinned $SHA -> $SRC, $ENV"
