#!/usr/bin/env bash
# Install VAFT from this checkout into a minimal distribution image and run the
# portability smoke test there.
#
#   bash .github/scripts/run_container_smoke.sh <image> <python-version>
#
# Nothing is installed into the image: the host's `uv` binary is mounted in, it
# brings its own TLS roots, and it downloads a standalone CPython (--managed-python:
# never an interpreter the image happens to have). The container
# therefore has exactly the libraries a fresh install of that distribution has
# -- no compiler, no X11/GL -- which is the point: hosted runners have far more,
# and that is how a missing system library stays invisible to CI.
#
# --no-sources mirrors `pip install vaft` from PyPI: [tool.uv.sources] would
# otherwise build imas_core from git instead of using its PyPI wheels.
set -euo pipefail

image="$1"
python="$2"
uv_binary="$(command -v uv)"
repository="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Source-build exceptions in the policy may name a `smoke_prebuild`
# requirement (a package with no wheel for some Pythons, tracked upstream).
# Build exactly those in a manylinux image, which has a compiler, and offer the
# wheels to the minimal container through --find-links. The container itself
# still has no compiler, so any other source build fails as it should.
wheelhouse="$(mktemp -d)"
# Read first, then split: a failure inside <(...) would escape `set -e`.
requirements="$(python3 - "${repository}/.github/wheel-portability-policy.json" <<'PY'
import json, sys
policy = json.load(open(sys.argv[1], encoding="utf-8"))
for rule in policy.get("exceptions", {}).values():
    if rule.get("smoke_prebuild"):
        print(rule["smoke_prebuild"])
PY
)"
mapfile -t prebuild <<< "${requirements}"
tag="cp${python//./}"
for requirement in "${prebuild[@]}"; do
    [ -n "${requirement}" ] || continue
    docker run --rm -v "${wheelhouse}:/out" "quay.io/pypa/manylinux_2_28_$(uname -m)" /bin/sh -ec "
        py=/opt/python/${tag}-${tag}/bin/python
        if \$py -m pip download --quiet --no-deps --only-binary :all: -d /tmp/probe '${requirement}'; then
            echo '${requirement}: PyPI has a ${tag} wheel, nothing to prebuild'
            exit 0
        fi
        echo 'prebuilding ${requirement} for ${tag} (policy exception)'
        \$py -m pip wheel --no-deps --no-binary '${requirement%%==*}' '${requirement}' -w /tmp/build
        auditwheel repair /tmp/build/*.whl -w /out
    "
done

docker run --rm \
    -v "${repository}:/src:ro" \
    -v "${wheelhouse}:/wheels:ro" \
    -v "${uv_binary}:/usr/local/bin/uv:ro" \
    -e UV_PYTHON_INSTALL_DIR=/tmp/uv-python \
    -e UV_CACHE_DIR=/tmp/uv-cache \
    -e HS_ENDPOINT=http://127.0.0.1:9 \
    "${image}" \
    /bin/sh -ec "
        cat /etc/os-release | head -n 2
        cp -r /src /tmp/vaft
        uv venv --managed-python --python '${python}' /tmp/venv
        ls /wheels
        uv pip install --python /tmp/venv/bin/python --no-sources --find-links /wheels /tmp/vaft
        /tmp/venv/bin/python /tmp/vaft/.github/scripts/portability_smoke.py
    "
