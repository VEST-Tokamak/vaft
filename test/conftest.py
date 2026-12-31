"""Global test configuration."""

import sys
from pathlib import Path

import pytest

# test/ is not a package, so the sibling module holding the develop gate's
# selection is not importable by name until its directory is on the path. The
# same shape as test/contracts/conftest.py.
_TEST_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_TEST_ROOT))

# Some modules share fixtures with modules of another domain by bare name
# (``from test_cgyro_adapter import tglf_local``). pytest puts a module's own
# directory on the path only once it collects that module, so the owners are
# named here; appended, so they never shadow an installed package.
_SHARED_FIXTURE_OWNERS = (
    "packages/code/chease",  # test_chease_output_convention
    "packages/code/gacode",  # test_tglf_input
    "packages/code/gacode/cgyro",  # test_cgyro_adapter
    "packages/database",  # test_lazy_imas, test_lazy_ods
    "packages/machine_mapping",  # test_hard_x_rays_mapping
    "packages/omas",  # test_efit_fit_quality, test_equilibrium_derived_profiles
    "packages/plot",  # test_imas_omas_plot_equivalence
    "packages/process",  # test_parametric_equilibrium
    "packages/validation",  # test_vacuum_benchmark
)
sys.path.extend(str(_TEST_ROOT / owner) for owner in _SHARED_FIXTURE_OWNERS)

from core_selection import core_paths  # noqa: E402


def pytest_addoption(parser):
    parser.addoption(
        "--repeat",
        action="store",
        type=int,
        default=5,
        help="repeat count for the opt-in HSDS load benchmark (default: 5)",
    )


# `-m` filtering is itself a pytest_collection_modifyitems implementation, so
# the marker has to be attached before it runs or `-m core` would select
# nothing. pluggy calls conftest hooks ahead of the builtin plugins already;
# tryfirst says so out loud rather than relying on registration order, and
# test_core_selection.py collects `-m core` in a subprocess to prove it.
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    # omas.omas_machine defines a pytest-style ``test_machine_mapping_functions``
    # helper that leaks into test modules through ``from vaft.<pkg> import *``
    # chains; it needs omas-internal fixtures and must not be collected here.
    items[:] = [item for item in items if item.name != "test_machine_mapping_functions"]

    # `core` is what the develop gate runs. It is applied here, from the one
    # declared list in test/core_selection.py, so that the whole gate is
    # reviewable in a single diff instead of being forty scattered pytestmark
    # lines nobody can see the shape of.
    core = set(core_paths())
    for item in items:
        if Path(str(item.fspath)).resolve() in core:
            item.add_marker(pytest.mark.core)


@pytest.fixture(autouse=True)
def _local_execution_backend(monkeypatch):
    """Keep every test on the local backend whatever the developer's shell says.

    ``VAFT_EXECUTION_BACKEND=slurm`` routes every adapter call without an
    explicit ``backend=`` through Slurm; a suite run from such a shell
    would otherwise submit its stub programs as cluster jobs.

    The memory-budget variables go too: a suite run inside a Slurm
    allocation, or with ``VAFT_MEMORY_BUDGET_MB`` exported, would otherwise
    give every ``memory_budget()`` call that job's limit instead of the one a
    test sets.
    """
    for name in (
        "VAFT_EXECUTION_BACKEND", "VAFT_SLURM_PARTITION", "VAFT_SLURM_ACCOUNT",
        "VAFT_SLURM_QOS", "VAFT_SLURM_MODE", "VAFT_SLURM_MAX_WAIT",
        "VAFT_MEMORY_BUDGET_MB", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU",
        "SLURM_CPUS_ON_NODE",
    ):
        monkeypatch.delenv(name, raising=False)


# Opt-in, session-scoped documentation catalog builds shared by the docs test
# modules. Consumers take private copies (copy.deepcopy) so no test can mutate
# another's view; the standalone determinism checks still regenerate the
# catalogs independently. Imports stay inside the bodies so collecting any
# other test module does not import the catalog builders.
@pytest.fixture(scope="session")
def docs_api_build():
    """The API catalog, built once per session from this checkout."""
    from vaft import _api_catalog

    return _api_catalog.documentation_snapshot()


@pytest.fixture(scope="session")
def docs_catalog_builds():
    """The four declared docs catalogs, built once per session from this checkout."""
    import vaft.diagram.docs_catalog as diagram_catalog
    import vaft.formula.catalog as formula_catalog
    import vaft.plot.docs_catalog as plot_catalog
    import vaft.process.catalog as process_catalog

    return {
        "formula": formula_catalog.documentation_snapshot(),
        "process": process_catalog.documentation_snapshot(),
        "plot": plot_catalog.documentation_snapshot(),
        "diagram": diagram_catalog.documentation_snapshot(),
    }
