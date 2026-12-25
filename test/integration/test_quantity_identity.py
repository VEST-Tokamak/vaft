"""Check the current pre-migration registry contracts across representation, ontology, and Plot.

These contracts do not define permanent physical classifications. For example,
``delta_prime`` is a physical quantity. Plot currently treats that spelling as a
subject alias for ``ntms`` without declaring a strict quantity identity.
"""

import pytest

from vaft._ontology_graph import resolve_term
from vaft.data.representation import canonical_quantity
from vaft.plot import taxonomy
from vaft.plot.discovery import match_query


def _assert_identity(term, expected):
    assert canonical_quantity(term) == expected, term
    node_id = f"concept:{expected}" if expected is not None else None
    assert resolve_term(term, quantities_only=True) == node_id, term


def test_quantity_identity_matches_plot_declarations():
    for name in sorted(taxonomy.CANONICAL_QUANTITIES):
        _assert_identity(name, name)
    for alias, name in taxonomy.QUANTITY_ALIASES.items():
        _assert_identity(alias, name)
    for subject in taxonomy.SUBJECTS.values():
        expected = subject.name if subject.kind == "quantity" else None
        for term in (subject.name, *subject.aliases):
            _assert_identity(term, expected)
    for family in taxonomy.FAMILIES.values():
        for term in (family.name, *family.aliases):
            _assert_identity(term, None)


def test_stable_quantity_identities():
    for term in ("ip", "I_p", "plasma_current"):
        _assert_identity(term, "plasma_current")
    _assert_identity("safety_factor_95", "q95")
    _assert_identity("q95", "q95")
    _assert_identity("estimated_q95", "estimated_q95")


@pytest.mark.parametrize(
    "term, subject",
    [
        ("delta_prime", "ntms"),
        ("bootstrap_current", "neoclassical"),
        ("connection_length", "field_line_topology"),
        ("linear_spectrum", "gyrokinetics"),
        ("nubeam", "nbi"),
        ("null_field", "vacuum"),
    ],
)
def test_current_exact_plot_subject_alias_lookup(term, subject):
    match = match_query(term)
    assert match.subjects == (subject,)
    assert not match.quantities
    with pytest.raises(KeyError):
        taxonomy.resolve_quantity(term)
    _assert_identity(term, None)


@pytest.mark.parametrize("term", ["unknown_quantity", "", "IP", " ip ", "plasma current", "q_95"])
def test_strict_identity_rejects_unknown_and_malformed_spellings(term):
    _assert_identity(term, None)
