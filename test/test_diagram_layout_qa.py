"""Self-tests of the shared layout-QA helper (``test/_diagram_layout.py``) on synthetic scenes.

Every check is shown clean on a correct scene and then shown to report each defect it
exists for -- one box shifted, an arrow crossing a box, an arrow split in two, a label
too long for its box -- so a check that silently passes everything cannot hide here.
"""

from dataclasses import replace

import pytest
from _diagram_layout import (
    HAS_TEX,
    Problem,
    Rect,
    assert_clean,
    boxes,
    check_layout,
    crossings,
    edges,
    ends,
    head_styles,
    is_headed,
    label_fit,
    overlaps,
    reaches,
    segment_enters,
    split_arrows,
)

from vaft.diagram._concept import box, connector, database
from vaft.diagram._scene import Arrow, Label, Polyline, Scene

needs_tex = pytest.mark.skipif(not HAS_TEX, reason="latex and dvisvgm are not installed")


def _scene(*, crossing=False, split=False, extra_head=False, headless=False, text_b="B"):
    """Three boxes in an L: a (0,0) -> b (4,0) and a -> c (0,-3), plus a bent a -> b2 around b."""
    a = box(0.0, 0.0, 2.0, 1.0, "A", role="node:a")
    b = box(4.0, 0.0, 2.0, 1.0, text_b, role="node:b")
    c = box(0.0, -3.0, 2.0, 1.0, "C", role="node:c")
    d = box(8.0, -3.0, 2.0, 1.0, "D", role="node:d")
    items = [*a.items, *b.items, *c.items, *d.items]
    items.append(connector(a, b, role="edge:a->b"))
    items.append(connector(a, c, role="edge:a->c"))
    # a bent arrow c -> d: right along y = -3, ONE polyline with one head
    bent = Polyline.of([(1.08, -3.0), (6.92, -3.0)], "connector", role="edge:c->d")
    if split:  # the same route as two pieces: a headless line plus an arrow
        items += [Polyline.of([(1.08, -3.0), (4.0, -3.0)], "connector line", role="edge:c->d"),
                  Arrow((4.0, -3.0), (6.92, -3.0), "connector", role="edge:c->d")]
    elif headless:
        items.append(replace(bent, style="connector line"))
    else:
        items.append(bent)
    if extra_head:  # a stray second head on the same edge
        items.append(Arrow((6.0, -2.6), (6.92, -2.6), "connector", role="edge:c->d"))
    if crossing:  # an a -> d arrow right through b, then down into d
        items.append(Polyline.of([(1.08, 0.3), (8.0, 0.3), (8.0, -2.42)], "connector", role="edge:a->d"))
    items.append(Label((4.0, 2.0), "a title, not a node", "title", role="title"))
    return Scene(tuple(items))


# ---------------------------------------------------------------- extraction


def test_boxes_are_the_outline_bounding_boxes_keyed_by_node_name():
    bx = boxes(_scene())
    assert set(bx) == {"a", "b", "c", "d"}
    assert bx["b"] == Rect("b", 3.0, 5.0, -0.5, 0.5)


def test_a_database_box_is_its_closed_body_not_its_open_rim():
    drum = database(0.0, 0.0, 2.0, 1.6, "store", role="node:db")
    assert boxes(Scene(drum.items))["db"] == pytest.approx(Rect("db", -1.0, 1.0, -0.8, 0.8), abs=1e-9)


def test_edges_hold_line_pieces_only_and_ends_parse_the_role():
    ed = edges(_scene())
    assert set(ed) == {"edge:a->b", "edge:a->c", "edge:c->d"}
    assert all(len(pieces) == 1 for pieces in ed.values())
    assert ends("edge:a->b") == ("a", "b") and ends("bus:a") == ("a",)


def test_head_styles_come_from_the_template():
    heads = head_styles()
    assert {"connector", "connector strong", "connector feedback"} <= heads
    assert not {"connector line", "concept box", "label"} & heads
    assert is_headed(Arrow((0, 0), (1, 0), "connector"))
    assert is_headed(Arrow((0, 0), (1, 0), "connector line", both=True))
    assert is_headed(Polyline.of([(0, 0), (1, 0)], "black,->"))
    assert is_headed(Polyline.of([(0, 0), (1, 0)], "connector line,-{Latex[length=2mm]}"))
    assert not is_headed(Polyline.of([(0, 0), (1, 0)], "connector line"))
    # read in order like TikZ: a later setting wins, ``arrows=`` and any tip name count
    assert not is_headed(Polyline.of([(0, 0), (1, 0)], "connector,-"))
    assert is_headed(Polyline.of([(0, 0), (1, 0)], "connector line,arrows=->"))
    assert is_headed(Polyline.of([(0, 0), (1, 0)], "connector line,-latex"))
    assert is_headed(Polyline.of([(0, 0), (1, 0)], "connector line,|-Circle"))


# ---------------------------------------------------------------- overlaps


def test_a_clean_scene_has_no_problems():
    assert check_layout(_scene()) == []
    assert_clean(check_layout(_scene()))


def test_overlaps_reports_a_shifted_box_and_ignores_touching():
    bx = boxes(_scene())
    assert overlaps(bx) == []
    shifted = {**bx, "b": bx["b"].shifted(dx=-2.5)}  # b slides left into a by 0.5 cm
    assert overlaps(shifted) == [Problem("overlap", ("a", "b"), "0.500 x 1.000 cm")]
    assert overlaps({**bx, "b": bx["b"].shifted(dx=-2.0)}) == []  # edges touch: no shared area
    assert overlaps(shifted, allow=[("b", "a")]) == []


# ---------------------------------------------------------------- crossings


def test_segment_enters_is_exact_clipping():
    r = Rect("r", 0.0, 1.0, 0.0, 1.0)
    assert segment_enters((-1, 0.5), (2, 0.5), r) == pytest.approx((1 / 3, 2 / 3), abs=1e-5)
    assert segment_enters((-1, 0.0), (2, 0.0), r) is None  # along an edge
    assert segment_enters((-1, 0.5), (0.0, 0.5), r) is None  # ends on the outline
    assert segment_enters((-1, -1e-3), (2, -1e-3), r) is None  # misses just below
    assert segment_enters((0.5, 0.5), (0.5, 0.5), r) is not None  # a degenerate point inside
    assert segment_enters((0.99, -1.0), (2.0, 0.02), r) is None  # passes beside the corner
    # a long diagonal that clips only the corner, inside for 0.002 of its length: 200 samples miss it
    assert segment_enters((-10.0, -9.005), (10.0, 10.995), r) is not None


def test_crossings_reports_an_arrow_through_a_foreign_box():
    s = _scene(crossing=True)
    problems = crossings(boxes(s), edges(s))
    assert [p.what for p in problems] == [("edge:a->d", "b")]
    assert crossings(boxes(s), edges(s), allow=[("edge:a->d", "b")]) == []
    assert check_layout(s) == problems


def test_crossings_ignore_the_boxes_an_edge_joins():
    s = _scene()
    bx = boxes(s)
    grown = {**bx, "a": Rect("a", -1.0, 3.5, -0.5, 0.5)}  # a now reaches into the a -> b arrow: still its own
    assert crossings(grown, edges(s)) == []


def test_crossings_check_every_leg_of_a_bent_polyline():
    # down through c, along below everything, up into d: only the first leg is wrong
    bent = Polyline.of([(0.0, -0.58), (0.0, -4.0), (8.0, -4.0), (8.0, -3.58)], "connector", role="edge:a->d")
    s = Scene(_scene().items + (bent,))
    assert [p.what for p in crossings(boxes(s), edges(s))] == [("edge:a->d", "c")]


# ---------------------------------------------------------------- split arrows


def test_split_arrows_reports_a_bent_arrow_drawn_in_two_pieces():
    assert split_arrows(edges(_scene())) == []
    assert split_arrows(edges(_scene(split=True))) == [Problem("split arrow", ("edge:c->d",), "2 pieces")]


def test_split_arrows_reports_a_stray_or_missing_head():
    assert split_arrows(edges(_scene(extra_head=True))) == [
        Problem("split arrow", ("edge:c->d",), "2 pieces"), Problem("arrow heads", ("edge:c->d",), "2 headed pieces")]
    assert split_arrows(edges(_scene(headless=True))) == [Problem("arrow heads", ("edge:c->d",), "0 headed pieces")]
    assert split_arrows(edges(_scene(headless=True)), allow=["edge:c->d"]) == []


def test_reaches_reports_an_arrow_that_stops_short_or_overruns():
    s = _scene()
    assert reaches(boxes(s), edges(s)) == []
    short = Scene(_scene().items + (Arrow((1.08, 0.3), (2.0, 0.3), "connector", role="edge:a->b"),))
    pieces = {"edge:a->b": [edges(short)["edge:a->b"][-1]]}
    assert reaches(boxes(short), pieces) == [Problem("arrow end", ("edge:a->b", "tip"), "1.00 cm short of b")]
    deep = {"edge:a->b": [Arrow((1.08, 0.0), (4.0, 0.0), "connector", role="edge:a->b")]}
    assert reaches(boxes(s), deep) == [Problem("arrow end", ("edge:a->b", "tip"), "0.50 cm inside b")]
    loose = {"edge:a->b": [Arrow((-0.5, 2.0), (2.92, 0.0), "connector", role="edge:a->b")]}
    assert [p.what for p in reaches(boxes(s), loose)] == [("edge:a->b", "tail")]
    assert reaches(boxes(s), loose, source=False) == []
    assert [p.kind for p in check_layout(short)] == ["split arrow", "arrow heads", "arrow end"]


def test_assert_clean_lists_every_problem():
    with pytest.raises(AssertionError, match=r"2 layout problem\(s\) in demo:\n  overlap: a / b .*\n  crossing"):
        assert_clean([Problem("overlap", ("a", "b"), "x"), Problem("crossing", ("edge:a->d", "b"))], "demo")


def test_extra_lines_join_the_crossing_check_only():
    bus = {"bus:a": [Polyline.of([(0.0, -0.6), (0.0, -5.0)], "connector line", role="bus:a")]}
    problems = check_layout(_scene(), extra_lines=bus)
    assert [p.what for p in problems] == [("bus:a", "c")]  # a headless bus is not an arrow-head defect


# ---------------------------------------------------------------- label fit (LaTeX)


@needs_tex
def test_label_fit_passes_short_labels_and_reports_an_overlong_one():
    assert label_fit(_scene()) == []
    long_text = " ".join(["a long label that cannot fit"] * 6)
    problems = label_fit(_scene(text_b=long_text))
    assert [(p.kind, p.what[0]) for p in problems] == [("label overflow", "b")]
    assert check_layout(_scene(text_b=long_text), fit=True) == problems


@needs_tex
def test_label_fit_reports_an_overfull_line_and_a_tex_error():
    s = _scene(text_b=r"$\mathrm{unbreakablesuperlongsymbolname}$")
    kinds = {p.kind for p in label_fit(s)}
    assert "label overfull" in kinds
    bad = Scene(_scene().items + (Label((4.0, 0.0), r"\undefinedmacro", "concept text", role="node:b"),))
    assert [p.kind for p in label_fit(bad)] == ["label error"]
    odd = Scene(_scene().items + (Label((4.0, 0.0), "x", "concept text", anchor="base west", role="node:b"),))
    assert [(p.kind, p.detail) for p in label_fit(odd)] == [("label anchor unsupported", "base west")]


@needs_tex
def test_label_fit_respects_the_label_anchor():
    # a north-anchored label at the box's top edge hangs inside it; anchored south it sits above, outside
    b = box(0.0, 0.0, 3.0, 1.2, "", role="node:b")
    for anchor, fits in (("north", True), ("south", False)):
        text = Label((0.0, 0.6 - 0.16), "x", "concept text,text width=2.70cm", anchor=anchor, role="node:b")
        problems = label_fit(Scene((b.items[0], text)))
        assert (problems == []) is fits, (anchor, problems)
