"""Read the VEST NBI group's repeated-card NB ShotLog workbooks."""

from __future__ import annotations

from datetime import date, time, timedelta
import hashlib
from io import BytesIO
from pathlib import Path
import re
from typing import Any

from openpyxl import load_workbook

__all__ = ["parse_nbi_shotlog"]

_CARD_HEIGHT = 8
_UNIT = re.compile(r"\((ms|s|V|kV|A|kW)\)$|\s(V)$")
_NUMBER = re.compile(r"#?([1-9][0-9]*)")
_VEST_ASSIGNMENT = re.compile(
    r"^[ \t]*VEST[ \t]*(?:shot(?:[ \t]*(?:no\.?|number))?|샷(?:[ \t]*번호)?)"
    r"[ \t]*(?:[:=][ \t]*#?|#)([1-9][0-9]*)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_ARC_CURRENT_NOTE = re.compile(r"arc\s+current\s*[:=]?\s*([-+]?[0-9]+(?:\.[0-9]+)?)\s*A", re.IGNORECASE)


def _json_value(value: Any) -> Any:
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    return value


def _cell_value(cell, cached_sheet) -> dict[str, Any]:
    is_formula = cell.data_type == "f"
    cached = cached_sheet[cell.coordinate] if is_formula else cell
    return {
        "source": {"sheet": cell.parent.title, "cell": cell.coordinate},
        "raw": _json_value(cell.value),
        "value": None if cached.data_type == "e" else _json_value(cached.value),
        "formula": cell.value if is_formula else None,
        "value_status": (
            "excel_error" if cached.data_type == "e" else
            "missing_formula_cache" if is_formula and cached.value is None else
            "formula_cache" if is_formula else "literal"
        ),
        "excel_error": cached.value if cached.data_type == "e" else None,
    }


def _field(sheet, cached_sheet, entries, cell, name: str, *headers: str) -> None:
    source = sheet[cell]
    if source.value is None:
        return
    labels = [{"cell": ref, "raw": _json_value(sheet[ref].value)} for ref in headers]
    unit_header = labels[-1]
    match = _UNIT.search(str(unit_header["raw"]).strip())
    entries.append({
        "field": name,
        **_cell_value(source, cached_sheet),
        "headers": labels,
        "unit": (match[1] or match[2]) if match else None,
        "unit_cell": unit_header["cell"] if match else None,
    })


def _shot_number(value: Any) -> int | None:
    if isinstance(value, float) and value.is_integer() and value > 0:
        return int(value)
    match = _NUMBER.fullmatch(str(value).strip())
    return int(match[1]) if match else None


def _parse_arc(sheet, cached, row: int, arc: dict, remarks: list[dict]) -> None:
    for name, label_column, value_column, group in (
        ("gas", "B", "C", "B"), ("charging_c1", "D", "E", "D"), ("charging_c2", "F", "G", "D"),
    ):
        for offset, quantity in ((3, "voltage"), (4, "t0"), (5, "duration")):
            _field(sheet, cached, arc["settings"], f"{value_column}{row + offset}",
                   f"{name}_{quantity}", f"{group}{row + 2}", f"{label_column}{row + offset}")
    _field(sheet, cached, arc["settings"], f"H{row + 3}", "filament_voltage", f"H{row + 2}")
    for offset in range(4, _CARD_HEIGHT):
        for column, name in (("I", "arc_voltage"), ("J", "arc_current"), ("K", "arc_power")):
            _field(sheet, cached, arc["outputs"], f"{column}{row + offset}", name,
                   f"I{row + 3}", f"{column}{row + 2}")
    for remark in remarks:
        raw = remark["raw"]
        if isinstance(raw, str) and (match := _ARC_CURRENT_NOTE.fullmatch(raw.strip())):
            arc["outputs"].append({
                **remark,
                "field": "arc_current",
                "headers": [{"cell": f"Z{row}", "raw": sheet[f"Z{row}"].value}],
                "value": float(match[1]),
                "unit": "A",
                "unit_cell": remark["source"]["cell"],
                "value_status": "parsed_remark",
            })


def _parse_nbi(sheet, cached, row: int, nbi: dict) -> None:
    _field(sheet, cached, nbi["settings"], f"Q{row + 3}", "suppression_voltage", f"Q{row + 2}")
    for offset in range(4, _CARD_HEIGHT):
        bank = str(sheet[f"L{row + offset}"].value).strip().lower()
        for column, quantity in (("M", "t0"), ("N", "duration"), ("O", "voltage")):
            _field(sheet, cached, nbi["settings"], f"{column}{row + offset}",
                   f"plasma_electrode_{bank}_{quantity}", f"L{row + offset}", f"{column}{row + 3}")
    _field(sheet, cached, nbi["settings"], f"P{row + 4}", "plasma_electrode_total_voltage",
           f"L{row + 2}", f"O{row + 3}")
    for offset in range(3, _CARD_HEIGHT):
        for column, name in (
            ("R", "plasma_electrode_voltage"), ("S", "suppression_voltage"),
            ("T", "plasma_electrode_current"), ("U", "suppression_current"),
            ("V", "ground_current"), ("W", "suppression_current_ratio"),
            ("X", "rogowski_integral"), ("Y", "duration"),
        ):
            _field(sheet, cached, nbi["outputs"], f"{column}{row + offset}", name, f"{column}{row + 2}")
    for column, name in (("AA", "net_current"), ("AB", "power"), ("AC", "net_power")):
        _field(sheet, cached, nbi["outputs"], f"{column}{row + 1}", name, f"{column}{row}")


def _vest_references(sheet, cached, row: int) -> tuple[list[dict], list[dict]]:
    references = []
    notes = []
    for offset in range(1, _CARD_HEIGHT):
        vest_cell = sheet[f"AD{row + offset}"]
        if vest_cell.value is not None:
            value = _cell_value(vest_cell, cached)
            number = None if value["formula"] or value["excel_error"] else _shot_number(value["raw"])
            if number is not None:
                references.append({**value, "shot": number, "evidence": "vest_column", "header_cell": f"AD{row}"})
            else:
                notes.append(value)
        remark = sheet[f"Z{row + offset}"]
        if isinstance(remark.value, str) and remark.data_type == "s":
            for match in _VEST_ASSIGNMENT.finditer(remark.value):
                references.append({**_cell_value(remark, cached), "shot": int(match[1]),
                                   "evidence": "explicit_vest_assignment", "header_cell": f"Z{row}"})
    return references, notes


def _parse_card(sheet, cached, row: int) -> dict:
    identity = _cell_value(sheet[f"A{row}"], cached)
    remarks = [_cell_value(sheet[f"Z{r}"], cached) for r in range(row + 1, row + _CARD_HEIGHT)
               if sheet[f"Z{r}"].value is not None]
    arc = {"settings": [], "outputs": []}
    nbi = {"settings": [], "outputs": []}
    _parse_arc(sheet, cached, row, arc, remarks)
    _parse_nbi(sheet, cached, row, nbi)
    references, vest_notes = _vest_references(sheet, cached, row)
    vest_shots = {ref["shot"] for ref in references}
    return {
        "source": {"sheet": sheet.title, "cell": f"A{row}"},
        "test_label": identity["raw"],
        "nbi_test_number": None if identity["formula"] else _shot_number(identity["raw"]),
        "vest_shot_number": next(iter(vest_shots)) if len(vest_shots) == 1 else None,
        "vest_link_status": "conflicting" if len(vest_shots) > 1 else "explicit" if vest_shots else "unlinked",
        "arc": arc,
        "nbi": nbi,
        "vest": {"settings": [], "outputs": [], "references": references, "notes": vest_notes},
        "remarks": remarks,
    }


def parse_nbi_shotlog(path: str | Path) -> dict[str, Any]:
    """Return a workbook's NBI cards with the original cells and documented units.

    Cards are kept in order, including repeated identifiers and text test
    labels. The numeric identifier in column A is in the NB ShotLog namespace.
    A VEST association requires a literal identifier under the VEST header or an
    explicit assignment in a card remark. The audited format has a reference-only
    VEST column. Arc and NBI outputs retain stored Excel values and formulas.
    Unstated units and uncached formula values are represented by None.
    """
    path = Path(path)
    payload = path.read_bytes()
    workbook = load_workbook(BytesIO(payload))
    try:
        cached = load_workbook(BytesIO(payload), data_only=True)
        try:
            sheets = []
            skipped = []
            for sheet in workbook.worksheets:
                rows = [
                    row for row in range(1, sheet.max_row + 1)
                    if tuple(sheet[f"{col}{row}"].value for col in ("B", "L", "AD")) == ("Arc", "NBI", "VEST")
                ]
                if not rows:
                    skipped.append(sheet.title)
                    continue
                for row, stop in zip(rows, rows[1:] + [sheet.max_row + 1]):
                    if stop < row + _CARD_HEIGHT or (
                        tuple(sheet[f"{col}{row + 1}"].value for col in ("B", "I", "L", "R"))
                        != ("Setting parameters", "Output", "Setting parameters", "Output")
                        or tuple(sheet[f"L{row + offset}"].value for offset in range(4, _CARD_HEIGHT))
                        != ("C1", "C2", "C3", "C4")
                    ):
                        raise ValueError(f"Unsupported NB ShotLog card layout in {path.name}, {sheet.title}!A{row}")
                cached_sheet = cached[sheet.title]
                sheets.append({"sheet": sheet.title, "cards": [_parse_card(sheet, cached_sheet, row) for row in rows]})
        finally:
            cached.close()
    finally:
        workbook.close()
    if not sheets:
        raise ValueError(f"No Arc/NBI/VEST cards found in {path.name}")
    return {
        "schema_version": 1,
        "provenance": {"workbook": path.name, "sha256": hashlib.sha256(payload).hexdigest()},
        "sheets": sheets,
        "skipped_sheets": skipped,
    }
