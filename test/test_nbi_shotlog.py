"""The NB ShotLog preserves card evidence and keeps the two shot namespaces separate."""

import hashlib

from openpyxl import Workbook

from vaft.machine_mapping.nbi import parse_nbi_shotlog


def _card(sheet, row, label):
    for address, value in {
        f"A{row}": label, f"B{row}": "Arc", f"L{row}": "NBI",
        f"Z{row}": "Remark", f"AA{row}": "net I (A)", f"AD{row}": "VEST",
        f"B{row + 1}": "Setting parameters", f"I{row + 1}": "Output",
        f"L{row + 1}": "Setting parameters", f"R{row + 1}": "Output",
        f"B{row + 2}": "Gas", f"H{row + 2}": "Filament V", f"I{row + 2}": "Arc V (V)",
        f"T{row + 2}": "P.E_Ip", f"W{row + 2}": "Is/Ip",
        f"B{row + 3}": "Voltage (V)", f"C{row + 3}": 80, f"I{row + 3}": "Step 1 / Step 2",
        f"M{row + 3}": "T0", f"N{row + 3}": "dT (ms)", f"O{row + 3}": "Voltage (kV)",
    }.items():
        sheet[address] = value
    for bank in range(1, 5):
        sheet[f"L{row + 3 + bank}"] = f"C{bank}"


def test_parse_nbi_cards_with_units_provenance_and_source_bound_links(tmp_path):
    path = tmp_path / "NB ShotLog.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "230321"
    _card(sheet, 3, 1244)
    sheet["AD4"] = 38823
    sheet["I7"] = 140
    sheet["T6"] = 14
    sheet["M7"] = 6.498
    sheet["N7"] = 1
    sheet["N8"] = "=N7"
    sheet["W6"] = "#DIV/0!"
    _card(sheet, 12, 42020)
    sheet["Z13"] = "Compare with VEST shot #42020"
    sheet["AD13"] = "=A12"
    _card(sheet, 20, "89-4.5-90")
    sheet["Z21"] = "arc current\n94A"
    _card(sheet, 28, 1244)
    sheet["Z29"] = "VEST shot: #38824"
    sheet["AD29"] = "#38825"
    _card(sheet, 36, 1245)
    sheet["Z37"] = "VEST 샷 번호 = 38826"
    book.save(path)

    result = parse_nbi_shotlog(path)
    assert result["provenance"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    linked, numeric_only, text_label, conflict, explicit_remark = result["sheets"][0]["cards"]
    assert (linked["nbi_test_number"], linked["vest_shot_number"]) == (1244, 38823)
    assert linked["vest"]["references"][0]["source"] == {"sheet": "230321", "cell": "AD4"}
    assert linked["vest"]["references"][0]["header_cell"] == "AD3"
    assert numeric_only["nbi_test_number"] == 42020 and numeric_only["vest_shot_number"] is None
    assert text_label["test_label"] == "89-4.5-90" and text_label["nbi_test_number"] is None
    assert conflict["vest_link_status"] == "conflicting" and conflict["vest_shot_number"] is None
    assert {ref["shot"] for ref in conflict["vest"]["references"]} == {38824, 38825}
    assert explicit_remark["vest_shot_number"] == 38826

    settings = {field["field"]: field for field in linked["arc"]["settings"] + linked["nbi"]["settings"]}
    gas_voltage = settings["gas_voltage"]
    assert gas_voltage["source"] == {"sheet": "230321", "cell": "C6"}
    assert (gas_voltage["value"], gas_voltage["unit"], gas_voltage["unit_cell"]) == (80, "V", "B6")
    assert settings["plasma_electrode_c1_t0"]["unit"] is None
    assert settings["plasma_electrode_c1_duration"]["unit"] == "ms"
    c2_duration = settings["plasma_electrode_c2_duration"]
    assert (c2_duration["formula"], c2_duration["value_status"], c2_duration["value"]) == (
        "=N7", "missing_formula_cache", None,
    )
    outputs = {field["field"]: field for field in linked["arc"]["outputs"] + linked["nbi"]["outputs"]}
    assert (outputs["arc_voltage"]["value"], outputs["arc_voltage"]["unit"]) == (140, "V")
    assert outputs["plasma_electrode_current"]["unit"] is None
    assert outputs["suppression_current_ratio"]["excel_error"] == "#DIV/0!"
    arc_current, = text_label["arc"]["outputs"]
    assert (arc_current["source"]["cell"], arc_current["value"], arc_current["unit"]) == ("Z21", 94, "A")
