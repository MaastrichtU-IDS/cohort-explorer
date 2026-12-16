"""Tests for the data-quality checks run in the clean room (src/dcr_quality_checks.py)
and for how the Data quality page takes their findings over (src/data_quality.py).

The checks are run as the c2/c3 scripts run them: the loader's text and the
checks' text executed together, not imported as part of the backend.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(scope="module")
def qc():
    namespace: dict = {}
    text = (SRC / "dcr_table_loader.py").read_text(encoding="utf-8") + "\n" + \
        (SRC / "dcr_quality_checks.py").read_text(encoding="utf-8")
    exec(compile(text, "dcr scripts", "exec"), namespace)  # noqa: S102 (run as the scripts run it)
    return namespace


@pytest.fixture(scope="module")
def planted(qc):
    """30 rows with one of each problem planted, and what c2 would pass along."""
    rng = np.random.default_rng(0)
    n = 30
    weight = [f"{x:.1f}" for x in rng.normal(80, 8, n)]
    weight[4], weight[7], weight[9], weight[11], weight[12] = "999", "-3.0", "980.5", "81,5", ""
    sex = ["1", "2"] * 15
    sex[5] = "3"
    visit = [f"{d:02d}.03.2020" for d in range(1, n + 1)]
    visit[2] = "15.03.2031"
    data = pd.DataFrame({"pid": [f"{i:03d}" for i in range(n)], "weight": weight, "sex": sex,
                         "visit_date": visit, "extra": ["x"] * n})
    data.loc[20] = data.loc[19]   # an exact copy of the row before
    dictionary = pd.DataFrame({
        "VARIABLENAME": ["pid", "weight", "sex", "visit_date", "bmi"],
        "VARTYPE": ["STR", "FLOAT", "INT", "DATETIME", "FLOAT"],
        "CATEGORICAL": ["", "", "1=male|2=female", "", ""],
        "MISSING": ["", "9999", "", "", ""], "MIN": ["", "40", "", "", ""], "MAX": ["", "200", "", "", ""],
        "COUNT": ["", "28", "", "", ""], "NA": ["", "2", "", "", ""],
        "VARIABLE OMOP ID": ["4086934", "", "", "", ""],
    })
    variables = {}
    for name, declared in (("pid", "str"), ("weight", "float"), ("sex", "int"), ("visit_date", "datetime")):
        codes = qc["parse_missing_codes"](dictionary.set_index("VARIABLENAME").loc[name, "MISSING"])
        t, info = qc["infer_column_type"](qc["present_tokens"](data[name], codes))
        if name == "sex":
            t = "categorical"   # declared categorical in the dictionary
        variables[name] = {"type": t, "declared": declared, "codes": codes, "type_info": info}
    issues = qc["run_quality_checks"](data, dictionary, variables,
                                      ["SPSS variable weight: 3 value(s) hold more decimals than its display format F8.1 shows; they were read as displayed in SPSS.",
                                       "cohort read as SPSS: codes kept"], 2)
    return issues


def _find(issues, issue_type, variable=""):
    return [i for i in issues if i["type"] == issue_type and i["variable"] == variable]


@pytest.mark.parametrize("issue_type, variable, rows, values", [
    ("integrity.variable_not_in_data", "bmi", [], []),
    ("integrity.column_not_in_dictionary", "extra", [], []),
    ("integrity.unreadable_values", "weight", [13], ["81,5"]),
    ("integrity.mixed_formats", "weight", [13], ["81,5"]),
    ("integrity.duplicate_rows", "", [22], ["copy of row 21"]),
    ("integrity.file_reading", "weight", [], []),
    ("completeness.empty_where_code_expected", "weight", [14], [""]),
    ("plausibility.undeclared_category_value", "sex", [7], ["3"]),
    ("plausibility.outside_declared_range", "weight", [6, 9, 11], ["999", "-3.0", "980.5"]),
    ("plausibility.impossible_date", "visit_date", [4], ["15.03.2031"]),
    ("values.undeclared_missing_code", "weight", [6], ["999"]),
    ("values.negative_minimum", "weight", [9], ["-3.0"]),
    ("values.extreme_outlier", "weight", [11], ["980.5"]),
])
def test_planted_problems_are_found_with_rows_and_values(planted, issue_type, variable, rows, values):
    found = _find(planted, issue_type, variable)
    assert len(found) == 1, f"{issue_type} {variable}: {found}"
    assert [r for r, _v in found[0]["cells"]] == rows
    assert [v for _r, v in found[0]["cells"]] == values


def test_count_mismatch_and_missingness(planted):
    counts = _find(planted, "completeness.count_mismatch", "weight")
    assert {m["message"].split(";")[0] for m in counts} == {"The dictionary declares COUNT 28",
                                                            "The dictionary declares NA 2"}
    assert len(_find(planted, "completeness.high_missingness", "weight")) == 1


def test_identifier_is_not_profiled_as_a_measurement(planted):
    assert [i["type"] for i in planted if i["variable"] == "pid"] == []


def test_informational_notes_are_not_issues(planted):
    info = [i for i in planted if i["category"] == "reading"]
    assert [i["message"] for i in info] == ["cohort read as SPSS: codes kept"]


def test_report_files(qc, planted, tmp_path):
    txt, csv = tmp_path / "report.txt", tmp_path / "issues.csv"
    qc["write_quality_report"](planted, str(txt), str(csv), "DATA QUALITY REPORT - TEST", ["Generated in a test."])
    text = txt.read_text(encoding="utf-8")
    for heading in ("1. DICTIONARY VS DATA", "2. COMPLETENESS", "3. PLAUSIBILITY", "4. DATA VALUES",
                    "5. READING THE FILE", "6. PROCESSING NOTES"):
        assert heading in text
    assert "row 13 '81,5'" in text and "row 22 (copy of row 21)" in text
    table = pd.read_csv(csv, dtype=str, keep_default_na=False)
    assert len(table) == len(planted)
    assert list(table.columns) == ["category", "type", "label", "spec", "level", "variable", "message",
                                   "n_affected", "pct_affected", "rows", "values", "source"]
    outside = table[table["type"] == "plausibility.outside_declared_range"].iloc[0]
    assert outside["rows"] == "6; 9; 11" and outside["n_affected"] == "3"


# ---------------------------------------------------------------------------
# The Data quality page
# ---------------------------------------------------------------------------

@pytest.fixture
def data_quality(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("jose")
    monkeypatch.setenv("DATA_FOLDER", str(tmp_path))
    # upload.py needs the whole backend; only its dictionary lookup is used here.
    stub = types.ModuleType("src.upload")
    stub.get_latest_datadictionary = lambda folder: None
    monkeypatch.setitem(sys.modules, "src.upload", stub)
    sys.path.insert(0, str(SRC.parent))
    for name in ("src.config", "src.auth", "src.data_quality"):
        sys.modules.pop(name, None)
    import src.data_quality as module  # noqa: PLC0415 (after the environment is set)
    module.settings.data_folder = str(tmp_path)
    return module


def test_types_match_the_page(qc, data_quality):
    for key, (category, label, _description, spec, level) in qc["QC_TYPES"].items():
        if category not in qc["QC_DASHBOARD_CATEGORIES"]:
            continue
        assert key in data_quality.ISSUE_TYPES, key
        page_category, page_label, _d, page_spec = data_quality.ISSUE_TYPES[key]
        assert (category, label, spec) == (page_category, page_label, page_spec), key
        if category != "values":
            assert level == data_quality.TYPE_LEVELS[key], key


def test_page_adds_only_what_its_engine_did_not_find(qc, planted, data_quality, tmp_path):
    folder = tmp_path / "dcr_output_COH"
    folder.mkdir()
    qc["write_quality_report"](planted, str(folder / "data_quality_report.txt"),
                               str(folder / "data_quality_issues.csv"), "T")
    engine = [{"cohort": "COH", "type": "plausibility.undeclared_category_value", "variable": "sex"},
              {"cohort": "COH", "type": "integrity.duplicate_rows", "variable": None}]
    added = data_quality._clean_room_issues(engine)
    keys = {(i["type"], i["variable"]) for i in added}
    assert ("plausibility.undeclared_category_value", "sex") not in keys       # the engine found it
    assert not any(t == "integrity.duplicate_rows" for t, _v in keys)          # same type, whole dataset
    assert ("values.extreme_outlier", "weight") in keys
    assert all(i["source"] == "clean_room" and i["cohort"] == "COH" for i in added)
    assert not any(i["type"].startswith(("reading.", "processing.")) for i in added)
    outlier = next(i for i in added if i["type"] == "values.extreme_outlier")
    assert "row 11 '980.5'" in outlier["message"] and "(clean room, profiling of" in outlier["message"]
    names = [f["name"] for f in data_quality._data_issues_files("COH")]
    assert names[:2] == ["data_quality_report.txt", "data_quality_issues.csv"]


# ---------------------------------------------------------------------------
# Admins' judgments of issues
# ---------------------------------------------------------------------------

def test_issue_key_survives_new_counts_and_profiling_dates(data_quality):
    base = {"cohort": "COH", "type": "completeness.high_missingness", "variable": "BMI", "row": None}
    a = data_quality.issue_key({**base, "message": "12.0% of the 1212 rows are empty (145) (profiling of 12.12.2026)"})
    b = data_quality.issue_key({**base, "variable": "bmi",
                                "message": "13.5% of the 1300 rows are empty (176) (profiling of 03.02.2027)"})
    c = data_quality.issue_key({**base, "message": "The dictionary declares COUNT 28; the data has 29 non-missing values"})
    d = data_quality.issue_key({**base, "message": "The dictionary declares NA 2; the data has 1 missing values"})
    assert a == b
    assert len({a, c, d}) == 3


def test_judging_an_issue(data_quality, monkeypatch):
    monkeypatch.setattr(data_quality, "_require_admin", lambda user: None)
    monkeypatch.setattr(data_quality, "_known_cohort", lambda c: c)
    issue = {"cohort": "COH", "type": "values.extreme_outlier", "variable": "weight", "row": None,
             "message": "1 value(s) (980.5) lie far out (clean room, profiling of 15.12.2026)"}
    key = data_quality.issue_key(issue)
    user = {"email": "admin@example.org"}

    saved = data_quality.set_judgment({"cohort": "COH", "key": key, "judgment": "later"}, user)
    assert saved["judgment"] == "later" and saved["judged_by"] == "admin@example.org"
    [shown] = data_quality._with_judgments([issue])
    assert (shown["key"], shown["judgment"]) == (key, "later")
    assert "judgment" not in issue   # the stored payload's issue is never changed

    data_quality.set_judgment({"cohort": "COH", "key": key, "judgment": None}, user)
    assert data_quality._with_judgments([issue])[0]["judgment"] is None

    for bad in ({"cohort": "COH", "key": key, "judgment": "maybe"}, {"cohort": "COH", "key": "../x", "judgment": "later"}):
        with pytest.raises(data_quality.HTTPException):
            data_quality.set_judgment(bad, user)


def test_a_value_shaped_like_a_code_is_no_issue_close_to_the_column(qc):
    # HbA1c up to 9.9 against a median of 5.7 is a plausible measurement, not a missing code.
    rng = np.random.default_rng(1)
    values = [f"{v:.1f}" for v in rng.normal(5.8, 0.6, 60).clip(3.7, 9.0)] + ["9.9"]
    txt = pd.Series(values)
    numbers = qc["parse_numbers"](txt)
    found = qc["_qc_value_issues"]("hba1c", txt, numbers, [], len(txt), 2)
    assert not [i for i in found if i["type"] == "values.undeclared_missing_code"]
    # 999 in the same column stands far apart, and is one.
    txt = pd.Series(values[:-1] + ["999"])
    found = qc["_qc_value_issues"]("hba1c", txt, qc["parse_numbers"](txt), [], len(txt), 2)
    assert [i["cells"] for i in found if i["type"] == "values.undeclared_missing_code"] == [[[62, "999"]]]


def test_the_page_judges_code_shaped_values_the_same_way(monkeypatch):
    sys.path.insert(0, str(SRC.parent))
    suspect_values = pytest.importorskip("src.suspect_values")
    base = {"variable": "hba1c", "median": 5.7, "q1": 5.3, "q3": 6.2, "iqr": 0.9, "mean": 5.8,
            "trimmed_mean": 5.78, "std": 0.7, "mad": 0.45, "zero_fraction": 0.0, "minimum": 3.7,
            "declared_missing": [], "declared_max": None, "declared_min": None}
    plausible = suspect_values.score_record({**base, "maximum": 9.9})
    assert plausible["likely_cause"] != "undeclared missing code"
    assert not any("all-nines" in r for r in plausible["reasons"])
    code = suspect_values.score_record({**base, "maximum": 999.0, "mean": 22.0, "std": 120.0})
    assert code["likely_cause"] == "undeclared missing code"
    assert "999 is an all-nines literal" in code["reasons"]
