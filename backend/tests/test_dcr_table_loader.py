"""Tests for the reader pasted into the data clean room scripts (src/dcr_table_loader.py).

The loader is tested as the scripts run it: its text is executed on its own,
not imported as part of the backend.
"""

import datetime as dt
import gzip
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pyreadstat = pytest.importorskip("pyreadstat")

LOADER_PATH = Path(__file__).resolve().parents[1] / "src" / "dcr_table_loader.py"


@pytest.fixture(scope="module")
def loader():
    namespace: dict = {}
    exec(compile(LOADER_PATH.read_text(encoding="utf-8"), str(LOADER_PATH), "exec"), namespace)  # noqa: S102 (run as the scripts run it)
    return namespace


def _spss_seconds(value):
    return (value - dt.datetime(1582, 10, 14)).total_seconds()


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def test_csv_values_arrive_exactly_as_written(loader, tmp_path):
    path = tmp_path / "cohort"  # data nodes have no extension
    path.write_text("id,age,code,big,flag,note\n"
                    "007,34,1,9007199254740993,NA,ok\n"
                    "008,,2,9007199254740995,None,null\n"
                    "010,51,99,1,1,n/a\n", encoding="utf-8")
    df, info = loader["load_table"](str(path))
    assert info["format"] == "csv"
    assert df.to_dict("list") == {
        "id": ["007", "008", "010"],
        "age": ["34", "", "51"],
        "code": ["1", "2", "99"],
        "big": ["9007199254740993", "9007199254740995", "1"],
        "flag": ["NA", "None", "1"],
        "note": ["ok", "null", "n/a"],
    }


def test_csv_semicolon_and_latin1(loader, tmp_path):
    path = tmp_path / "cohort"
    path.write_bytes("naam;gewicht\nJosé;72,5\n".encode("cp1252"))
    df, info = loader["load_table"](str(path))
    assert df.to_dict("list") == {"naam": ["José"], "gewicht": ["72,5"]}
    assert info["separator"] == ";"
    assert any("not valid UTF-8" in n for n in info["notes"])


def test_csv_separator_at_the_end_of_every_row(loader, tmp_path):
    # pandas made the first column the index here and shifted every value one
    # column to the left. Nothing is trimmed: the file is reported, with the cause.
    path = tmp_path / "cohort"
    path.write_text("id,age,sex\nA1,61,1,\nA2,72,2,\n", encoding="utf-8")
    with pytest.raises(loader["StructureProblem"]) as err:
        loader["load_table"](str(path))
    assert err.value.problems == [
        "The header has 3 columns, but 2 row(s) have a different number of values (rows are counted as in a "
        "spreadsheet, the header being row 1): row 2 has 4 (the extra ones empty); row 3 has 4 (the extra ones "
        "empty). These rows end with a separator after the last column, and the header line does not: remove the "
        "separator(s) at the end of these rows, or give the extra column a name in the header."]


@pytest.mark.parametrize("text, message", [
    # A short row is not completed with blanks: a value holding a line break
    # without quotes splits one row into two short ones.
    ("id,note,age\nA1,line one\nline two,61\n", r"row 2 has 2; row 3 has 2\. A row with more values"),
    ("id,age\nA1,61\nA2,7,2\nA3,80\nA4,6,5\n", r"2 row\(s\) have a different number of values .*: row 3 has 3; "
                                               r"row 5 has 3\."),
    # An empty last field does not make a row fit when the row is otherwise shifted:
    # header id,weight,note and an unquoted decimal comma with an empty note.
    ("id,weight,note\nA1,72,5,\nA2,80,ok\n", r"row 2 has 4 \(the extra ones empty\)"),
    ("id,Age,x,age \nA1,61,0,62\n", r"'Age' \(column 2\) and 'age ' \(column 4\)"),
    ("id,,age\nA1,x,61\nA2,,72\n", r"Column 2 has no name in the header but holds a value in 1 row"),
    ('id,note\nA1,ok\nA2,"said "hi" twice"\n', r"Row 3 could not be read"),
    ('id,note\nA1,"never closed\nA2,ok\n', r"Row 2 \(line 3 of the file\) could not be read"),
    ("", r"The file is empty"),
])
def test_csv_that_does_not_fit_stops_the_reading(loader, tmp_path, text, message):
    path = tmp_path / "cohort"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(loader["StructureProblem"], match=message):
        loader["load_table"](str(path))


def test_every_problem_of_a_file_comes_at_once(loader, tmp_path):
    path = tmp_path / "cohort"
    path.write_text("id,age,Age,\nA1,61,62,x\nA2,7\n", encoding="utf-8")
    with pytest.raises(loader["StructureProblem"]) as err:
        loader["load_table"](str(path))
    assert [p.split(" ", 3)[:3] for p in err.value.problems] == [
        ["The", "header", "names"], ["The", "header", "has"], ["Column", "4", "has"]]


def test_csv_blank_lines_are_skipped_but_counted(loader, tmp_path):
    path = tmp_path / "cohort"
    path.write_text('id,note\nA1,"two\nlines"\n\nA2,x\n\n', encoding="utf-8")
    df, info = loader["load_table"](str(path))
    assert df.to_dict("list") == {"id": ["A1", "A2"], "note": ["two\nlines", "x"]}
    assert [i + 2 for i in df.index] == [2, 4]      # the rows a spreadsheet shows
    assert any("2 blank line(s)" in n for n in info["notes"])


def test_csv_columns_with_neither_a_name_nor_a_value_are_left_out(loader, tmp_path):
    # What Excel exports when a cell beside the data was ever formatted.
    path = tmp_path / "cohort"
    path.write_text("id,,age,\nA1,,61,\nA2,,72,\n", encoding="utf-8")
    df, info = loader["load_table"](str(path))
    assert df.to_dict("list") == {"id": ["A1", "A2"], "age": ["61", "72"]}
    assert any("2 column(s) with neither a name" in n for n in info["notes"])


def test_csv_long_cells(loader, tmp_path):
    long_text = "word " * 50000                      # 250 KB, past the csv module's default limit
    path = tmp_path / "cohort"
    path.write_text(f'id,note\nA1,"{long_text}"\n', encoding="utf-8")
    df, _ = loader["load_table"](str(path))
    assert df["note"].tolist() == [long_text]


# ---------------------------------------------------------------------------
# SPSS
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sav_path(tmp_path_factory):
    when = [dt.datetime(2020, 3, 15, 13, 45, 30), dt.datetime(1999, 12, 1), None]
    secs = [_spss_seconds(w) if w else np.nan for w in when]
    df = pd.DataFrame({
        "pid": [123.0, 7.0, 45.0],
        "weight": [72.456, 0.1 + 0.2, np.nan],
        "rounding": [2.675, 2.5, -0.004],
        "sex": [1.0, 2.0, 99.0],
        "d_date": secs, "d_edate": secs, "d_moyr": secs, "d_qyr": secs, "d_wkyr": secs,
        "d_datetime": secs, "d_ymdhms": secs, "d_dt17": secs,
        "t_time": [8 * 3600 + 30 * 60, 26 * 3600 + 5, np.nan],
        "no_format_date": [_spss_seconds(dt.datetime(2001, 1, 1)), _spss_seconds(dt.datetime(2002, 2, 2)), np.nan],
        "note": ["ok", "é ü", ""],
    })
    path = tmp_path_factory.mktemp("sav") / "cohort"
    pyreadstat.write_sav(
        df, str(path) + ".sav",
        variable_format={"pid": "N5", "weight": "F8.2", "rounding": "F8.2", "sex": "F2.0",
                         "d_date": "DATE11", "d_edate": "EDATE10", "d_moyr": "MOYR8", "d_qyr": "QYR8",
                         "d_wkyr": "WKYR10", "d_datetime": "DATETIME20", "d_ymdhms": "YMDHMS19",
                         "d_dt17": "DATETIME17", "t_time": "TIME8", "no_format_date": "F12.0"},
        variable_value_labels={"sex": {1: "Male", 2: "Female", 99: "Unknown"}},
        missing_ranges={"sex": [99]},
    )
    Path(str(path) + ".sav").rename(path)
    return path


def test_spss_rendered_as_displayed(loader, sav_path):
    df, info = loader["load_table"](str(sav_path))
    assert info["format"] == "spss"
    got = df.to_dict("list")
    assert got["pid"] == ["00123", "00007", "00045"]          # N format keeps leading zeros
    assert got["weight"] == ["72.46", "0.30", ""]              # display decimals, blank for sysmis
    assert got["rounding"] == ["2.68", "2.50", "0.00"]         # half away from zero, no "-0.00"
    assert got["sex"] == ["1", "2", "99"]                      # codes, user-missing code kept
    assert got["d_date"] == ["2020-03-15", "1999-12-01", ""]
    assert got["d_edate"] == ["2020-03-15", "1999-12-01", ""]
    assert got["d_moyr"] == ["2020-03", "1999-12", ""]         # pyreadstat leaves these as seconds
    assert got["d_qyr"] == ["2020-Q1", "1999-Q4", ""]
    assert got["d_wkyr"] == ["2020-W11", "1999-W48", ""]
    assert got["d_datetime"] == ["2020-03-15 13:45:30", "1999-12-01 00:00:00", ""]
    assert got["d_ymdhms"] == ["2020-03-15 13:45:30", "1999-12-01 00:00:00", ""]
    assert got["d_dt17"] == ["2020-03-15 13:46", "1999-12-01 00:00", ""]
    assert got["t_time"] == ["08:30:00", "26:00:05", ""]
    assert got["note"] == ["ok", "é ü", ""]
    assert info["spss"]["value_labels"]["sex"] == {1: "Male", 2: "Female", 99: "Unknown"}
    notes = " ".join(info["notes"])
    assert "SPSS variable weight: 2 value(s)" in notes
    assert "no_format_date" in notes                           # a date that lost its format


def test_zip_of_spss_and_csv(loader, sav_path, tmp_path):
    csv = tmp_path / "part2.csv"
    sav_df, _ = loader["load_table"](str(sav_path))
    sav_df.to_csv(csv, index=False)
    archive = tmp_path / "cohort"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(sav_path, "part1.sav")
        zf.write(csv, "part2.csv")
    df, info = loader["load_table"](str(archive))
    assert info["format"] == "zip" and len(df) == 6
    # The CSV written from the SPSS text reads back identically.
    assert df.iloc[:3].to_dict("list") == df.iloc[3:].reset_index(drop=True).to_dict("list")


def test_zip_files_must_name_their_columns_alike(loader, tmp_path):
    archive = tmp_path / "cohort"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a.csv", "id,Age,bmi\nA1,61,24\n")
        zf.writestr("b.csv", "id,age,bmi,sex\nB1,70,22,1\n")        # "age" would become a second column
        zf.writestr("c.csv", "id,Age,bmi\nC1,55\n")                   # a short row
    with pytest.raises(loader["StructureProblem"]) as err:
        loader["load_table"](str(archive))
    assert err.value.problems == [
        "b.csv does not name its columns as a.csv does (written differently: 'Age' in a.csv is 'age' here; "
        "not in a.csv: 'sex'). The files of an archive are stacked under one header, so they must name their "
        "columns exactly alike (in any order).",
        "c.csv: The header has 3 columns, but 1 row(s) have a different number of values (rows are counted as in "
        "a spreadsheet, the header being row 1): row 2 has 2. A row with more values usually holds the separator "
        "inside a value that is not quoted (such as a decimal comma in a comma-separated file); a row with fewer "
        "values usually comes from a value holding a line break without quotes, which splits one row in two, or "
        "from a line that was cut short."]


def test_a_file_mixing_two_encodings_stops(loader, tmp_path):
    path = tmp_path / "cohort"
    path.write_bytes("id,city\nA1,Zürich\n".encode("utf-8") + "A2,Mödling\nA3,Wien\n".encode("cp1252"))
    with pytest.raises(loader["StructureProblem"], match=r"mixes two encodings: it is UTF-8 text except on 1 "
                                                         r"line\(s\) of the file \(3\)"):
        loader["load_table"](str(path))
    # One encoding throughout, UTF-8 or Windows-1252, reads as before.
    path.write_bytes("id,city\nA1,Zürich\nA2,Mödling\n".encode("cp1252"))
    assert loader["load_table"](str(path))[0]["city"].tolist() == ["Zürich", "Mödling"]


# ---------------------------------------------------------------------------
# Parsing and type inference
# ---------------------------------------------------------------------------

def test_parse_integers_is_exact(loader):
    got = loader["parse_integers"](["007", "9007199254740993", "1.0", "1.5", "x", ""])
    assert got.tolist()[:3] == [7, 9007199254740993, 1]
    assert got.isna().tolist()[3:] == [True, True, True]


def test_parse_numbers_rejects_non_numbers(loader):
    got = loader["parse_numbers"](["1e3", ".5", "-2", "inf", "nan", "1_000", "12,5"])
    assert got.tolist()[:3] == [1000.0, 0.5, -2.0]
    assert got.isna().tolist()[3:] == [True] * 4


@pytest.mark.parametrize("tokens, expected, order", [
    (["05/03/2020", "15/03/2020"], ["2020-03-05", "2020-03-15"], "day-first"),
    (["05/03/2020", "03/15/2020"], ["2020-05-03", "2020-03-15"], "month-first"),
    (["2020-03-15", "2020-03-15 13:45:00", "15-MAR-2020", "15 Mar 2020"], ["2020-03-15"] * 4, None),
    (["2020-03", "2020-Q2", "2020-W11", "MAR 2020"], ["2020-03-01", "2020-04-01", "2020-03-11", "2020-03-01"], None),
])
def test_parse_dates(loader, tokens, expected, order):
    got, info = loader["parse_dates"](tokens)
    assert [d.strftime("%Y-%m-%d") for d in got] == expected
    assert info["order"] == order


def test_parse_dates_needs_a_year_and_a_month(loader):
    got, info = loader["parse_dates"](["1956", "08:30:00", "13/13/2020", "hello"])
    assert got.isna().all() and info["n_unparsed"] == 4


def test_ambiguous_day_month_order_is_reported(loader):
    _, info = loader["parse_dates"](["05/03/2020", "01/02/2021"])
    assert info["order"] == "day-first" and info["ambiguous"]


@pytest.mark.parametrize("tokens, expected", [
    ([str(y) for y in range(1930, 1950)], "int"),           # birth years, whatever the dictionary says
    (["1", "2", "1", "2"], "categorical"),
    (["72.5", "80", "64.25"], "float"),
    (["2020-01-01", "2021-02-02"], "date"),
    (["08:30:00", "09:15:00"], "categorical"),               # times of day are not dates
    ([f"word{i}" for i in range(30)], "text"),
    ([str(i) for i in range(30)] + ["n/a"], "float"),        # one stray annotation
    ([f"w{i}" for i in range(13)], "categorical"),           # 13 distinct values at most...
    ([f"w{i}" for i in range(14)], "text"),                  # ...for a categorical column
])
def test_infer_column_type(loader, tokens, expected):
    assert loader["infer_column_type"](tokens)[0] == expected


def test_years_are_recognised(loader):
    _, info = loader["infer_column_type"]([str(y) for y in range(1930, 1950)])
    assert info["looks_like_years"]


def test_spss_with_older_pyreadstat(loader, sav_path, monkeypatch):
    # pyreadstat versions without disable_datetime_conversion hand back date
    # objects for the formats they know: the text must come out the same.
    real = pyreadstat.read_sav

    def old_read_sav(path, **kwargs):
        if "disable_datetime_conversion" in kwargs:
            raise TypeError("unexpected keyword argument 'disable_datetime_conversion'")
        return real(path, **kwargs)

    expected, _ = loader["load_table"](str(sav_path))
    monkeypatch.setattr(pyreadstat, "read_sav", old_read_sav)
    got, _ = loader["load_table"](str(sav_path))
    # Known limit: those versions turn TIME values into times of day, so a
    # duration of 24 hours or more wraps around before the loader sees it.
    assert got["t_time"].tolist() == ["08:30:00", "02:00:05", ""]
    assert got.drop(columns="t_time").to_dict("list") == expected.drop(columns="t_time").to_dict("list")


# ---------------------------------------------------------------------------
# Tokens, missing codes and capping (shared by every clean-room script)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    ("1", "1"), ("1.0", "1"), ("1.00", "1"), (" 1 ", "1"), (2.0, "2"), ("72.50", "72.5"),
    ("1e3", "1000"), ("-0.0", "0"), ("abc", "abc"), ("", ""), (None, ""),
    ("12345678901234567", "12345678901234567"),               # exact, not rounded through a float
    ("1e5000", "1e5000"),                                     # absurd magnitudes compared as written
])
def test_canonical_token(loader, value, expected):
    assert loader["canonical_token"](value) == expected


@pytest.mark.parametrize("raw, expected", [
    ("999", ["999"]),
    ("999|-1", ["999", "-1"]),
    ("-9; -99", ["-9", "-99"]),
    ("-1,-2", ["-1", "-2"]),
    ("999=unknown|888=not asked", ["999", "888"]),
    ("9999 000", ["9999.000", "9999000", "9999"]),
    ("9999,000", ["9999.000", "9999000", "9999"]),
    ("NA", []), ("none", []), ("", []), (None, []),
])
def test_parse_missing_codes(loader, raw, expected):
    assert loader["parse_missing_codes"](raw) == expected


def test_dictionary_missing_codes(loader):
    d = pd.DataFrame({"VARIABLENAME": ["Weight", "sex"], "MISSING": ["999", ""]})
    assert loader["dictionary_missing_codes"](d) == {"weight": ["999"]}


def test_missing_codes_match_whatever_the_spelling(loader):
    mask = loader["missing_code_mask"](["999", "999.0", "999.00", "99", "", "Unknown"], ["999", "unknown"])
    assert mask.tolist() == [True, True, True, False, False, True]
    assert loader["present_tokens"](["1.00", "", None, "999.0", "x"], ["999"]).tolist() == ["1.00", "x"]


def test_cap_outliers_keeps_text_and_missing_codes(loader):
    values = pd.Series(["10", "12", "", "999", "11", "13", "200", "9.5"])
    capped, stats = loader["cap_outliers"](values, codes=["999"])
    # 999 is a missing code: neither used for the limits nor capped; only 200 is capped,
    # written with the column's one decimal, rounded inwards.
    assert capped.tolist() == ["10", "12", "", "999", "11", "13", "196.8", "9.5"]
    assert stats["total_capped"] == 1 and stats["upper_limit"] >= 196.8


def test_cap_outliers_on_a_fragment(loader):
    full = pd.Series([str(v) for v in [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]])
    capped, stats = loader["cap_outliers"](full, full.iloc[7:])
    assert capped.tolist() == ["8", "9", str(int(stats["upper_limit"]))]


def test_is_numeric_column(loader):
    assert loader["is_numeric_column"](["1", "2.5", "", "999"], ["999"])
    assert not loader["is_numeric_column"](["1", "n/a"])
    assert not loader["is_numeric_column"](["", ""])


# ---------------------------------------------------------------------------
# The dictionary, and how a script stops
# ---------------------------------------------------------------------------

def test_check_dictionary_finds_columns_by_name(loader):
    # The upload's spellings, in any order and case; rows with no value are left out.
    raw = pd.DataFrame({"Missing": ["999", "", ""], "Var Type": ["INT", "", "STR"],
                        "variable name": ["age", "", "sex"], "VARIABLELABEL": ["Age", "", "Sex"]})
    d = loader["check_dictionary"](raw, ["AGE", "sex", "id"])
    assert list(d.columns) == ["MISSING", "VARTYPE", "VARIABLENAME", "VARIABLELABEL"]
    assert d["VARIABLENAME"].tolist() == ["age", "sex"]


def test_check_dictionary_names_every_problem(loader):
    raw = pd.DataFrame({"VARIABLENAME": ["age", "", "Age ", "bmi"], "VARTYPE": ["INT", "INT", "INT", "FLOAT"],
                        "VARIABLELABEL": ["Age", "Weight", "Age again", "BMI"]})
    with pytest.raises(loader["StructureProblem"]) as err:
        loader["check_dictionary"](raw, ["id", "weight"])
    assert err.value.problems == [
        "1 row(s) hold values but no variable name: row(s) 3.",
        "1 variable name(s) are used more than once (names are compared without case and surrounding spaces): "
        "'age' (rows 2, 4).",
        "None of its 2 variable names is a column of the data file, which has 2 columns: it may be the dictionary "
        "of another cohort, or the data file another cohort's."]
    with pytest.raises(loader["StructureProblem"], match=r"VARIABLELABEL, VARTYPE are missing"):
        loader["check_dictionary"](pd.DataFrame({"Variable Name": ["age"]}))


def test_read_inputs_reports_both_files_together(loader, tmp_path):
    data = tmp_path / "cohort"
    data.write_text("id,age\nA1,61,9\n", encoding="utf-8")
    dictionary = tmp_path / "cohort_metadata_dictionary"
    dictionary.write_text("VARIABLENAME,VARTYPE\nage,INT\n", encoding="utf-8")
    _d, _i, _dic, problems = loader["read_inputs"](data=str(data), dictionary=str(dictionary))
    assert len(problems) == 2
    assert problems[0].startswith(f"The data file ({data}) cannot be read as the scripts expect:\n- The header has 2")
    assert problems[1].startswith(f"The data dictionary ({dictionary}) does not have the structure the scripts "
                                  "expect:\n- The column(s) VARIABLELABEL are missing")
    _d, _i, _dic, problems = loader["read_inputs"](data=str(tmp_path / "absent"), hint="Select it on the right.")
    assert problems == [f"The data file ({tmp_path / 'absent'}) is not in this clean room: it has not been "
                        "uploaded yet. Select it on the right."]


def test_stop_run_writes_the_message_and_ends_normally(loader, tmp_path):
    with pytest.raises(SystemExit) as stop:
        loader["stop_run"]("The data file has a problem.", output_dir=str(tmp_path))
    assert stop.value.code == 0                       # a normal end, not an error the platform intercepts
    assert (tmp_path / "error-message.txt").read_text(encoding="utf-8") == (
        "THE SCRIPT STOPPED WITHOUT COMPUTING ITS RESULTS.\n\nThe data file has a problem.\n")


def test_a_stop_is_passed_down_the_chain(loader, tmp_path):
    upstream, here = tmp_path / "c2_save_to_json", tmp_path / "output"
    upstream.mkdir()
    loader["stop_if_stopped"](str(upstream), "c2_save_to_json", output_dir=str(here))   # nothing to pass on
    with pytest.raises(SystemExit):
        loader["stop_run"]("Row 3 has 5 values.", output_dir=str(upstream))
    with pytest.raises(SystemExit):
        loader["stop_if_stopped"](str(upstream), "c2_save_to_json", output_dir=str(here))
    assert (here / "error-message.txt").read_text(encoding="utf-8") == (
        "THE SCRIPT STOPPED WITHOUT COMPUTING ITS RESULTS.\n\nThis script needs the results of the node "
        "c2_save_to_json, which stopped. Its message:\n\nRow 3 has 5 values.\n")
    # A file that a stopped node should have made (an airlock fragment) says why it is not there.
    _d, _i, _dic, problems = loader["read_inputs"](data=str(upstream / "dataset.csv"), data_name="The airlock sample")
    assert problems == [f"The airlock sample ({upstream / 'dataset.csv'}) was not made: the node that makes it "
                        "stopped. Its message:\n\nRow 3 has 5 values."]


def test_numbers_with_a_decimal_comma_stop_the_script(loader, tmp_path):
    # A semicolon-separated export: every row fits its header, but 72,5 is no number to the scripts.
    data = tmp_path / "cohort"
    data.write_text("id;weight;height;note;bmi\n"
                    "A1;72,5;1.80;7,5 cm;-9\n"
                    "A2;80,25;1,75;ok;24.1\n"
                    "A3;65;1.62;;22.0\n", encoding="utf-8")
    dictionary = tmp_path / "cohort_metadata_dictionary"
    dictionary.write_text("VARIABLENAME,VARIABLELABEL,VARTYPE,MISSING\n"
                          "id,Identifier,STR,\nweight,Weight,FLOAT,\nheight,Height,FLOAT,\n"
                          "note,Note,STR,\nbmi,BMI,FLOAT,-9\n", encoding="utf-8")
    _d, _i, _dic, problems = loader["read_inputs"](data=str(data), dictionary=str(dictionary))
    # weight: all its decimals with a comma; height: mixed; note (STR) is not looked at.
    assert problems == [
        f"The data file ({data}) writes numbers in a way the scripts do not read:\n"
        "- weight writes its decimals with a comma (2 values, on row(s) 2, 3).\n"
        "- height mixes decimal points (2 values) and decimal commas (1 values, on row(s) 3).\n"
        "- The scripts read numbers with a decimal point only (72.5, not 72,5), so these values would be left "
        "out of the statistics and of the outlier capping. Export the file with a decimal point and without "
        "thousands separators, or correct the values on the rows listed."]


@pytest.fixture(scope="module")
def eda_helpers():
    """The helpers c2 and c3 share (eda_scripts._SHARED_HELPERS: the reader and its token rules), run as the scripts run them."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("eda_scripts", LOADER_PATH.with_name("eda_scripts.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    namespace: dict = {}
    exec(compile(module._SHARED_HELPERS, "eda helpers", "exec"), namespace)  # noqa: S102 (run as the scripts run it)
    return namespace


def test_eda_counts_missing_codes_as_the_quality_checks_do(eda_helpers):
    raw = pd.Series(["999", "999.0", "999.00", "1.0", "", "  ", "x", "-1", "12345678901234567"])
    comp, valid = eda_helpers["classify_series"](raw, ["999", "999.0", "-1"], "categorical")
    assert (comp["n_coded_missing"], comp["n_empty"], comp["n_valid"]) == (4, 2, 3)
    assert comp["coded_missing_by_code"] == {"999": 3, "-1": 1}       # "999.0" is the same code as "999"
    assert sorted(valid.tolist()) == ["1", "12345678901234567", "x"]   # exact, one spelling per code
    mask = eda_helpers["missing_code_mask"](raw, ["999", "999.0", "-1"])
    assert int(mask.sum()) == comp["n_coded_missing"]


# ---------------------------------------------------------------------------
# Files the scripts do not read: named, with what to upload instead
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("content, message", [
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64, r"an Excel workbook in the old \.xls format"),
    (b"<stata_dta><header><release>118</release>", r"a Stata data file \(\.dta\)"),
    (b"\x00" * 12 + b"\xc2\xea\x81\x60" + b"\x00" * 64, r"a SAS data file \(\.sas7bdat\)"),
    (b"PAR1" + b"\x00" * 32 + b"PAR1", r"a Parquet file"),
    (b"%PDF-1.7\n1 0 obj\n", r"a PDF document"),
    (gzip.compress(b"id,age\nA1,61\n"), r"a gzip-compressed file"),
    (b"ASCII SPSS PORT FILE" + b" " * 100, r"an SPSS portable file \(\.por\)"),
    ("id\tage\nA1\t61\n".encode("utf-16"), r"text in UTF-16 \(as Excel's \"Unicode text\" export writes it\)"),
    (b"id,age\nA1,6\x001\n", r"not a text file \(it holds NUL bytes"),
    (b"sep=;\nid;age\nA1;61\n", r"The first line of the file, sep=;, is Excel's separator hint, not the header"),
])
def test_files_the_scripts_do_not_read_are_named(loader, tmp_path, content, message):
    path = tmp_path / "cohort"
    path.write_bytes(content)
    with pytest.raises(loader["StructureProblem"], match=message):
        loader["load_table"](str(path))


def test_office_documents_and_zip_archives(loader, tmp_path):
    def archive(name, members):
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as zf:
            for member, text in members.items():
                zf.writestr(member, text)
        return str(path)

    with pytest.raises(loader["StructureProblem"], match=r"an Excel workbook \(\.xlsx\).*CSV UTF-8"):
        loader["load_table"](archive("book", {"[Content_Types].xml": "<x/>", "xl/workbook.xml": "<x/>"}))
    with pytest.raises(loader["StructureProblem"], match=r"an OpenDocument spreadsheet \(\.ods\)"):
        loader["load_table"](archive("sheet", {"mimetype": "application/vnd.oasis.opendocument.spreadsheet"}))
    with pytest.raises(loader["StructureProblem"], match=r"holds no CSV or SPSS file .*: it holds data\.xlsx, "
                                                         r"notes/readme\.pdf\."):
        loader["load_table"](archive("bundle", {"data.xlsx": "x", "notes/readme.pdf": "x"}))
    # A CSV whose first column is PK... is a CSV, not a zip archive.
    path = tmp_path / "cohort"
    path.write_text("PK_ID,age\nA1,61\n", encoding="utf-8")
    assert loader["load_table"](str(path))[0].to_dict("list") == {"PK_ID": ["A1"], "age": ["61"]}


def test_spss_files_that_cannot_be_read(loader, sav_path, monkeypatch):
    real = pyreadstat.read_sav

    def wrong_encoding(path, **kwargs):
        if kwargs.get("metadataonly"):
            return real(path, metadataonly=True)
        raise RuntimeError("Unable to convert string to the requested encoding (invalid byte sequence)")

    monkeypatch.setattr(pyreadstat, "read_sav", wrong_encoding)
    with pytest.raises(loader["StructureProblem"], match=r"The SPSS file declares its text as UTF-8, but some of "
                                                         r"its text .* is in another encoding .*Unicode mode on"):
        loader["load_table"](str(sav_path))

    def damaged(path, **kwargs):
        raise RuntimeError("Invalid file, or file has unsupported features")

    monkeypatch.setattr(pyreadstat, "read_sav", damaged)
    with pytest.raises(loader["StructureProblem"], match=r"starts like an SPSS \.sav file but could not be read "
                                                         r"\(RuntimeError: Invalid file.*damaged or cut short"):
        loader["load_table"](str(sav_path))


# ---------------------------------------------------------------------------
# The participant identifier
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("omop_id, concept_code, expected", [
    ("4086934", "", True), ("4086934.0", "", True), (40757164, None, True), (" 40757164 ", "", True),
    ("14086934", "", False), ("3022304", "", False), (None, None, False), ("", "", False),
    ("", "snomed:184107009", True), ("", "SNOMED:184107009", True), ("", "omop:4086934", True),
    ("", "184107009", True), ("", "snomed: 184107009", True), ("", "snomed:184107009|loinc:1234-5", True),
    ("", "snomed:1184107009", False), ("", "loinc:1234-5", False),
])
def test_is_patient_id(loader, omop_id, concept_code, expected):
    assert loader["is_patient_id"](omop_id, concept_code) is expected


def test_identifier_columns_and_the_stop_when_none_is_marked(loader, monkeypatch):
    stops = []
    monkeypatch.setitem(loader, "stop_run", lambda message, output_dir="/output": stops.append(message))
    marked = loader["check_dictionary"](pd.DataFrame({
        "VARIABLENAME": ["PatientID", "age"], "VARIABLELABEL": ["Patient", "Age"], "VARTYPE": ["STR", "INT"],
        "Variable OMOP ID": ["4086934.0", "3022304"]}))
    data = pd.DataFrame({"patientid ": ["A1"], "age": ["61"], "record_id": ["R1"]})
    assert loader["identifier_columns"](data, marked) == ["patientid "]       # without case and spaces
    unmarked = marked.assign(**{"VARIABLE OMOP ID": ["", "3022304"]})
    # Marked: nothing to stop on. Not marked, but a column looks like an identifier: stop.
    loader["stop_if_identifier_unknown"](data, ["patientid "], marked, "The shuffled sample")
    assert stops == []
    loader["stop_if_identifier_unknown"](data, [], unmarked, "The shuffled sample")
    assert stops == [
        "No variable of the data dictionary is marked as the participant identifier, and these columns of the data "
        "look like one: patientid , record_id. The shuffled sample is shared with people who are not the data "
        "owners, so it is not made without knowing which column to leave out. Mark the identifier in the cohort's "
        "data dictionary (VARIABLE OMOP ID 4086934, or VARIABLE CONCEPT CODE snomed:184107009), give the corrected "
        "dictionary to this clean room, and run this script again."]
    # No identifier marked and none that looks like one: the sample is made.
    loader["stop_if_identifier_unknown"](data[["age"]], [], unmarked, "The shuffled sample")
    assert len(stops) == 1
