"""Tests for the reader pasted into the data clean room scripts (src/dcr_table_loader.py).

The loader is tested as the scripts run it: its text is executed on its own,
not imported as part of the backend.
"""

import datetime as dt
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


def test_csv_short_rows_give_blanks(loader, tmp_path):
    path = tmp_path / "cohort"
    path.write_text("a,b,c\n1,2\n", encoding="utf-8")
    df, _ = loader["load_table"](str(path))
    assert df.to_dict("list") == {"a": ["1"], "b": ["2"], "c": [""]}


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
