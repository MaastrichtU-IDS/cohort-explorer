"""Data-quality checks run inside the data clean room.

Like dcr_table_loader.py, this file is not imported by the backend at run time:
its text is pasted into the c2 and c3 scripts, after the loader, whose
functions it uses (present_tokens, parse_numbers, parse_dates, canonical_token,
missing_code_mask, parse_missing_codes). Keep its global names prefixed with
_qc_ unless the scripts call them.

c2 runs run_quality_checks() on the full data and the dictionary and writes
the issues as JSON; c3 adds its processing notes and writes the report with
write_quality_report(): data_quality_report.txt, one section per category and
one heading per issue type, and data_quality_issues.csv, one line per issue.

The issue types are those of the explorer's Data quality page
(src/data_quality.py, ISSUE_TYPES), so the page can add the issues found here
that its own engine has not found. Findings name the rows and the values
concerned: row numbers are those a data owner finds in the file (the
spreadsheet row, the header being row 1; for SPSS, the case number).
"""

# The loader's functions (present_tokens, parse_numbers, ...) are defined in
# the script this text is pasted into, after dcr_table_loader.py.
# ruff: noqa: F821

import datetime as _qc_dt
import math as _qc_math
import re as _qc_re

import pandas as pd

# key -> (category, label, description, specification id, level). Copied from
# the Data quality page (src/data_quality.py ISSUE_TYPES and TYPE_LEVELS; a
# test keeps them in step), plus the types only the clean room can see.
QC_TYPES = {
    "integrity.variable_not_in_data": ("integrity", "Variable not in data", "A dictionary variable with no matching column in the data.", "I1", "moderate"),
    "integrity.column_not_in_dictionary": ("integrity", "Column not in dictionary", "A data column with no dictionary entry.", "I2", "moderate"),
    "integrity.type_contradicted": ("integrity", "Type contradicted", "The values of a variable are not of its VARTYPE, such as numbers in a DATETIME variable.", "I3", "moderate"),
    "integrity.unreadable_values": ("integrity", "Values not readable", "Some values of a variable could not be read as its type.", "I3", "low"),
    "integrity.mixed_content": ("integrity", "Mixed content", "A variable holds both numbers or dates and text, too many of each for either to be a stray value.", "I3", "moderate"),
    "integrity.mixed_formats": ("integrity", "Mixed value formats", "A variable mixes date formats, day-first and month-first dates, or decimal points and decimal commas.", "I4", "moderate"),
    "integrity.date_order": ("integrity", "Month-first dates", "Dates read month first (mm/dd/yyyy), or a column mixing both orders; the cohorts are European, so dd/mm/yyyy is expected.", "I4", "moderate"),
    "integrity.duplicate_rows": ("integrity", "Duplicate records", "Rows that are exact copies of an earlier row.", "I5", "high"),
    "integrity.duplicate_ids": ("integrity", "Duplicate participant IDs", "A few participants appear on more than one row where each should have one.", "I5", "high"),
    "integrity.record_structure": ("integrity", "Record structure", "Rows per participant do not fit the layout the dictionary describes.", "I6", "moderate"),
    "integrity.file_reading": ("integrity", "How the file was read", "Something the reader had to decide or could not do while reading the data file: SPSS display rounding, dates without a date format, an encoding other than UTF-8.", None, "low"),
    "completeness.high_missingness": ("completeness", "Missing values", "The proportions of a variable's cells that are empty and that hold a missing code, reported separately.", "C1", "low"),
    "completeness.count_mismatch": ("completeness", "Count vs dictionary", "The relative difference between the data's non-missing or missing count and the dictionary's COUNT or NA, each reported separately.", "C2", "low"),
    "completeness.count_total_inconsistent": ("completeness", "COUNT + NA inconsistent", "COUNT + NA on a row differs from the number of records.", "C2", "low"),
    "completeness.empty_where_code_expected": ("completeness", "Uncertain missingness", "The proportion of cells left empty where a missing code is expected.", "C3", "low"),
    "plausibility.undeclared_category_value": ("plausibility", "Undeclared category value", "A value in the data matches no declared category, label or missing code.", "P1", "moderate"),
    "plausibility.outside_declared_range": ("plausibility", "Outside declared range", "Values in the data lie outside the dictionary's MIN to MAX.", "P4", "moderate"),
    "plausibility.impossible_date": ("plausibility", "Impossible date", "A date in the data lies in the future or before 1900.", "P5", "high"),
    "values.undeclared_missing_code": ("values", "Undeclared missing code", "A value shaped like a missing code (999, -1) that the dictionary does not declare.", None, "moderate"),
    "values.negative_minimum": ("values", "Negative minimum", "A negative value in a column that is otherwise positive.", None, "moderate"),
    "values.extreme_outlier": ("values", "Extreme outlier", "A value far beyond the rest of its column.", None, "moderate"),
    "reading.info": ("reading", "Reading the file", "How the data file was read. For information; not an issue.", None, "info"),
    "processing.note": ("processing", "Processing note", "Something the profiling could not compute or draw, or chose to skip.", None, "info"),
}

QC_CATEGORIES = [
    ("integrity", "Dictionary vs data", "Whether the dictionary and the data describe the same thing."),
    ("completeness", "Completeness", "Whether the data is there, and whether missing is really missing."),
    ("plausibility", "Plausibility", "Whether the values are allowed and believable."),
    ("values", "Data values", "Values that are probably not real measurements."),
    ("reading", "Reading the file", "How the data file was read; for information."),
    ("processing", "Processing notes", "What the profiling (c3) could not compute or draw, or skipped. Not data quality as such."),
]

# Types the Data quality page may take over: issues, not information or processing notes.
QC_DASHBOARD_CATEGORIES = ("integrity", "completeness", "plausibility", "values")

# Rows listed per issue: all of them up to this many in the CSV, fewer in the text.
QC_MAX_ROWS_CSV = 200
QC_MAX_ROWS_TEXT = 20
# The share of participants with several rows from which the data looks long
# rather than holding a few duplicated participants (as on the page).
_QC_LONG_LAYOUT_SHARE = 0.05
# Distance beyond the quartiles, in interquartile ranges, for an extreme outlier,
# and on a log scale for strictly positive columns (as on the page).
_QC_OUTLIER_IQRS = 10.0
_QC_DETACHED_LOG_IQRS = 5.0
# Fewest values for the quartiles to mean anything (as on the page).
_QC_MIN_OBSERVATIONS = 8
_QC_FITS = {"int": ("int", "float", "categorical"), "float": ("int", "float", "categorical"),
            "str": ("categorical", "text"), "datetime": ("date",)}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _qc_issue(type_key, variable, message, cells=None, n_affected=None, n_rows=None):
    category, label, _description, spec, level = QC_TYPES[type_key]
    cells = list(cells or [])
    if n_affected is None and cells:
        n_affected = len(cells)
    return {
        "source": "clean room", "category": category, "type": type_key, "label": label,
        "spec": spec or "", "level": level, "variable": variable or "", "message": message,
        "n_affected": n_affected,
        "pct_affected": round(100.0 * n_affected / n_rows, 2) if n_affected is not None and n_rows else None,
        "cells": [[int(r), str(v)] for r, v in cells[:QC_MAX_ROWS_CSV]],
    }


def _qc_cells(series, mask, row_offset):
    """(row number, value) of the cells where mask holds."""
    picked = series[mask]
    return [(int(i) + row_offset, str(v)) for i, v in picked.items()]


def _qc_dictionary_value(row, key):
    if row is None or key not in row.index:
        return ""
    value = row[key]
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in ("nan", "na", "none", "<na>") else text


def _qc_number(text):
    parsed = parse_numbers([str(text).strip()]).iloc[0]
    return None if pd.isna(parsed) else float(parsed)


def _qc_fmt(value):
    if value is None:
        return "?"
    return str(int(value)) if float(value) == int(value) else f"{value:.6g}"


def _qc_rounding_margin(raw, value):
    # A declared bound may be rounded: allow half of its last written decimal,
    # and at least 1% of it (as on the page).
    m = _qc_re.match(r"^[-+]?\d+(?:[.,](\d+))?", str(raw or "").strip())
    decimals = len(m.group(1)) if m and m.group(1) else 0
    return max(0.5 * 10 ** (-decimals), abs(value) * 0.01)


def _qc_digits(value):
    text = f"{abs(float(value)):.10f}".rstrip("0").rstrip(".")
    return text.replace(".", "") or None


def _qc_sentinel_shape(value):
    """A short description when the number looks like a stand-in for missing (as on the page)."""
    digits = _qc_digits(value)
    if digits and len(digits) >= 2 and set(digits) == {"9"}:
        return f"{'a negative ' if value < 0 else 'an '}all-nines number"
    whole = float(value) == int(value)
    if whole and digits and len(digits) >= 3 and set(digits) in ({"8"}, {"7"}):
        return "a repeated-digit number"
    if whole and value in (-1.0, -9.0, -99.0, -999.0, -9999.0):
        return "a negative code-like number"
    return None


def _qc_stands_apart(value, q1, q3, iqr):
    """Whether a value stands far from the body of its column (as on the page):
    _QC_DETACHED_LOG_IQRS log-IQRs beyond the quartiles, or _QC_OUTLIER_IQRS IQRs
    where a log is not defined."""
    if value > 0 and q1 > 0 and q3 > q1:
        width = _qc_math.log(q3) - _qc_math.log(q1)
        gap = (_qc_math.log(value) - _qc_math.log(q3)) if value >= q3 else (_qc_math.log(q1) - _qc_math.log(value))
        return gap / width >= _QC_DETACHED_LOG_IQRS
    gap = (value - q3) if value >= q3 else (q1 - value)
    return gap / iqr >= _QC_OUTLIER_IQRS


def _qc_sibling_code(declared, value):
    """The declared code this value looks like a sibling of: 999 when 9999 is declared."""
    vd = _qc_digits(value)
    if not vd or len(set(vd)) != 1:
        return None
    for code in declared:
        number = _qc_number(code)
        cd = _qc_digits(number) if number is not None else None
        if cd and len(set(cd)) == 1 and cd[0] == vd[0] and cd != vd:
            return str(code)
    return None


def _qc_date_shape(token):
    # "2020-01-05" -> "Y-n-n", "5/1/2020 10:00" -> "n/n/Y time" (as in c3).
    parts = _qc_re.split(r"[ T]", token.strip(), maxsplit=1)
    runs = _qc_re.findall(r"\d+|\D+", parts[0])
    if not any(r.isdigit() for r in runs):
        return None
    shape = "".join(("Y" if len(r) == 4 else "n") if r.isdigit() else r for r in runs)
    return shape + (" time" if len(parts) > 1 and parts[1].strip() else "")


def _qc_is_patient_id(row):
    # The rule of every clean-room script (the loader's is_patient_id).
    return is_patient_id(_qc_dictionary_value(row, "VARIABLE OMOP ID"),
                         _qc_dictionary_value(row, "VARIABLE CONCEPT CODE"))


def _qc_dictionary_is_wide(dictionary):
    # One concept recorded as several variables at different visits (hscrp_bl, hscrp_v12).
    if "VISITS" not in dictionary.columns:
        return False
    visits = {}
    for _, row in dictionary.iterrows():
        concept = (_qc_dictionary_value(row, "VARIABLE OMOP ID") or _qc_dictionary_value(row, "VARIABLE CONCEPT CODE")).lower()
        visit = _qc_dictionary_value(row, "VISITS").lower()
        if concept and visit:
            visits.setdefault(concept, set()).add(visit)
    return any(len(v) >= 2 for v in visits.values())


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def _qc_reading_issues(load_notes):
    out = []
    for note in load_notes:
        m = _qc_re.match(r"SPSS variable (\S+): (.*)$", note)
        if m:
            out.append(_qc_issue("integrity.file_reading", m.group(1), m.group(2)))
        elif "have no date format" in note or "is not valid UTF-8" in note:
            out.append(_qc_issue("integrity.file_reading", None, note))
        else:
            out.append(_qc_issue("reading.info", None, note))
    return out


def _qc_variable_issues(name, col, info, row, n_rows, row_offset):
    out = []
    t = info.get("type") or ""
    declared = str(info.get("declared") or "").strip().lower()
    codes = list(info.get("codes") or [])
    type_info = info.get("type_info") or {}
    txt = col.astype(str).str.strip()
    empty = (txt == "") | col.isna()
    coded = missing_code_mask(txt, codes) & ~empty if codes else pd.Series(False, index=col.index)
    present = ~empty & ~coded
    tokens = txt[present]
    n_empty, n_coded, n_present = int(empty.sum()), int(coded.sum()), int(present.sum())

    # C1: empty and missing-coded cells, reported separately.
    if n_empty or n_coded:
        out.append(_qc_issue(
            "completeness.high_missingness", name,
            f"{n_empty / n_rows:.1%} of the {n_rows} rows are empty ({n_empty}) and "
            f"{n_coded / n_rows:.1%} hold a missing code ({n_coded})",
            n_affected=n_empty + n_coded, n_rows=n_rows))

    if row is not None:
        # C2: counts against the dictionary's COUNT and NA.
        for label, observed, what in (("COUNT", n_present, "non-missing values"),
                                      ("NA", n_empty + n_coded, "missing values (empty or coded)")):
            declared_n = _qc_number(_qc_dictionary_value(row, label)) if _qc_dictionary_value(row, label) else None
            if declared_n is None or observed == declared_n:
                continue
            relative = f", a relative difference of {(observed - declared_n) / declared_n:+.1%}" if declared_n else ""
            out.append(_qc_issue("completeness.count_mismatch", name,
                                 f"The dictionary declares {label} {_qc_fmt(declared_n)}; the data has {observed} {what}{relative}"))
        # C3: empty cells where a missing code is declared.
        if codes and n_empty:
            out.append(_qc_issue(
                "completeness.empty_where_code_expected", name,
                f"{n_empty} cells ({n_empty / n_rows:.1%} of the rows) are empty although the variable declares "
                f"the missing code{'s' if len(codes) > 1 else ''} {' | '.join(codes)}",
                cells=_qc_cells(txt, empty, row_offset), n_affected=n_empty, n_rows=n_rows))

    # A participant identifier is not a measurement: only its completeness is checked.
    if n_present == 0 or (row is not None and _qc_is_patient_id(row)):
        return out

    # I3: the values against the declared VARTYPE.
    if declared in _QC_FITS and t not in _QC_FITS[declared]:
        examples = ", ".join(f"'{v}'" for v in pd.unique(tokens)[:5])
        note = ("; every value is a whole number between 1800 and 2100: a year, profiled as a number"
                if declared == "datetime" and type_info.get("looks_like_years") else "")
        out.append(_qc_issue("integrity.type_contradicted", name,
                             f"VARTYPE is {declared.upper()}, but the values read as {t} (such as {examples}){note}"))
    if t == "text" and "number_rate" in type_info:
        out.append(_qc_issue(
            "integrity.mixed_content", name,
            f"{type_info['number_rate']:.0%} of the values are numbers and {type_info.get('date_rate', 0):.0%} dates; "
            f"the variable was profiled as free text"))

    # I3: values present but not readable as the variable's type.
    unreadable = None
    if t in ("int", "float"):
        unreadable = parse_numbers(tokens).isna()
    elif t == "date":
        unreadable = parse_dates(tokens)[0].isna()
    if unreadable is not None and bool(unreadable.any()):
        bad = unreadable[unreadable].index
        out.append(_qc_issue("integrity.unreadable_values", name,
                             f"{len(bad)} value(s) could not be read as {t}",
                             cells=_qc_cells(txt, txt.index.isin(bad), row_offset), n_rows=n_rows))

    # I4: decimal point and decimal comma in one numeric column.
    if t in ("int", "float") or declared in ("int", "float"):
        point = tokens.str.match(r"^[+-]?\d+\.\d+$")
        comma_all = tokens.str.match(r"^[+-]?\d+,\d+$")
        comma3 = tokens.str.match(r"^[+-]?\d+,\d{3}$")
        comma = comma_all & ~comma3
        if point.any() and comma.any():
            extra = (f"; {int(comma3.sum())} more have three digits after a comma, which may be a thousands separator"
                     if comma3.any() else "")
            out.append(_qc_issue("integrity.mixed_formats", name,
                                 f"{int(point.sum())} values use a decimal point and {int(comma.sum())} a decimal "
                                 f"comma{extra}; the rows with a decimal comma are listed",
                                 cells=_qc_cells(txt, txt.index.isin(comma[comma].index), row_offset), n_rows=n_rows))

    # I4: several date layouts in one column, and the day/month order.
    if t == "date" or declared == "datetime":
        shapes = tokens.map(_qc_date_shape).dropna()
        counts = shapes.value_counts()
        if len(counts) >= 2:
            minority = shapes[shapes != counts.index[0]].index
            listed = ", ".join(f"{s} ({n})" for s, n in counts.head(6).items())
            out.append(_qc_issue("integrity.mixed_formats", name,
                                 f"Dates are written in several layouts: {listed} (Y is a four-digit year, n a day "
                                 f"or month); the rows not in the most common layout, {counts.index[0]}, are listed",
                                 cells=_qc_cells(txt, txt.index.isin(minority), row_offset), n_rows=n_rows))
    if t == "date":
        order = (type_info.get("dates") or {}).get("order")
        if order in ("month-first", "mixed"):
            m = tokens.str.extract(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}").dropna().astype(int)
            if order == "month-first":
                rows = m.index[m[1] > 12]
                text = "has dates with a second part above 12 and none with a first part above 12, so it was read month first (mm/dd/yyyy)"
            else:
                rows = m.index[m[1] > 12]
                text = ("mixes day-first and month-first dates; the dates that can only be month-first are listed, "
                        "the others were read day first")
            out.append(_qc_issue("integrity.date_order", name, f"The column {text}",
                                 cells=_qc_cells(txt, txt.index.isin(rows), row_offset), n_rows=n_rows))

    # P1: values outside the declared categories.
    categories_raw = _qc_dictionary_value(row, "CATEGORICAL") if row is not None else ""
    if categories_raw:
        allowed = set()
        for entry in categories_raw.split("|"):
            parts = [p.strip() for p in entry.split("=", 1)]
            for p in parts:
                if p:
                    allowed.add(canonical_token(p).lower())
        allowed |= {canonical_token(c).lower() for c in codes}
        keys = tokens.map(lambda v: canonical_token(v).lower())
        undeclared = ~keys.isin(allowed)
        if undeclared.any():
            counts = tokens[undeclared].map(canonical_token).value_counts()
            listed = ", ".join(f"'{v}' ({n})" for v, n in counts.head(8).items())
            more = f" and {len(counts) - 8} more" if len(counts) > 8 else ""
            out.append(_qc_issue("plausibility.undeclared_category_value", name,
                                 f"{len(counts)} value(s) match no declared category or missing code: {listed}{more}",
                                 cells=_qc_cells(txt, txt.index.isin(undeclared[undeclared].index), row_offset),
                                 n_rows=n_rows))

    numbers = parse_numbers(tokens).dropna() if t in ("int", "float") else None

    # P4: values outside the declared MIN to MAX.
    if numbers is not None and len(numbers) and row is not None:
        low_raw, high_raw = _qc_dictionary_value(row, "MIN"), _qc_dictionary_value(row, "MAX")
        low = _qc_number(low_raw) if low_raw else None
        high = _qc_number(high_raw) if high_raw else None
        outside = pd.Series(False, index=numbers.index)
        if low is not None:
            outside |= numbers < low - _qc_rounding_margin(low_raw, low)
        if high is not None:
            outside |= numbers > high + _qc_rounding_margin(high_raw, high)
        if outside.any():
            out.append(_qc_issue("plausibility.outside_declared_range", name,
                                 f"{int(outside.sum())} value(s) lie outside the declared MIN {_qc_fmt(low)} to "
                                 f"MAX {_qc_fmt(high)}; the data runs from {_qc_fmt(float(numbers.min()))} to "
                                 f"{_qc_fmt(float(numbers.max()))}",
                                 cells=_qc_cells(txt, txt.index.isin(outside[outside].index), row_offset),
                                 n_rows=n_rows))

    # P5: dates in the future or before 1900.
    if t == "date":
        dates = parse_dates(tokens)[0].dropna()
        today = pd.Timestamp(_qc_dt.date.today())
        for mask, what in ((dates > today + pd.Timedelta(days=1), "in the future"),
                           (dates < pd.Timestamp(1900, 1, 1), "before 1900")):
            if mask.any():
                out.append(_qc_issue("plausibility.impossible_date", name,
                                     f"{int(mask.sum())} date(s) {what}",
                                     cells=_qc_cells(txt, txt.index.isin(mask[mask].index), row_offset),
                                     n_rows=n_rows))

    if numbers is not None:
        out += _qc_value_issues(name, txt, numbers, codes, n_rows, row_offset)
    return out


def _qc_value_issues(name, txt, numbers, codes, n_rows, row_offset):
    """Undeclared missing codes, negative values in a positive column, extreme outliers."""
    out = []
    if len(numbers) < _QC_MIN_OBSERVATIONS:
        return out
    q1, q3 = float(numbers.quantile(0.25)), float(numbers.quantile(0.75))
    iqr = q3 - q1
    median = float(numbers.median())
    flagged = pd.Series(False, index=numbers.index)

    # A number shaped like a missing code (999, -1, 8888, a sibling of a declared
    # code) at the edge of the column, away from its body.
    for value in sorted(set(numbers.tolist())):
        shape = _qc_sentinel_shape(value)
        sibling = _qc_sibling_code(codes, value)
        if not (shape or sibling):
            continue
        at = numbers == value
        rest = numbers[~at]
        if len(rest) == 0 or (rest.min() < value < rest.max()):
            continue
        if iqr > 0:
            # The shape alone (9.9, 99, -1) is no evidence: HbA1c 9.9 against a
            # median of 5.7 is a plausible value. It counts only far from the
            # body of the column, as the Data quality page judges it. A sibling of
            # a declared code needs only to sit beyond the column's spread.
            if shape and not _qc_stands_apart(value, q1, q3, iqr):
                shape = None
            if not shape and (not sibling or q1 - 3 * iqr <= value <= q3 + 3 * iqr):
                continue
        elif value == median or at.mean() >= 0.5:
            continue
        elif shape and float(value) != int(value):
            # The quartiles have collapsed: only a whole-number code counts by its shape.
            shape = None
            if not sibling:
                continue
        why = shape or ""
        if sibling:
            why = (why + ", and " if why else "") + f"a sibling of the declared code {sibling}"
        out.append(_qc_issue("values.undeclared_missing_code", name,
                             f"{_qc_fmt(value)} occurs {int(at.sum())} time(s) at the edge of the column and is {why}; "
                             f"the dictionary does not declare it as a missing code",
                             cells=_qc_cells(txt, txt.index.isin(at[at].index), row_offset), n_rows=n_rows))
        flagged |= at

    rest = numbers[~flagged]
    # A few negative values in a column that is otherwise positive.
    if len(rest) and rest.min() < 0 < rest.max():
        negative = rest < 0
        if negative.mean() <= 0.05:
            out.append(_qc_issue("values.negative_minimum", name,
                                 f"{int(negative.sum())} negative value(s) in a column whose other "
                                 f"{int((~negative).sum())} values are zero or positive",
                                 cells=_qc_cells(txt, txt.index.isin(negative[negative].index), row_offset),
                                 n_rows=n_rows))
            flagged |= numbers.index.isin(negative[negative].index)

    # Values far beyond the body of the column (not judged when most values sit
    # on one number, where the quartiles collapse).
    if iqr > 0:
        far = (numbers > q3 + _QC_OUTLIER_IQRS * iqr) | (numbers < q1 - _QC_OUTLIER_IQRS * iqr)
        if q1 > 0:
            width = _qc_math.log(q3) - _qc_math.log(q1)
            def detached(v):
                if v <= 0:
                    return True
                gap = (_qc_math.log(v) - _qc_math.log(q3)) if v >= q3 else (_qc_math.log(q1) - _qc_math.log(v))
                return gap / width >= _QC_DETACHED_LOG_IQRS
            far &= numbers.map(detached).astype(bool)
        far &= ~flagged
        if far.any():
            listed = ", ".join(_qc_fmt(v) for v in sorted(set(numbers[far].tolist()))[:8])
            out.append(_qc_issue("values.extreme_outlier", name,
                                 f"{int(far.sum())} value(s) ({listed}) lie more than {_QC_OUTLIER_IQRS:g} interquartile "
                                 f"ranges beyond the quartiles {_qc_fmt(q1)} and {_qc_fmt(q3)} (median {_qc_fmt(median)})",
                                 cells=_qc_cells(txt, txt.index.isin(far[far].index), row_offset), n_rows=n_rows))
    return out


def _qc_dataset_issues(data, dictionary, n_rows, row_offset):
    out = []
    names = {str(c).strip().lower() for c in data.columns}
    name_col = next((c for c in ("VARIABLENAME", "VARIABLE NAME", "VAR NAME") if c in dictionary.columns), None)
    declared = {}
    if name_col:
        for _, row in dictionary.iterrows():
            n = str(row[name_col]).strip()
            if n and n.lower() not in ("nan", "<na>"):
                declared[n.lower()] = (n, row)

    # I1 and I2: names on one side only.
    for key, (n, _row) in sorted(declared.items()):
        if key not in names:
            out.append(_qc_issue("integrity.variable_not_in_data", n, "No column of this name in the data"))
    for c in data.columns:
        if str(c).strip().lower() not in declared:
            out.append(_qc_issue("integrity.column_not_in_dictionary", str(c), "A data column with no entry in the dictionary"))

    # I5: exact copies of an earlier row.
    dup = data.duplicated(keep="first")
    if dup.any():
        keys = pd.util.hash_pandas_object(data, index=False)
        first_of = {}
        for i, k in keys.items():
            first_of.setdefault(k, i)
        cells = [(int(i) + row_offset, f"copy of row {int(first_of[keys[i]]) + row_offset}") for i in dup[dup].index]
        out.append(_qc_issue("integrity.duplicate_rows", None,
                             f"{int(dup.sum())} of {n_rows} rows are exact copies of an earlier row",
                             cells=cells, n_rows=n_rows))

    # I5 and I6: rows per participant, against the dictionary's layout.
    id_col = next((declared[k][0] for k in declared if _qc_is_patient_id(declared[k][1]) and k in names), None)
    if id_col:
        col = data[next(c for c in data.columns if str(c).strip().lower() == id_col.lower())].astype(str).str.strip()
        has_id = col != ""
        if (~has_id).any():
            out.append(_qc_issue("integrity.record_structure", id_col,
                                 f"{int((~has_id).sum())} rows have no participant identifier",
                                 cells=[(int(i) + row_offset, "") for i in col[~has_id].index], n_rows=n_rows))
        per = col[has_id].value_counts()
        multi = per[per > 1]
        if len(multi) and _qc_dictionary_is_wide(dictionary):
            share = len(multi) / len(per)
            repeated = col[has_id & col.isin(multi.index)]
            if share < _QC_LONG_LAYOUT_SHARE:
                # Row numbers only: the identifiers themselves are not listed.
                out.append(_qc_issue("integrity.duplicate_ids", id_col,
                                     f"{len(multi)} participants appear on more than one row "
                                     f"({int(multi.sum()) - len(multi)} extra rows), but the dictionary puts each visit "
                                     f"in its own column, so each participant should have one row; the rows sharing an "
                                     f"identifier are listed",
                                     cells=[(int(i) + row_offset, "") for i in repeated.index], n_rows=n_rows))
            else:
                out.append(_qc_issue("integrity.record_structure", id_col,
                                     f"{len(multi)} of {len(per)} participants ({share:.0%}) have more than one row "
                                     f"(up to {int(per.max())}), so the data looks long, but the dictionary puts visits "
                                     f"in separate columns, which is a wide layout"))

    # C2, dictionary-wide: COUNT + NA should be the number of records.
    for _key, (n, row) in sorted(declared.items()):
        count, na = _qc_dictionary_value(row, "COUNT"), _qc_dictionary_value(row, "NA")
        c, a = (_qc_number(count) if count else None), (_qc_number(na) if na else None)
        if c is not None and a is not None and abs(c + a - n_rows) > max(n_rows, 1) * 0.05:
            out.append(_qc_issue("completeness.count_total_inconsistent", n,
                                 f"COUNT + NA is {_qc_fmt(c + a)} on this row, but the data has {n_rows} records"))
    return out, declared


def run_quality_checks(data, dictionary, variables, load_notes, row_offset):
    """Every clean-room check, as a list of issue records.

    data: the data as read by load_table (text), columns lower-cased.
    dictionary: the data dictionary, columns upper-cased.
    variables: {variable name, lower case: {"type": the inferred type,
        "declared": VARTYPE, "codes": missing codes, "type_info": the info of
        infer_column_type}} for the variables to check.
    load_notes: the notes of load_table.
    row_offset: added to a 0-based row index to give the row number a data
        owner sees (2 for a CSV with its header, 1 for SPSS cases).
    """
    n_rows = len(data)
    out = _qc_reading_issues(load_notes)
    dataset_issues, declared = _qc_dataset_issues(data, dictionary, n_rows, row_offset)
    out += dataset_issues
    columns = {str(c).strip().lower(): c for c in data.columns}
    for name, info in variables.items():
        key = str(name).strip().lower()
        if key not in columns:
            continue
        row = declared.get(key, (None, None))[1]
        try:
            out += _qc_variable_issues(declared.get(key, (name, None))[0], data[columns[key]], info, row, n_rows,
                                       row_offset)
        except Exception as e:
            out.append(_qc_issue("processing.note", name, f"The data-quality checks of {name} failed: {e}"))
    order = {k: i for i, k in enumerate(QC_TYPES)}
    out.sort(key=lambda i: (order.get(i["type"], 999), str(i["variable"]).lower()))
    return out


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def write_quality_report(issues, txt_path, csv_path, title, header_lines=()):
    """data_quality_report.txt (by category, then type) and data_quality_issues.csv (one line per issue)."""
    by_category = {}
    for issue in issues:
        by_category.setdefault(issue["category"], []).append(issue)
    lines = [title, "=" * len(title), ""]
    lines += list(header_lines)
    lines += ["", "SUMMARY", ""]
    for key, label, _d in QC_CATEGORIES:
        found = by_category.get(key, [])
        types = {i["type"] for i in found}
        if key in ("reading", "processing"):
            noun = "note" if len(found) == 1 else "notes"
        else:
            noun = "issue" if len(found) == 1 else "issues"
        lines.append(f"  {label:<22} {len(found):>5} {noun} ({len(types)} type{'s' if len(types) != 1 else ''})")
    for number, (key, label, description) in enumerate(QC_CATEGORIES, start=1):
        found = by_category.get(key, [])
        lines += ["", "", f"{number}. {label.upper()}", "-" * (len(label) + 3), description]
        if not found:
            lines += ["", "  None found."]
            continue
        for type_key in [k for k in QC_TYPES if QC_TYPES[k][0] == key]:
            of_type = [i for i in found if i["type"] == type_key]
            if not of_type:
                continue
            _c, type_label, type_description, spec, level = QC_TYPES[type_key]
            head = f"{type_label}" + (f" ({spec})" if spec else "") + (f", {level}" if level != "info" else "")
            lines += ["", f"  {head}: {len(of_type)}", f"  {type_description}"]
            for issue in of_type:
                where = f"{issue['variable']}: " if issue["variable"] else ""
                lines.append(f"    - {where}{issue['message']}")
                cells = issue.get("cells") or []
                if cells:
                    shown = cells[:QC_MAX_ROWS_TEXT]
                    listed = ", ".join(f"row {r}" + (f" '{v}'" if v != "" and not v.startswith("copy of") else
                                                     (f" ({v})" if v else "")) for r, v in shown)
                    total = issue.get("n_affected") or len(cells)
                    more = f", and {total - len(shown)} more" if total > len(shown) else ""
                    lines.append(f"        {listed}{more}")
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    rows = []
    for issue in issues:
        cells = issue.get("cells") or []
        rows.append({
            "category": issue["category"], "type": issue["type"], "label": issue["label"],
            "spec": issue["spec"], "level": issue["level"], "variable": issue["variable"],
            "message": issue["message"], "n_affected": issue.get("n_affected"),
            "pct_affected": issue.get("pct_affected"),
            "rows": "; ".join(str(r) for r, _v in cells),
            "values": "; ".join(v for _r, v in cells),
            "source": issue.get("source", "clean room"),
        })
    table = pd.DataFrame(rows, columns=["category", "type", "label", "spec", "level", "variable", "message",
                                        "n_affected", "pct_affected", "rows", "values", "source"])
    table["n_affected"] = table["n_affected"].astype("Int64")
    table.to_csv(csv_path, index=False)
