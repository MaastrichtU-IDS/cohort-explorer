"""Checks of the data quality framework (Data Quality Metrics, 19.11.2026) that
need no clean room run of their own: they read what the server already holds,
the cohort's current dictionary, the variable profiling the enclave produced
on the full data, and the cross-study mapping files.

- S1 (additions) and S7 (undeclared sentinel), from the dictionary alone.
- C1 to C3, completeness: missing values, counts against the dictionary's
  COUNT and NA, empty cells where a missing code is declared.
- P1, P4, P5 and P8, plausibility: values outside the declared categories or
  MIN-MAX, dates in the future or before 1900, and a median many times that
  of the same concept in the other cohorts (a unit-scale mismatch).
- M1, M2 and M4, mapping: mapped variables gone from the dictionary, mappings
  whose type, unit or categories no longer match it, and mapped categories
  never observed.

Every function returns issue records in the dashboard's shape: cohort, type,
variable, row, message. The dashboard (data_quality.py) gives them their
category, level and specification id.
"""

from __future__ import annotations

import math
import os
import re
from datetime import date
from typing import Any, Iterable, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_BLANK = {"", "na", "nan", "none", "n/a", "null", "-"}


def _blank(value: Any) -> Optional[str]:
    text = str(value if value is not None else "").strip()
    return None if text.lower() in _BLANK else text


def _number(value: Any) -> Optional[float]:
    if value is None:
        return None
    m = re.match(r"^\s*([-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)", str(value))
    if not m:
        return None
    try:
        out = float(m.group(1).replace(",", "."))
    except ValueError:
        return None
    return out if math.isfinite(out) else None


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "?"
    return str(int(value)) if float(value) == int(value) else f"{value:.4g}"


def _code_key(code: Any) -> str:
    """Compare category codes and observed values the same way: numbers as
    numbers (1, 01 and 1.0 are one), anything else lower-cased and trimmed."""
    text = str(code if code is not None else "").strip().strip("'\"‘’“”").strip()
    n = _number(text) if re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", text) else None
    return repr(n) if n is not None else text.lower()


def _categories(raw: Optional[str]) -> list[tuple[str, str]]:
    """(code, label) of each entry of a CATEGORICAL cell."""
    out = []
    for entry in (raw or "").split("|"):
        entry = entry.strip()
        if not entry:
            continue
        parts = re.split(r"\s*=\s*", entry, maxsplit=1)
        out.append((parts[0].strip(), parts[1].strip() if len(parts) == 2 else parts[0].strip()))
    return out


def _missing_codes(raw: Optional[str]) -> list[str]:
    return [c.strip() for c in (raw or "").split("|") if c.strip()]


def _issue(cohort: str, issue_type: str, variable: Optional[str], row: Optional[int], message: str,
           **extra: Any) -> dict[str, Any]:
    return {"cohort": cohort, "type": issue_type, "variable": variable, "row": row, "message": message, **extra}


# ---------------------------------------------------------------------------
# S1 additions and S7, from the dictionary alone
# ---------------------------------------------------------------------------

_SENTINEL_LABEL = re.compile(r"\b(missing|unknown|not known|not available|n/?a|refused|no answer|"
                             r"not applicable|not recorded|not done|don'?t know)\b", re.I)


def _sentinel_shape(value: Optional[float]) -> Optional[str]:
    from src.suspect_values import _sentinel_shape as shape
    try:
        return shape(value)
    except Exception:
        return None


def dictionary_issues(cohort: str, index: dict[str, Any]) -> list[dict[str, Any]]:
    """S1: UNITS on a variable that is not INT or FLOAT, a UNITS the unit parser
    cannot read, a MISSING code not of the declared VARTYPE. S7: a variable
    with no MISSING declared whose categories or range hold what looks like a
    missing code."""
    from CohortVarLinker.src.units import parse_unit

    issues: list[dict[str, Any]] = []
    for name_lower, entry in index.get("rows", {}).items():
        norm, row_no = entry["norm"], entry["row"]
        variable = _blank(norm.get("VARIABLENAME")) or name_lower
        vartype = (norm.get("VARTYPE") or "").strip().upper()
        units = _blank(norm.get("UNITS"))
        categories = _categories(_blank(norm.get("CATEGORICAL")))
        missing = _missing_codes(_blank(norm.get("MISSING")))

        if units and vartype in ("STR", "DATETIME"):
            issues.append(_issue(cohort, "syntax.units_on_non_numeric", variable, row_no,
                                 f"UNITS is '{units}', but VARTYPE is {vartype}: only INT and FLOAT variables carry a unit."))
        elif units and vartype in ("INT", "FLOAT") and not categories and parse_unit(units) is None:
            issues.append(_issue(cohort, "syntax.unit_not_recognised", variable, row_no,
                                 f"UNITS '{units}' is not a unit the explorer can read (UCUM spelling, such as mg/dL, mmol/L, 10*3/uL)."))

        if vartype in ("INT", "FLOAT"):
            bad = [c for c in missing if _number(c) is None or (vartype == "INT" and not float(_number(c)).is_integer())]
            if bad:
                issues.append(_issue(cohort, "syntax.missing_code_type", variable, row_no,
                                     f"Missing code{'s' if len(bad) > 1 else ''} {', '.join(repr(b) for b in bad)} "
                                     f"{'are' if len(bad) > 1 else 'is'} not {'an integer' if vartype == 'INT' else 'a number'}, "
                                     f"but VARTYPE is {vartype}: the data cannot hold {'them' if len(bad) > 1 else 'it'}."))

        if not missing:
            for code, label in categories:
                value = _number(code) if re.fullmatch(r"\s*[-+]?\d+\s*", code) else None
                shape = _sentinel_shape(value) if value is not None else None
                if shape or _SENTINEL_LABEL.search(label):
                    issues.append(_issue(cohort, "syntax.undeclared_sentinel", variable, row_no,
                                         f"Category '{code}={label}' looks like a missing code, but MISSING is empty: "
                                         f"declare it in MISSING if it stands for missing."))
                    break
            for bound in ("MIN", "MAX"):
                value = _number(norm.get(bound))
                if value is not None and float(value).is_integer() and abs(value) >= 99 and _sentinel_shape(value):
                    issues.append(_issue(cohort, "syntax.undeclared_sentinel", variable, row_no,
                                         f"{bound} is {_fmt(value)}, which looks like a missing code, but MISSING is empty."))
    return issues


# ---------------------------------------------------------------------------
# C1 to C3, P1, P4, P5, from the profiling of one cohort
# ---------------------------------------------------------------------------

# C1: a variable is reported when at least HIGH_MISSINGNESS of its rows hold
# no value and it is at least MISSINGNESS_ABOVE_VISIT emptier than the typical
# variable of its visit. Follow-up visits are emptier through dropout, which the
# framework does not count as missing, so a visit's own level is the yardstick.
HIGH_MISSINGNESS = 0.8
MISSINGNESS_ABOVE_VISIT = 0.4
# A visit needs this many profiled variables for its own typical level; with
# fewer, the cohort's typical level stands in.
MIN_VARIABLES_PER_VISIT = 5
# Relative difference from which a count and the dictionary's COUNT or NA disagree.
COUNT_TOLERANCE = 0.05
# C2, per variable: a difference counts only past both of these, so rounding,
# a few records added or dropped between data freezes, are not reported.
COUNT_MISMATCH_SHARE = 0.10
COUNT_MISMATCH_MIN = 5
# C2, per cohort: when more than this share of the variables with a COUNT or NA
# disagree with the data, the columns evidently describe something else (another
# data freeze, another counting rule); one cohort-level finding replaces them.
COUNT_SYSTEMATIC_SHARE = 0.5
# Margin for comparing observed and declared bounds (single-precision cells).
RANGE_TOLERANCE = 0.01


def _leading_int(value: Any) -> Optional[int]:
    """'12 (3.4%)' or 12 → 12."""
    n = _number(value)
    return int(n) if n is not None else None


def _profile_counts(entry: dict[str, Any], version: str) -> dict[str, Optional[int]]:
    """valid, empty and coded-missing counts, and the row count, from either generation."""
    if version == "v2":
        comp = entry.get("completeness") if isinstance(entry.get("completeness"), dict) else {}
        valid = comp.get("n_valid", entry.get("n"))
        empty, coded, rows = comp.get("n_empty"), comp.get("n_coded_missing"), comp.get("n_rows")
        return {"valid": _leading_int(valid), "empty": _leading_int(empty), "coded": _leading_int(coded),
                "rows": _leading_int(rows), "invalid": _leading_int(comp.get("n_invalid"))}
    valid = _leading_int(entry.get("count of observations (ex. missing/empty)"))
    empty = _leading_int(entry.get("count empty"))
    coded = _leading_int(entry.get("count missing"))
    rows = valid + (empty or 0) + (coded or 0) if valid is not None else None
    return {"valid": valid, "empty": empty, "coded": coded, "rows": rows, "invalid": None}


def _profile_kind(entry: dict[str, Any]) -> str:
    raw = str(entry.get("type") or "").lower()
    for kind in ("numeric", "categorical", "date", "text"):
        if raw.startswith(kind) or (kind == "date" and raw.startswith("datetime")):
            return kind
    return ""


# What the profiling writes for an absent value; not a value of the data.
_PLACEHOLDERS = {"<na>", "<missing>", "nan", "none", "", "<nat>"}


def _rounding_margin(raw: Any, value: float) -> float:
    """How far an observed value may pass a declared bound before it counts:
    half of the bound's last written decimal (MIN 36 allows 35.5, MIN 2.9
    allows 2.85), and at least RANGE_TOLERANCE of the bound."""
    text = str(raw or "").strip()
    m = re.match(r"^[-+]?\d+(?:[.,](\d+))?", text)
    decimals = len(m.group(1)) if m and m.group(1) else 0
    return max(0.5 * 10 ** (-decimals), abs(value) * RANGE_TOLERANCE)


def observed_categories(entry: dict[str, Any], version: str) -> Optional[dict[str, int]]:
    """Each observed value of a categorical variable with its count (v1 gives
    shares only, which are kept as counts of 0)."""
    if version == "v2":
        dist = entry.get("distribution")
        if isinstance(dist, list):
            return {str(d.get("value")): int(d.get("count") or 0) for d in dist if isinstance(d, dict)}
        return None
    balance = entry.get("class balance")
    if isinstance(balance, str) and "->" in balance:
        out = {}
        for line in balance.split("\n"):
            if "->" in line:
                value = line.split("->", 1)[0].strip()
                # Some write the category as a (code, label) pair: keep the code.
                pair = re.match(r"^\(\s*'?([^',]*?)'?\s*,", value)
                if pair:
                    value = pair.group(1).strip()
                if value:
                    out[value] = 0
        return out
    return None


def profile_issues(cohort: str, entries: dict[str, Any], version: str, index: Optional[dict[str, Any]],
                   when: str, stale: bool) -> list[dict[str, Any]]:
    """C1, C2, C3, P1, P4 and P5 for one cohort's profiling, against its dictionary."""
    rows = (index or {}).get("rows", {})
    out: list[dict[str, Any]] = []

    def add(issue_type: str, variable: str, row_no: Optional[int], message: str) -> None:
        out.append(_issue(cohort, issue_type, variable, row_no, f"{message} (profiling of {when})", stale=stale))

    # The number of records: the row count most variables agree on (a few
    # older profilings count some cells twice).
    row_counts = [c["rows"] for c in (_profile_counts(e, version) for e in entries.values() if isinstance(e, dict)) if c["rows"]]
    count_compared = 0
    count_findings: list[tuple[str, Optional[int], str]] = []
    missing_shares: list[tuple[str, Optional[int], float, int, int, int, str]] = []
    n_records: Optional[int] = int(pd.Series(row_counts).mode().iloc[0]) if row_counts else None
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        counts = _profile_counts(entry, version)
        # The older profiling counts the empty cells of a categorical variable
        # among its observations (as a "<na>" category), so its counts add up
        # to more than the records: the non-missing count is then the records
        # less the empty and coded-missing cells.
        if (version != "v2" and n_records and counts["valid"] is not None and counts["rows"]
                and counts["rows"] > n_records):
            counts = dict(counts, valid=max(n_records - (counts["empty"] or 0) - (counts["coded"] or 0), 0),
                          rows=n_records)
        dict_entry = rows.get(str(name).strip().lower())
        norm = dict_entry["norm"] if dict_entry else {}
        row_no = dict_entry["row"] if dict_entry else None
        kind = _profile_kind(entry)

        # C1: collected here, judged against the variable's visit below.
        if counts["rows"]:
            empty, coded = counts["empty"] or 0, counts["coded"] or 0
            visit = (_blank(norm.get("VISITS")) or "").strip().lower() if dict_entry else ""
            missing_shares.append((name, row_no, (empty + coded) / counts["rows"], empty, coded, counts["rows"], visit))

        if not dict_entry:
            continue

        # C2: counts against the dictionary's COUNT and NA, one finding per
        # variable, collected first: whether they are reported depends on how
        # many of the cohort's variables disagree (below).
        declared_count, declared_na = _number(norm.get("COUNT")), _number(norm.get("NA"))
        observed_missing = (counts["empty"] or 0) + (counts["coded"] or 0) if counts["empty"] is not None else None
        parts = []
        compared = False
        for label, declared, observed in (("COUNT", declared_count, counts["valid"]), ("NA", declared_na, observed_missing)):
            if declared is None or observed is None:
                continue
            compared = True
            diff = abs(observed - declared)
            if diff >= COUNT_MISMATCH_MIN and diff > max(declared, 1) * COUNT_MISMATCH_SHARE:
                parts.append(f"{label} {_fmt(declared)} against {observed} "
                             f"{'non-missing' if label == 'COUNT' else 'missing (empty or coded)'} in the data")
        if compared:
            count_compared += 1
            if parts:
                count_findings.append((name, row_no, "The dictionary declares " + "; ".join(parts)))

        # C3: empty cells although a missing code is declared.
        codes = _missing_codes(_blank(norm.get("MISSING")))
        if codes and (counts["empty"] or 0) > 0:
            add("completeness.empty_where_code_expected", name, row_no,
                f"{counts['empty']} cells are empty although the variable declares the missing "
                f"code{'s' if len(codes) > 1 else ''} {' | '.join(codes)}")

        # P1: observed values outside the declared categories.
        categories = _categories(_blank(norm.get("CATEGORICAL")))
        observed = observed_categories(entry, version) if categories else None
        if observed:
            declared = {_code_key(c) for c, _ in categories} | {_code_key(lbl) for _, lbl in categories} | {_code_key(c) for c in codes}
            undeclared = {v: n for v, n in observed.items()
                          if _code_key(v) not in declared and str(v).strip().lower() not in _PLACEHOLDERS}
            if undeclared:
                listed = ", ".join(f"'{v}'" + (f" ({n})" if n else "") for v, n in sorted(undeclared.items(), key=lambda x: -x[1])[:8])
                more = f" and {len(undeclared) - 8} more" if len(undeclared) > 8 else ""
                total = sum(undeclared.values())
                add("plausibility.undeclared_category_value", name, row_no,
                    f"{len(undeclared)} value{'s' if len(undeclared) > 1 else ''} in the data "
                    f"{'match' if len(undeclared) > 1 else 'matches'} no declared "
                    f"category or missing code: {listed}{more}" + (f"; {total} rows in all" if total else ""))

        # P4: observed range outside the declared MIN-MAX.
        if kind == "numeric":
            lo, hi = _number(entry.get("min")), _number(entry.get("max"))
            d_lo, d_hi = _number(norm.get("MIN")), _number(norm.get("MAX"))
            # A declared bound may be a rounded one: allow half of its last decimal.
            below = lo is not None and d_lo is not None and d_lo - lo > _rounding_margin(norm.get("MIN"), d_lo)
            above = hi is not None and d_hi is not None and hi - d_hi > _rounding_margin(norm.get("MAX"), d_hi)
            if below or above:
                add("plausibility.outside_declared_range", name, row_no,
                    f"The data runs from {_fmt(lo)} to {_fmt(hi)}; the dictionary declares MIN {_fmt(d_lo)} and MAX {_fmt(d_hi)}")

        # P5: dates in the future or implausibly early.
        if kind == "date":
            for bound, label in (("max", "latest"), ("min", "earliest")):
                try:
                    stamp = pd.to_datetime(str(entry.get(bound)), errors="coerce")
                except Exception:
                    continue
                if stamp is None or pd.isna(stamp):
                    continue
                value = stamp.date()
                if bound == "max" and value > date.today():
                    add("plausibility.impossible_date", name, row_no, f"The {label} date, {value.strftime('%d.%m.%Y')}, is in the future")
                if bound == "min" and value < date(1900, 1, 1):
                    add("plausibility.impossible_date", name, row_no, f"The {label} date, {value.strftime('%d.%m.%Y')}, is before 1900")

    # C1: against the typical missingness of the variable's visit.
    if missing_shares:
        typical_cohort = float(pd.Series([m[2] for m in missing_shares]).median())
        by_visit: dict[str, list[float]] = {}
        for m in missing_shares:
            by_visit.setdefault(m[6], []).append(m[2])
        typical = {v: float(pd.Series(xs).median()) for v, xs in by_visit.items() if v and len(xs) >= MIN_VARIABLES_PER_VISIT}
        for name, row_no, share, empty, coded, n_rows, visit in missing_shares:
            reference = typical.get(visit, typical_cohort)
            if share < HIGH_MISSINGNESS or share - reference < MISSINGNESS_ABOVE_VISIT:
                continue
            peers = f"the variables of its visit ({visit}) typically miss {reference:.0%}" if visit in typical \
                else f"the cohort's variables typically miss {reference:.0%}"
            add("completeness.high_missingness", name, row_no,
                f"{share:.0%} of the {n_rows} rows hold no value ({empty} empty, {coded} with a missing code), "
                f"while {peers}")

    # C2, per variable or for the whole cohort.
    if count_findings and len(count_findings) > count_compared * COUNT_SYSTEMATIC_SHARE:
        out.append(_issue(cohort, "completeness.count_mismatch", None, None,
                          f"COUNT or NA disagrees with the data for {len(count_findings)} of the {count_compared} "
                          f"variables that declare them (by more than {COUNT_MISMATCH_SHARE:.0%} and "
                          f"{COUNT_MISMATCH_MIN} records). The columns likely describe another data freeze, or count "
                          f"differently (for example zeros or missing codes as NA); the variables are not listed "
                          f"one by one (profiling of {when})", stale=stale))
    else:
        for name, row_no, message in count_findings:
            add("completeness.count_mismatch", name, row_no, message)

    # C2, dictionary-wide: COUNT + NA should be the number of records on every row.
    totals = []
    for entry in rows.values():
        c, n = _number(entry["norm"].get("COUNT")), _number(entry["norm"].get("NA"))
        if c is not None and n is not None:
            totals.append((entry, c + n))
    if totals:
        if n_records:
            reference, basis = float(n_records), f"the {n_records} records the profiling found"
        else:
            values = pd.Series([t for _, t in totals])
            reference, basis = float(values.mode().iloc[0]), "what most variables give"
        for entry, total in totals:
            if abs(total - reference) > max(reference, 1) * COUNT_TOLERANCE:
                variable = _blank(entry["norm"].get("VARIABLENAME")) or "?"
                out.append(_issue(cohort, "completeness.count_total_inconsistent", variable, entry["row"],
                                  f"COUNT + NA is {_fmt(total)} on this row, against {_fmt(reference)}, {basis}"))
    return out


# ---------------------------------------------------------------------------
# P8: unit-scale mismatch across cohorts
# ---------------------------------------------------------------------------

# A median at least this many times above or below the others' is reported.
SCALE_RATIO = 5.0
# Conversion factors worth naming when the ratio lands near one of them.
_KNOWN_FACTORS = [
    (10, "10 (a decimal slip, or mg/dL against mg/L)"), (100, "100"), (1000, "1000 (for example g against mg)"),
    (18.0, "18 (glucose: mg/dL against mmol/L)"), (88.4, "88.4 (creatinine: µmol/L against mg/dL)"),
    (38.67, "38.7 (cholesterol: mg/dL against mmol/L)"), (17.1, "17.1 (bilirubin: µmol/L against mg/dL)"),
]


def unit_scale_issues(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Numeric variables whose median is at least SCALE_RATIO times that of the
    same concept in at least two other cohorts (the median of their medians)."""
    by_concept: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        concept = str(r.get("omop_id") or r.get("concept_code") or "").strip().lower()
        if concept.endswith(".0"):
            concept = concept[:-2]
        median = r.get("median")
        if not concept or concept in _BLANK or median is None or not isinstance(median, (int, float)) or median <= 0:
            continue
        by_concept.setdefault(concept, []).append(r)

    out: list[dict[str, Any]] = []
    for concept, members in by_concept.items():
        per_cohort: dict[str, list[float]] = {}
        units_of: dict[str, set[str]] = {}
        for r in members:
            per_cohort.setdefault(r["cohort"], []).append(float(r["median"]))
            if r.get("units"):
                units_of.setdefault(r["cohort"], set()).add(str(r["units"]))
        if len(per_cohort) < 3:
            continue
        cohort_median = {c: float(pd.Series(v).median()) for c, v in per_cohort.items()}
        for r in members:
            others = [m for c, m in cohort_median.items() if c != r["cohort"]]
            reference = float(pd.Series(others).median())
            if reference <= 0:
                continue
            ratio = float(r["median"]) / reference
            if ratio < SCALE_RATIO and ratio > 1 / SCALE_RATIO:
                continue
            factor = ratio if ratio >= 1 else 1 / ratio
            named = next((label for f, label in _KNOWN_FACTORS if abs(math.log(factor / f)) < math.log(1.35)), None)
            other_units = sorted({u for c, us in units_of.items() if c != r["cohort"] for u in us})
            own_unit = f" {r['units']}" if r.get("units") else ""
            out.append(_issue(
                r["cohort"], "plausibility.unit_scale_mismatch", r["variable"], None,
                f"The median, {_fmt(r['median'])}{own_unit}, is about "
                f"{factor:.0f} times {'higher' if ratio > 1 else 'lower'} than the median of the same concept in "
                f"{len(others)} other cohorts ({_fmt(reference)}{f' {other_units[0]}' if len(other_units) == 1 else ''})"
                + (f"; the factor is close to {named}" if named else "")
                + ". A different unit or scale is likely.",
            ))
    return out


# ---------------------------------------------------------------------------
# M1, M2, M4: the cross-study mapping files against the dictionaries
# ---------------------------------------------------------------------------

def _mapping_files(output_dir: str, cohorts: list[str]) -> list[tuple[str, str, str, float]]:
    """(path, source cohort, target cohort, mtime) of the newest mapping file
    of each pair. File names start with the cohort names, underscore-separated."""
    by_lower = {c.lower(): c for c in cohorts}
    newest: dict[tuple[str, str], tuple[str, float]] = {}
    try:
        names = os.listdir(output_dir)
    except OSError:
        return []
    for name in names:
        if not name.endswith(".csv") or name.endswith(".meta.csv"):
            continue
        parts = name[:-4].split("_")
        found = []
        for p in parts:
            if p.lower() in by_lower:
                found.append(by_lower[p.lower()])
            else:
                break
        if len(found) < 2:
            continue
        path = os.path.join(output_dir, name)
        mtime = os.path.getmtime(path)
        key = (found[0], found[1])
        if key not in newest or mtime > newest[key][1]:
            newest[key] = (path, mtime)
    return [(path, s, t, m) for (s, t), (path, m) in newest.items()]


def _same_categories(a: Optional[str], b: Optional[str]) -> bool:
    return {_code_key(c) for c, _ in _categories(a)} == {_code_key(c) for c, _ in _categories(b)}


def mapping_issues(cohorts: list[str], dictionaries: dict[str, Optional[dict[str, Any]]],
                   observed: dict[str, dict[str, Optional[dict[str, int]]]]) -> tuple[list[dict[str, Any]], set[str]]:
    """M1, M2 and M4 for every pair's newest mapping file, each issue on the
    cohort whose dictionary or data it concerns. Also returns the cohorts that
    some mapping file covers."""
    from CohortVarLinker.src.config import settings as linker_settings

    out: list[dict[str, Any]] = []
    covered: set[str] = set()
    seen: set[tuple] = set()

    def add(cohort: str, issue_type: str, variable: str, row_no: Optional[int], message: str, key: tuple) -> None:
        if key in seen:
            return
        seen.add(key)
        out.append(_issue(cohort, issue_type, variable, row_no, message))

    for path, source, target, _mtime in _mapping_files(linker_settings.output_dir, cohorts):
        covered.update((source, target))
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
        except Exception:
            continue
        file_name = os.path.basename(path)
        for _, rec in df.iterrows():
            for side, cohort, other in (("source", source, target), ("target", target, source)):
                variable = (rec.get(side) or "").strip()
                if not variable:
                    continue
                index = dictionaries.get(cohort)
                entry = (index or {}).get("rows", {}).get(variable.lower())
                where = f"The {source}→{target} mapping ({file_name})"
                if index and entry is None:
                    add(cohort, "mapping.mapped_variable_missing", variable, None,
                        f"{where} maps {variable}, which is no longer in the dictionary of {cohort}.",
                        ("m1", cohort, variable.lower()))
                    continue
                if entry is None:
                    continue
                norm, row_no = entry["norm"], entry["row"]
                changed = []
                mapped_type = (rec.get(f"{side}_data_type") or "").strip()
                if mapped_type and mapped_type.upper() != (norm.get("VARTYPE") or "").strip().upper():
                    changed.append(f"VARTYPE was {mapped_type.upper()}, is now {(norm.get('VARTYPE') or '').upper() or 'empty'}")
                mapped_unit = (rec.get(f"{side}_unit") or "").strip()
                current_unit = (norm.get("UNITS") or "").strip()
                if mapped_unit and mapped_unit.lower() != current_unit.lower():
                    changed.append(f"UNITS was '{mapped_unit}', is now '{current_unit or 'empty'}'")
                mapped_categories = (rec.get(f"{side}_original_categories") or "").strip()
                if mapped_categories and not _same_categories(mapped_categories, norm.get("CATEGORICAL")):
                    changed.append("the categories changed")
                if changed:
                    add(cohort, "mapping.stale_mapping", variable, row_no,
                        f"{where} was made from an older dictionary of {cohort}: {'; '.join(changed)}.",
                        ("m2", cohort, variable.lower(), other))
                # M4: mapped categories never observed in the data.
                seen_values = (observed.get(cohort) or {}).get(variable.lower())
                if mapped_categories and seen_values:
                    keys = {_code_key(v) for v in seen_values}
                    unused = [c for c, _ in _categories(mapped_categories) if _code_key(c) not in keys]
                    if unused:
                        add(cohort, "mapping.mapped_category_unused", variable, row_no,
                            f"{where} maps the categor{'ies' if len(unused) > 1 else 'y'} {', '.join(unused[:8])}"
                            f"{' and more' if len(unused) > 8 else ''}, never observed in the data of {cohort}.",
                            ("m4", cohort, variable.lower()))
    return out, covered
