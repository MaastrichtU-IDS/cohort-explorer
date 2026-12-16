"""Reading cohort data files inside the data clean room.

This file is not imported by the backend at run time: its text is pasted into
every script that runs inside a data clean room, so that all of them read the
data the same way. Keep it self-contained (standard library, pandas, numpy and,
for SPSS, pyreadstat) and free of side effects, and keep its global names
prefixed with _tl_ unless they are meant to be called by the scripts.

The rule it follows: values are never guessed into types while reading.
Every cell comes back as the text it holds, and a blank cell as ''. Turning
text into numbers or dates is a separate, explicit step (infer_column_type,
parse_numbers, parse_integers, parse_dates), so an integer column never turns
into floats, a leading zero is never lost, and a literal "NA" stays "NA" until
the dictionary says it is a missing code.

CSV files are split into fields by the standard library's csv module, which
converts nothing and decides nothing. A file must be a rectangle under its
header: a row with more or fewer values than the header has columns, a column
with values but no name, a name used twice or a quote left open is not worked
around but reported (StructureProblem), every such problem of the file at once.
So are a file that mixes two encodings, the files of a zip archive that do not
name their columns alike, and numbers written with a decimal comma in a column
the dictionary declares INT or FLOAT. A file in a format the scripts do not
read (Excel, OpenDocument, Stata, SAS, Parquet, PDF, compressed, UTF-16, any
binary file) or starting with Excel's "sep=" line is named, with what to upload.

SPSS files are rendered the way SPSS displays them: numbers with the number of
decimals of their display format, N formats with their leading zeros, and
dates in ISO form (YYYY-MM-DD, YYYY-MM-DD HH:MM:SS, YYYY-MM, YYYY-Qn, YYYY-Www)
at the precision that format shows. Value labels are never applied: they are
returned beside the data in the load info.

When a data file or a dictionary is not what the scripts expect, a script does
not work around it and does not raise either: the clean room intercepts an
exception and shows its message badly. It writes the problem to
/output/error-message.txt, prints it, and ends normally (stop_run), so that
whoever pressed Run reads exactly what is wrong. read_or_stop reads a script's
inputs that way; stop_if_stopped passes on the message of an earlier node.

Public functions:
    read_or_stop(data, dictionary) -> (data, info, dictionary), or stops the script
    read_inputs(data, dictionary)  -> (data, info, dictionary, problems), never stops
    stop_run(message)             -> error-message.txt, printed, normal end of the script
    stop_if_stopped(folder, node) -> stops with an earlier node's error-message.txt
    check_dictionary(df, columns) -> the dictionary with its column names normalised
    decimal_comma_problems(df, cols, info, codes) -> a sentence per column with 72,5-style numbers
    is_patient_id(omop_id, concept_code), patient_id_variables(dictionary),
    identifier_columns(df, dictionary), stop_if_identifier_unknown(df, cols, dictionary, what)
    load_table(path)              -> (DataFrame of str, info dict)
    load_data_as_text(path, notes) -> (DataFrame of str, notes)
    parse_numbers(tokens)         -> float Series (NaN where not a number)
    parse_integers(tokens)        -> Int64 Series (<NA> where not an integer)
    parse_dates(tokens)           -> (datetime Series, info dict)
    infer_column_type(tokens)     -> (type, info dict)
    canonical_token(value)        -> "1" for "1", "1.0" and "1.00"
    parse_missing_codes(cell)     -> the codes one MISSING cell declares
    dictionary_missing_codes(df)  -> {variable (lower case): codes}
    missing_code_mask(values, codes), present_tokens(values, codes),
    is_numeric_column(values, codes), cap_outliers(full, part, codes, z)
"""

import csv as _tl_csv
import datetime as _tl_dt
import decimal as _tl_decimal
import math as _tl_math
import os as _tl_os
import re as _tl_re
import sys as _tl_sys
import tempfile as _tl_tempfile
import zipfile as _tl_zipfile

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Problems with the input files, and how a script stops on them
# ---------------------------------------------------------------------------

ERROR_MESSAGE_FILE = "error-message.txt"
_TL_STOP_HEADING = "THE SCRIPT STOPPED WITHOUT COMPUTING ITS RESULTS."


class StructureProblem(ValueError):
    """A data file or a dictionary does not have the structure the scripts expect.

    `problems` holds one sentence per problem, saying what is wrong and where:
    rows, columns, counts and names, never cell values, because whoever runs
    the script need not be the data owner.
    """

    def __init__(self, problems, file=""):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        self.file = file
        listed = "\n".join("- " + p for p in self.problems)
        super().__init__(f"{file}:\n{listed}" if file else listed)


def stop_run(message, output_dir="/output"):
    """End the script normally after writing `message` to <output_dir>/error-message.txt.

    The clean room intercepts an exception and shows its message badly, but it
    shows the files a script wrote. So the message is written there (and
    printed, and added to the room's live log where there is one), and the
    script ends with exit status 0: sys.exit(0) is a normal end, not an error.
    """
    text = f"{_TL_STOP_HEADING}\n\n{str(message).strip()}\n"
    try:
        _tl_os.makedirs(output_dir, exist_ok=True)
        with open(_tl_os.path.join(output_dir, ERROR_MESSAGE_FILE), "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError as e:
        print(f"({ERROR_MESSAGE_FILE} could not be written: {e})")
    print(text, flush=True)
    try:
        with open("/worker/logs", "a", encoding="utf-8") as fh:
            fh.write(text)
    except OSError:
        pass
    _tl_sys.exit(0)


def stop_if_stopped(upstream, node_name, output_dir="/output"):
    """Stop with the message of an earlier node whose results this script needs,
    when that node stopped (it left error-message.txt in its output, `upstream`)."""
    path = _tl_os.path.join(upstream, ERROR_MESSAGE_FILE)
    if not _tl_os.path.isfile(path):
        return
    with open(path, encoding="utf-8", errors="replace") as fh:
        earlier = fh.read().strip()
    if earlier.startswith(_TL_STOP_HEADING):
        earlier = earlier[len(_TL_STOP_HEADING):].strip()
    stop_run(f"This script needs the results of the node {node_name}, which stopped. Its message:\n\n{earlier}",
             output_dir)


def _tl_problems_under(heading, error):
    return heading + "\n" + "\n".join("- " + p for p in error.problems)


def _tl_not_there(name, path, hint):
    # A file another node makes (an airlock fragment, the pooled dataset) is not
    # there when that node stopped: its error-message.txt sits where the file would.
    earlier_path = _tl_os.path.join(_tl_os.path.dirname(path), ERROR_MESSAGE_FILE)
    if _tl_os.path.dirname(path).rstrip("/") not in ("", "/input") and _tl_os.path.isfile(earlier_path):
        with open(earlier_path, encoding="utf-8", errors="replace") as fh:
            earlier = fh.read().strip()
        if earlier.startswith(_TL_STOP_HEADING):
            earlier = earlier[len(_TL_STOP_HEADING):].strip()
        return f"{name} ({path}) was not made: the node that makes it stopped. Its message:\n\n{earlier}"
    return f"{name} ({path}) is not in this clean room: it has not been uploaded yet." + (f" {hint}" if hint else "")


def read_inputs(data=None, dictionary=None, data_name="The data file", dictionary_name="The data dictionary",
                hint=""):
    """A script's data file and/or dictionary, read without stopping.

    Returns (data_df, data_info, dictionary_df, problems). The dictionary is
    checked with check_dictionary, against the data's columns when both are
    read. `problems` holds, as text for whoever runs the script, everything
    that is wrong with either file: a file not uploaded yet, or every
    structural problem found in it. `hint` is added when the data file is
    missing (such as where to select it in the Development tab).
    """
    problems = []
    data_df = data_info = dictionary_df = None
    if data is not None:
        try:
            data_df, data_info = load_table(data)
        except FileNotFoundError:
            problems.append(_tl_not_there(data_name, data, hint))
        except StructureProblem as e:
            problems.append(_tl_problems_under(f"{data_name} ({data}) cannot be read as the scripts expect:", e))
    if dictionary is not None:
        try:
            raw, _info = load_table(dictionary)
            dictionary_df = check_dictionary(raw, list(data_df.columns) if data_df is not None else None)
        except FileNotFoundError:
            problems.append(f"{dictionary_name} ({dictionary}) is not in this clean room: it has not been "
                            "uploaded yet.")
        except StructureProblem as e:
            problems.append(_tl_problems_under(
                f"{dictionary_name} ({dictionary}) does not have the structure the scripts expect:", e))
    if data_df is not None and dictionary_df is not None:
        numbers = decimal_comma_problems(data_df, _tl_declared_numeric_columns(data_df, dictionary_df), data_info,
                                         dictionary_missing_codes(dictionary_df))
        if numbers:
            problems.append(f"{data_name} ({data}) writes numbers in a way the scripts do not read:\n"
                            + "\n".join("- " + p for p in numbers))
    return data_df, data_info, dictionary_df, problems


def read_or_stop(data=None, dictionary=None, data_name="The data file", dictionary_name="The data dictionary",
                 hint=""):
    """read_inputs, stopping the script (stop_run) with every problem of both
    files in one message, so that one round with the data owner fixes them all.
    Returns (data_df, data_info, dictionary_df)."""
    data_df, data_info, dictionary_df, problems = read_inputs(data, dictionary, data_name, dictionary_name, hint)
    if problems:
        stop_run("\n\n".join(problems))
    return data_df, data_info, dictionary_df


# ---------------------------------------------------------------------------
# File kind
# ---------------------------------------------------------------------------

_TL_DATA_EXTENSIONS = (".csv", ".tsv", ".txt", ".sav", ".zsav")


_TL_SAVE_AS_CSV = "Save the sheet as CSV UTF-8 (in Excel: File > Save As > CSV UTF-8) and upload that file."


def _tl_other_format(head, tail):
    # (what the file is, what to do) for a file that is neither CSV text, SPSS
    # nor zip, recognised by its first bytes (Parquet: also its last); None for text.
    if head.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return "text in UTF-32", "Save it as CSV UTF-8 and upload that file."
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return ("text in UTF-16 (as Excel's \"Unicode text\" export writes it)",
                "Save it as CSV UTF-8 (in Excel: File > Save As > CSV UTF-8) and upload that file.")
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "an Excel workbook in the old .xls format (or another Microsoft Office document)", _TL_SAVE_AS_CSV
    if head.startswith(b"<stata_dta>"):
        return "a Stata data file (.dta)", "Export it from Stata as CSV (export delimited) and upload that file."
    if head[:12] == b"\x00" * 12 and head[12:16] == b"\xc2\xea\x81\x60":
        return "a SAS data file (.sas7bdat)", "Export it from SAS as CSV (PROC EXPORT) and upload that file."
    if head.startswith(b"PAR1") and tail.endswith(b"PAR1"):
        return "a Parquet file", "Export it as CSV UTF-8 and upload that file."
    if head.startswith(b"%PDF"):
        return "a PDF document", "Upload the data itself, as a CSV file (UTF-8) or an SPSS .sav file."
    compressed = {b"\x1f\x8b": "a gzip-compressed file", b"7z\xbc\xaf\x27\x1c": "a 7-Zip archive",
                  b"Rar!\x1a\x07": "a RAR archive"}
    for magic, what in compressed.items():
        if head.startswith(magic):
            return what, "Upload the CSV or SPSS file itself, or a zip archive of it."
    if head.startswith(b"BZh") and head[4:10] == b"1AY&SY":
        return "a bzip2-compressed file", "Upload the CSV or SPSS file itself, or a zip archive of it."
    if b"SPSS PORT FILE" in head[:1024]:
        return "an SPSS portable file (.por)", "Open it in SPSS, save it as a .sav file and upload that file."
    if b"\x00" in head:
        return ("not a text file (it holds NUL bytes, as binary files and UTF-16 text without its byte-order "
                "mark do)", "Upload the data as a CSV file (UTF-8) or an SPSS .sav file, or a zip archive of such "
                "files.")
    return None


def _tl_kind(path):
    # Decided from the first bytes, never by trying parsers until one does not
    # fail: a binary file can occasionally get through a CSV parser. A file in a
    # format the scripts do not read stops the reading, naming the format and
    # what to upload instead.
    with open(path, "rb") as fh:
        head = fh.read(4096)
        try:
            fh.seek(-4, 2)
            tail = fh.read(4)
        except OSError:
            tail = b""
    if head[:4] in (b"$FL2", b"$FL3"):
        return "spss"
    # The signature of a zip archive, not just "PK": a CSV may start with a column named PK_ID.
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        return "zip"
    other = _tl_other_format(head, tail)
    if other:
        what, todo = other
        raise StructureProblem(f"The file is {what}, which the clean-room scripts do not read. {todo}",
                               _tl_os.path.basename(path))
    return "csv"


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

_TL_SEPARATORS = (",", ";", "\t", "|")
_TL_SEPARATOR_NAMES = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}
# The csv module refuses a field over 128 KB by default; a free-text cell may be longer.
_TL_CSV_FIELD_LIMIT = 2 ** 31 - 1


def _tl_count_outside_quotes(line, sep):
    n, quoted = 0, False
    for ch in line:
        if ch == '"':
            quoted = not quoted
        elif ch == sep and not quoted:
            n += 1
    return n


def _tl_sniff_separator(path, enc, base):
    # The separator the header (the first line that is not blank) uses most, outside quotes.
    line = ""
    with open(path, encoding=enc, newline="") as fh:
        for candidate in fh:
            if candidate.strip():
                line = candidate
                break
    # Excel's separator hint ("sep=;") would be taken for the header: not worked around.
    hint = line.rstrip("\r\n").strip('"')
    if _tl_re.match(r"(?i)^sep=.?$", hint):
        raise StructureProblem(f"The first line of the file, {hint.strip()}, is Excel's separator hint, not the "
                               "header. Delete that line, so that the header is the first line, and upload the "
                               "file again.", base)
    counts = {s: _tl_count_outside_quotes(line, s) for s in _TL_SEPARATORS}
    sep, best = ",", counts[","]
    for s in _TL_SEPARATORS[1:]:
        if counts[s] > best:
            sep, best = s, counts[s]
    return sep


def _tl_where(row, line):
    # Rows are counted as a spreadsheet shows them: the header is row 1, a blank
    # line is a row, and a cell holding a line break does not start a new one.
    # The line of the file is added when it differs.
    return f"row {row}" if row == line else f"row {row} (line {line} of the file)"


def _tl_header_problems(header):
    # The scripts match names without case and surrounding spaces, so "Age" and
    # "age " are one name to them: two columns sharing it cannot both be read.
    seen, repeated = {}, []
    for pos, name in enumerate(header):
        key = name.strip().lower()
        if not key:
            continue
        if key in seen:
            first = seen[key]
            repeated.append(f"'{header[first]}' (column {first + 1}) and '{name}' (column {pos + 1})")
        else:
            seen[key] = pos
    if not repeated:
        return []
    return [f"The header names a column more than once (names are compared without case and surrounding spaces, "
            f"as the scripts match them): {'; '.join(repeated)}. Give every column a name of its own."]


def _tl_row_count_problem(mismatched, width):
    # mismatched: (row, line, number of values, whether the values past the header's last column are all empty)
    listed = "; ".join(f"{_tl_where(row, line)} has {n}" + (" (the extra ones empty)" if empty else "")
                       for row, line, n, empty in mismatched[:20])
    more = f"; and {len(mismatched) - 20} more row(s)" if len(mismatched) > 20 else ""
    if all(empty for _row, _line, _n, empty in mismatched):
        why = ("These rows end with a separator after the last column, and the header line does not: remove the "
               "separator(s) at the end of these rows, or give the extra column a name in the header.")
    else:
        why = ("A row with more values usually holds the separator inside a value that is not quoted (such as a "
               "decimal comma in a comma-separated file); a row with fewer values usually comes from a value holding "
               "a line break without quotes, which splits one row in two, or from a line that was cut short.")
    return (f"The header has {width} columns, but {len(mismatched)} row(s) have a different number of values "
            f"(rows are counted as in a spreadsheet, the header being row 1): {listed}{more}. {why}")


def _tl_parse_csv(path, enc, sep, base):
    """(DataFrame of str, notes) for a delimited text file that is a rectangle under its header.

    Not worked around but reported, all of them together (StructureProblem):
    - a row with more or fewer values than the header has columns (every such
      row is named, so that one round with the data owner fixes them all);
    - a column holding values but no name in the header;
    - a name the header gives to two columns (without case and surrounding spaces);
    - a quoted value that does not end with its closing quote (the reading
      cannot go on past it);
    - a file without a header line.
    Left out with a note, because they hold nothing: blank lines (which still
    count as rows, so that a record's index plus 2 stays its spreadsheet row),
    and columns with neither a name nor a value (Excel exports those when a
    cell beside the data was ever formatted).
    """
    notes, problems = [], []
    old_limit = _tl_csv.field_size_limit(_TL_CSV_FIELD_LIMIT)
    try:
        with open(path, encoding=enc, newline="") as fh:
            reader = _tl_csv.reader(fh, delimiter=sep, quotechar='"', doublequote=True, strict=True)
            header, width, row = None, 0, 0
            body, rows, n_blank, mismatched = [], [], 0, []
            try:
                for fields in reader:
                    row += 1
                    if not fields or (len(fields) == 1 and not fields[0].strip()):
                        n_blank += 1
                        continue
                    if header is None:
                        header, width = fields, len(fields)
                        problems += _tl_header_problems(header)
                        continue
                    if len(fields) != width:
                        mismatched.append((row, reader.line_num, len(fields),
                                           len(fields) > width and not any(f.strip() for f in fields[width:])))
                        continue
                    body.append(fields)
                    rows.append(row)
            except _tl_csv.Error as e:
                if mismatched:
                    problems.append(_tl_row_count_problem(mismatched, width))
                problems.append(f"{_tl_where(row + 1, reader.line_num).capitalize()} could not be read ({e}): a "
                                'quoted value must end with its closing quote, and a quote inside it must be doubled '
                                '(""). The rows after it were not read.')
                raise StructureProblem(problems, base) from None
    finally:
        _tl_csv.field_size_limit(old_limit)
    if header is None:
        raise StructureProblem("The file is empty: it has no header line.", base)
    if mismatched:
        problems.append(_tl_row_count_problem(mismatched, width))

    # Index: the spreadsheet row minus 2, kept as 0, 1, 2, ... unless blank
    # lines skipped between records have made the two differ.
    contiguous = not rows or (rows[0] == 2 and rows[-1] == len(rows) + 1)
    df = pd.DataFrame(body, columns=range(width), dtype=object,
                      index=None if contiguous else [r - 2 for r in rows])
    del body
    keep, n_dropped = [], 0
    for pos, name in enumerate(header):
        if not name.strip():
            n_filled = int(df[pos].str.strip().astype(bool).sum())
            if not n_filled:
                n_dropped += 1
                continue
            problems.append(f"Column {pos + 1} has no name in the header but holds a value in {n_filled} row(s): "
                            "give it a name, or delete the column if it is not data.")
        keep.append(pos)
    if problems:
        raise StructureProblem(problems, base)
    if n_dropped:
        df = df.iloc[:, keep]
        notes.append(f"{base}: {n_dropped} column(s) with neither a name in the header nor a value in any row were "
                     "left out.")
    df.columns = [header[pos] for pos in keep]
    if n_blank:
        notes.append(f"{base}: {n_blank} blank line(s) were skipped; row numbers still count them, as a "
                     "spreadsheet does.")
    return df, notes


def _tl_mixed_utf8_lines(path):
    # The lines (of the file, from 1) that are not UTF-8 in a file whose other
    # lines hold UTF-8 characters beyond ASCII, such as ü written as UTF-8: a file
    # mixing two encodings. [] for a file with no UTF-8 character beyond ASCII,
    # which is one in a single-byte encoding (Windows-1252) throughout.
    bad, utf8_beyond_ascii = [], False
    with open(path, "rb") as fh:
        for number, line in enumerate(fh, start=1):
            try:
                text = line.decode("utf-8")
            except UnicodeDecodeError:
                bad.append(number)
                continue
            if not utf8_beyond_ascii and any(ord(ch) > 127 for ch in text):
                utf8_beyond_ascii = True
    return bad if utf8_beyond_ascii else []


def _tl_read_csv(path, notes, info):
    # Every cell is the text between its separators: an empty cell arrives as ''
    # and "NA", "null", "007" or "9007199254740993" arrive exactly as written.
    decode_errors = []
    base = _tl_os.path.basename(path)
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            sep = _tl_sniff_separator(path, enc, base)
            df, parse_notes = _tl_parse_csv(path, enc, sep, base)
        except UnicodeDecodeError as e:
            if enc == "utf-8-sig":
                # Not UTF-8 throughout. A file in Windows-1252 throughout is read
                # as such below; one that mixes the two encodings is not read at
                # all, since either half would come out garbled (Zürich as ZÃ¼rich).
                mixed = _tl_mixed_utf8_lines(path)
                if mixed:
                    listed = ", ".join(map(str, mixed[:20])) + (f" and {len(mixed) - 20} more" if len(mixed) > 20 else "")
                    raise StructureProblem(
                        f"The file mixes two encodings: it is UTF-8 text except on {len(mixed)} line(s) of the file "
                        f"({listed}), whose characters beyond ASCII, such as accented letters, are in another "
                        "encoding (such as Windows-1252), probably pasted or appended from another file. Read as "
                        "one encoding, either those lines or all the others would come out garbled (Zürich as "
                        "ZÃ¼rich). Correct the characters on those lines and save the file as UTF-8 (in Excel: "
                        "CSV UTF-8).", base) from None
            decode_errors.append(f"{enc}: {str(e)[:160]}")
            continue
        info["encoding"] = "utf-8" if enc == "utf-8-sig" else enc
        info["separator"] = sep
        if enc != "utf-8-sig":
            notes.append(f"{base} is not valid UTF-8; it was read as {enc}. Check accented characters in text values.")
        if sep != ",":
            notes.append(f"{base} was read with a {_TL_SEPARATOR_NAMES[sep]} separator.")
        notes.extend(parse_notes)
        return df
    raise StructureProblem(f"The file could not be decoded as text ({' | '.join(decode_errors)}). Save it as "
                           "UTF-8 text (in Excel: CSV UTF-8).", base)


# ---------------------------------------------------------------------------
# SPSS
# ---------------------------------------------------------------------------

# SPSS stores dates, times and durations as seconds since 14 October 1582.
_TL_SPSS_ORIGIN = _tl_dt.datetime(1582, 10, 14)
_TL_SPSS_FORMAT_RE = _tl_re.compile(r"^([A-Z]+)(\d*)(?:\.(\d+))?$")
_TL_SPSS_DATE = ("DATE", "ADATE", "EDATE", "JDATE", "SDATE")
_TL_SPSS_DATETIME = ("DATETIME", "YMDHMS")
_TL_SPSS_DURATION = ("TIME", "DTIME", "MTIME")
_TL_SPSS_CALENDAR = _TL_SPSS_DATE + _TL_SPSS_DATETIME + ("MOYR", "QYR", "WKYR")
# Seconds since 1582-10-14 for 1900-01-01 and 2100-01-01: a numeric variable
# without a date format whose values all fall in between, on whole days, is
# probably a date that lost its format.
_TL_SPSS_SECS_1900 = 10010390400.0
_TL_SPSS_SECS_2100 = 16321795200.0


def _tl_spss_format(fmt):
    m = _TL_SPSS_FORMAT_RE.match(str(fmt or "").strip().upper())
    if not m:
        return None, None, None
    width = int(m.group(2)) if m.group(2) else None
    decimals = int(m.group(3)) if m.group(3) else 0
    return m.group(1), width, decimals


def _tl_plain_number(x):
    # Shortest text that reads back as the same double, never in scientific
    # notation: 1.0 -> "1", 1e-05 -> "0.00001".
    return np.format_float_positional(float(x), trim="-")


def _tl_fixed_decimals(x, decimals):
    # x with exactly `decimals` decimals, rounded half away from zero as SPSS
    # displays it. Rounding starts from the shortest repr, so 2.675 displays as
    # 2.68 as in SPSS, not 2.67 as its binary value would round.
    # Returns (text, whether the displayed value differs from the stored one).
    try:
        exact = _tl_decimal.Decimal(repr(float(x)))
        with _tl_decimal.localcontext() as ctx:
            ctx.prec = 80
            shown = exact.quantize(_tl_decimal.Decimal(1).scaleb(-decimals),
                                   rounding=_tl_decimal.ROUND_HALF_UP)
    except (_tl_decimal.InvalidOperation, ValueError, OverflowError):
        return _tl_plain_number(x), False
    text = format(shown, "f")
    if text.startswith("-") and shown == 0:
        text = text[1:]
    return text, shown != exact


def _tl_to_spss_seconds(v):
    # Older pyreadstat versions cannot hand dates back raw; turn what they
    # return into SPSS seconds so that every path renders the same way.
    if isinstance(v, np.datetime64):
        v = pd.Timestamp(v)
    if isinstance(v, np.timedelta64):
        v = pd.Timedelta(v)
    if isinstance(v, pd.Timestamp):
        v = v.to_pydatetime()
    if isinstance(v, _tl_dt.datetime):
        return (v.replace(tzinfo=None) - _TL_SPSS_ORIGIN).total_seconds()
    if isinstance(v, _tl_dt.date):
        return (_tl_dt.datetime(v.year, v.month, v.day) - _TL_SPSS_ORIGIN).total_seconds()
    if isinstance(v, _tl_dt.time):
        return v.hour * 3600 + v.minute * 60 + v.second + v.microsecond / 1e6
    if isinstance(v, _tl_dt.timedelta):
        return v.total_seconds()
    return float(v)


def _tl_seconds_text(secs, decimals):
    if decimals:
        return f"{secs:0{3 + decimals}.{decimals}f}"
    return f"{int(secs):02d}"


def _tl_render_calendar(secs, name, width, decimals):
    if name in _TL_SPSS_DATETIME:
        show_secs = width is None or width >= (20 if name == "DATETIME" else 19)
        if show_secs:
            secs = round(secs, decimals)
        else:
            secs = round(secs / 60.0) * 60.0
            decimals = 0
        moment = _TL_SPSS_ORIGIN + _tl_dt.timedelta(seconds=secs)
        text = f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d} {moment.hour:02d}:{moment.minute:02d}"
        if show_secs:
            text += ":" + _tl_seconds_text(moment.second + moment.microsecond / 1e6, decimals)
        return text
    # Date-only formats show the day the value falls on, whatever its time.
    day = (_TL_SPSS_ORIGIN + _tl_dt.timedelta(seconds=_tl_math.floor(secs))).date()
    if name == "MOYR":
        return f"{day.year:04d}-{day.month:02d}"
    if name == "QYR":
        return f"{day.year:04d}-Q{(day.month - 1) // 3 + 1}"
    if name == "WKYR":
        # SPSS weeks start on 1 January: week n holds days 7(n-1)+1 to 7n.
        return f"{day.year:04d}-W{(day.timetuple().tm_yday - 1) // 7 + 1:02d}"
    return f"{day.year:04d}-{day.month:02d}-{day.day:02d}"


def _tl_render_duration(secs, name, width, decimals):
    sign = "-" if secs < 0 else ""
    secs = abs(secs)
    show_secs = name == "MTIME" or width is None or width >= (11 if name == "DTIME" else 8)
    secs = round(secs, decimals) if show_secs else round(secs / 60.0) * 60.0
    minutes_total = int(secs // 60)
    rest = secs - minutes_total * 60
    if name == "MTIME":
        return f"{sign}{minutes_total:02d}:{_tl_seconds_text(rest, decimals)}"
    hours, minutes = divmod(minutes_total, 60)
    if name == "DTIME":
        days, hours = divmod(hours, 24)
        text = f"{days} {hours:02d}:{minutes:02d}"
    else:
        text = f"{hours:02d}:{minutes:02d}"
    if show_secs:
        text += ":" + _tl_seconds_text(rest, decimals)
    return sign + text


def _tl_spss_cell_renderer(fmt):
    # Returns a function value -> (text, rounded_for_display, unconvertible).
    name, width, decimals = _tl_spss_format(fmt)

    if name in _TL_SPSS_CALENDAR or name in _TL_SPSS_DURATION:
        def render(v):
            try:
                secs = _tl_to_spss_seconds(v)
                if name in _TL_SPSS_DURATION:
                    return _tl_render_duration(secs, name, width, decimals), False, False
                return _tl_render_calendar(secs, name, width, decimals), False, False
            except (OverflowError, ValueError, TypeError):
                return _tl_plain_number(_tl_to_spss_seconds(v)), False, True
        return render

    if name == "N" and width:
        # Restricted numeric: SPSS shows leading zeros up to the width (IDs).
        def render(v):
            x = float(v)
            text, changed = _tl_fixed_decimals(x, decimals)
            if x >= 0 and not decimals:
                text = text.zfill(width)
            return text, changed, False
        return render

    if name is None or name == "E" or width is None:
        def render(v):
            return _tl_plain_number(v), False, False
        return render

    # F, COMMA, DOT, DOLLAR, PCT, CCA to CCE, WKDAY, MONTH and the rest: the
    # number with the decimals of the display format. Grouping and currency
    # symbols are display decoration and are left out.
    def render(v):
        text, changed = _tl_fixed_decimals(v, decimals)
        return text, changed, False
    return render


def _tl_render_spss_column(col, fmt, is_string):
    present = col.notna()
    out = pd.Series("", index=col.index, dtype=object)
    if not present.any():
        return out, 0, 0
    if is_string:
        # SPSS pads strings with spaces to the variable's width.
        out[present] = col[present].map(lambda v: str(v).rstrip())
        return out, 0, 0
    render = _tl_spss_cell_renderer(fmt)
    texts, rounded, bad = {}, {}, {}
    for u in pd.unique(col[present]):
        texts[u], rounded[u], bad[u] = render(u)
    values = col[present]
    out[present] = values.map(texts)
    return out, int(values.map(rounded).sum()), int(values.map(bad).sum())


def _tl_spss_problem(pyreadstat, path, error):
    # What to tell the data owner when pyreadstat cannot read a .sav file. Its
    # text in another encoding than the one the file declares is said as such
    # (no other encoding is tried: that would be guessing); anything else is a
    # damaged or incomplete file.
    detail = f"{type(error).__name__}: {error}"
    if any(word in str(error).lower() for word in ("encoding", "character set", "iconv")):
        declared = None
        try:
            _df, meta = pyreadstat.read_sav(path, metadataonly=True)
            declared = getattr(meta, "file_encoding", None)
        except Exception:
            pass
        said = f"declares its text as {declared}" if declared else "declares an encoding for its text"
        return (f"The SPSS file {said}, but some of its text (variable labels, value labels or string values) is "
                f"in another encoding ({detail}). Open it in SPSS with Unicode mode on (Edit > Options > Language > "
                "Unicode), save it again as .sav and upload that file.")
    return (f"The file starts like an SPSS .sav file but could not be read ({detail}). It may be damaged or cut "
            "short: save it again from SPSS and upload it again.")


def _tl_read_spss(path, notes, info):
    base = _tl_os.path.basename(path)
    try:
        import pyreadstat  # noqa: PLC0415 (only SPSS files need it)
    except ImportError:
        raise StructureProblem("The file is an SPSS file, but this clean room's Python environment has no "
                               "pyreadstat to read it: tell the Cohort Explorer team.", base) from None
    # user_missing=True keeps SPSS user-defined missing values as their codes;
    # apply_value_formats=False keeps codes instead of value labels. Dates are
    # taken raw and rendered here: pyreadstat converts only some SPSS date
    # formats (MOYR, QYR and WKYR come back as seconds since 1582).
    try:
        try:
            df, meta = pyreadstat.read_sav(path, user_missing=True, apply_value_formats=False,
                                           disable_datetime_conversion=True)
        except TypeError:
            df, meta = pyreadstat.read_sav(path, user_missing=True, apply_value_formats=False)
    except Exception as e:
        raise StructureProblem(_tl_spss_problem(pyreadstat, path, e), base) from None
    formats = dict(getattr(meta, "original_variable_types", None) or {})
    storage = dict(getattr(meta, "readstat_variable_types", None) or {})
    out = pd.DataFrame(index=df.index)
    columns = {}
    rounded_by_var, bad_by_var, formatless_dates = {}, {}, []
    for c in df.columns:
        fmt = formats.get(c)
        is_string = storage.get(c) == "string" or (storage.get(c) is None and df[c].dtype == object
                                                    and str(fmt or "").upper().startswith("A"))
        rendered, n_rounded, n_bad = _tl_render_spss_column(df[c], fmt, is_string)
        columns[str(c)] = rendered
        if n_rounded:
            rounded_by_var[str(c)] = (fmt, n_rounded)
        if n_bad:
            bad_by_var[str(c)] = (fmt, n_bad)
        name = _tl_spss_format(fmt)[0]
        if not is_string and name not in _TL_SPSS_CALENDAR and name not in _TL_SPSS_DURATION:
            vals = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(vals) and vals.between(_TL_SPSS_SECS_1900, _TL_SPSS_SECS_2100).all() \
                    and bool((vals % 86400 == 0).all()):
                formatless_dates.append("{} ({})".format(c, fmt or "no format"))
    if columns:
        out = pd.concat(columns, axis=1)
    base = _tl_os.path.basename(path)
    for c, (fmt, n) in rounded_by_var.items():
        notes.append(f"SPSS variable {c}: {n} value(s) hold more decimals than its display format {fmt} shows; "
                     "they were read as displayed in SPSS.")
    for c, (fmt, n) in bad_by_var.items():
        notes.append(f"SPSS variable {c}: {n} value(s) could not be turned into the date or time its format {fmt} "
                     "declares; they were kept as numbers.")
    if formatless_dates:
        notes.append("SPSS variable(s) {} hold whole-day values in the range SPSS uses for dates between 1900 "
                     "and 2100, but have no date format; they were kept as the numbers SPSS displays. Give them a "
                     "date format in SPSS if they are dates.".format(", ".join(formatless_dates)))
    info["encoding"] = getattr(meta, "file_encoding", None)
    info["spss"] = {
        "formats": {str(k): v for k, v in formats.items()},
        "value_labels": {str(k): v for k, v in (getattr(meta, "variable_value_labels", None) or {}).items()},
        "user_missing_values": {str(k): v for k, v in (getattr(meta, "missing_user_values", None) or {}).items()},
        "user_missing_ranges": {str(k): v for k, v in (getattr(meta, "missing_ranges", None) or {}).items()},
    }
    notes.append(f"{base} read as SPSS: codes kept (value labels not applied), user-defined missing values kept as "
                 "their codes, numbers and dates as SPSS displays them.")
    return out


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def _tl_read_one(path, notes, info):
    kind = _tl_kind(path)
    if kind == "spss":
        return _tl_read_spss(path, notes, info), "spss"
    if kind == "zip":
        raise StructureProblem("The file is a zip archive inside a zip archive.", _tl_os.path.basename(path))
    return _tl_read_csv(path, notes, info), "csv"


def _tl_column_differences(first_file, first, name, names):
    # How one file of an archive names its columns differently from the first file.
    # Names are compared exactly as written: "Age" and "age" would be stacked into
    # two columns, each blank in the other file's rows.
    def key(s):
        return s.strip().lower()

    only_first, only_here = sorted(set(first) - set(names)), sorted(set(names) - set(first))
    alike = [(a, b) for a in only_first for b in only_here if key(a) == key(b)]
    missing = [a for a in only_first if all(key(a) != key(b) for b in only_here)]
    extra = [b for b in only_here if all(key(b) != key(a) for a in only_first)]
    parts = []
    if alike:
        parts.append("written differently: " + ", ".join(f"{a!r} in {first_file} is {b!r} here" for a, b in alike))
    if missing:
        parts.append("missing here: " + ", ".join(repr(a) for a in missing))
    if extra:
        parts.append(f"not in {first_file}: " + ", ".join(repr(b) for b in extra))
    return (f"{name} does not name its columns as {first_file} does ({'; '.join(parts)}). The files of an archive "
            "are stacked under one header, so they must name their columns exactly alike (in any order).")


def _tl_office_document(zf):
    # (what the file is, what to do) for an office document, which is a zip archive
    # inside (.xlsx, .ods, .docx); None for an archive of files.
    names = set(zf.namelist())
    if "xl/workbook.xml" in names:
        return "an Excel workbook (.xlsx)", _TL_SAVE_AS_CSV
    mimetype = zf.read("mimetype")[:100] if "mimetype" in names else b""
    if mimetype.startswith(b"application/vnd.oasis.opendocument.spreadsheet"):
        return ("an OpenDocument spreadsheet (.ods)",
                "Save the sheet as CSV, with UTF-8 as its character set, and upload that file.")
    if "word/document.xml" in names or mimetype.startswith(b"application/vnd.oasis.opendocument"):
        return "a text document", "Upload the data itself, as a CSV file (UTF-8) or an SPSS .sav file."
    return None


def _tl_read_zip(path, notes, info):
    base = _tl_os.path.basename(path)
    with _tl_tempfile.TemporaryDirectory() as tmpdir:
        try:
            with _tl_zipfile.ZipFile(path, "r") as zf:
                office = _tl_office_document(zf)
                if office:
                    raise StructureProblem(f"The file is {office[0]}, which the clean-room scripts do not read. "
                                           f"{office[1]}", base)
                zf.extractall(tmpdir)
        except (_tl_zipfile.BadZipFile, RuntimeError, NotImplementedError) as e:
            # RuntimeError: a password; NotImplementedError: a compression method zipfile lacks.
            raise StructureProblem(f"The file starts like a zip archive but could not be unpacked "
                                   f"({type(e).__name__}: {e}).", base) from None
        data_files, other_files = [], []
        for root, _dirs, files in _tl_os.walk(tmpdir):
            if "__MACOSX" in root.split(_tl_os.sep):
                continue
            for fn in files:
                if not fn.startswith(".") and fn.lower().endswith(_TL_DATA_EXTENSIONS):
                    data_files.append(_tl_os.path.join(root, fn))
                elif not fn.startswith("."):
                    other_files.append(_tl_os.path.relpath(_tl_os.path.join(root, fn), tmpdir))
        if not data_files:
            held = sorted(other_files)
            listed = (": it holds " + ", ".join(held[:10]) + (f" and {len(held) - 10} more" if len(held) > 10 else "")
                      if held else ": it is empty")
            raise StructureProblem(f"The zip archive holds no CSV or SPSS file (.csv, .tsv, .txt, .sav, .zsav){listed}. "
                                   "Put the data in it as CSV (UTF-8) or SPSS .sav files.", base)
        data_files = sorted(data_files)
        # Every file is read, so that the problems of all of them come at once.
        frames, problems, first, first_file = [], [], None, None
        for data_file in data_files:
            name = _tl_os.path.relpath(data_file, tmpdir)
            try:
                d, _kind = _tl_read_one(data_file, notes, info)
            except StructureProblem as e:
                problems += [f"{name}: {p}" for p in e.problems]
                continue
            names = [str(c) for c in d.columns]
            if first is None:
                first, first_file = names, name
            elif set(names) != set(first):
                problems.append(_tl_column_differences(first_file, first, name, names))
            frames.append(d)
        if problems:
            raise StructureProblem(problems, base)
        info["files"] = [_tl_os.path.basename(f) for f in data_files]
        if len(frames) > 1:
            notes.append(f"{len(frames)} data files in the archive were stacked: {', '.join(info['files'])}.")
        return pd.concat(frames, ignore_index=True).fillna("")


def load_table(path):
    """Read a CSV, SPSS (.sav/.zsav) or zip file into a DataFrame of strings.

    Every cell is the text the file holds and a blank cell is ''. Returns
    (df, info): info['format'] is 'csv', 'spss' or 'zip', info['notes'] lists
    what the reader noticed (fit for a data-issues report; counts and names
    only, never values), and for SPSS info['spss'] holds the display formats,
    value labels and user-missing declarations, none of them applied.
    For a CSV, a record's index plus 2 is its row in a spreadsheet (the header
    is row 1; skipped blank lines still count); for SPSS, index plus 1 is the
    case number. A zip archive's files are stacked and numbered anew.
    Raises FileNotFoundError when the file is not there, and StructureProblem,
    listing every problem found, when it is not a table the scripts can read.
    """
    notes = []
    info = {"notes": notes, "path": path, "spss": None}
    if not _tl_os.path.exists(path):
        raise FileNotFoundError(
            f"{path} does not exist: the data of this cohort has not been provisioned yet (or the node is empty).")
    if _tl_os.path.isdir(path):
        files = sorted(f for f in _tl_os.listdir(path) if not f.startswith("."))
        if not files:
            raise FileNotFoundError(f"{path} is an empty directory")
        notes.append(f"{path} is a directory with {len(files)} file(s); {files[0]} was read.")
        path = _tl_os.path.join(path, files[0])
    kind = _tl_kind(path)
    info["format"] = kind
    if kind == "zip":
        df = _tl_read_zip(path, notes, info)
    else:
        df, _kind = _tl_read_one(path, notes, info)
    return df, info


def load_data_as_text(file_path, notes=None):
    """load_table, returning (df, notes) with the reader's notes appended to `notes`."""
    if notes is None:
        notes = []
    df, info = load_table(file_path)
    notes.extend(info["notes"])
    return df, notes


# ---------------------------------------------------------------------------
# From text to numbers and dates
# ---------------------------------------------------------------------------

_TL_INT_RE = r"^[+-]?\d+(?:\.0+)?$"
_TL_NUMBER_RE = r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$"


def _tl_text(tokens):
    return pd.Series(tokens).astype("string").str.strip()


def parse_numbers(tokens):
    """Floats; NaN where a token is not a plain number ("inf", "nan", "1_000" and "12,5" are not)."""
    txt = _tl_text(tokens)
    ok = txt.str.match(_TL_NUMBER_RE).fillna(False).astype(bool)
    out = pd.Series(np.nan, index=txt.index, dtype="float64")
    if ok.any():
        out[ok] = pd.to_numeric(txt[ok].astype(str), errors="coerce")
    return out


def parse_integers(tokens):
    """Exact integers (Int64, no detour through floats); <NA> where a token is not an integer.

    A column holding an integer beyond the int64 range comes back as floats
    (parse_numbers), the only type that can hold it.
    """
    txt = _tl_text(tokens)
    ok = txt.str.match(_TL_INT_RE).fillna(False).astype(bool)
    out = pd.Series(pd.NA, index=txt.index, dtype="Int64")
    if ok.any():
        digits = txt[ok].astype(str).str.replace(r"\.0+$", "", regex=True).str.lstrip("+")
        try:
            out[ok] = pd.array([int(x) for x in digits], dtype="Int64")
        except (OverflowError, TypeError, ValueError):
            return parse_numbers(tokens)
    return out


_TL_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
              "sep": 9, "oct": 10, "nov": 11, "dec": 12, "mrt": 3, "mei": 5, "okt": 10,
              "mai": 5, "dez": 12, "mär": 3}
_TL_TIME = r"(?:[ T](\d{1,2}):(\d{2})(?::(\d{2})(?:[.,](\d{1,6}))?)?(?:\s*(?:Z|[+-]\d{2}:?\d{2}))?)?"
_TL_DATE_PATTERNS = [
    ("ymd", _tl_re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})" + _TL_TIME + r"$")),
    ("xy4", _tl_re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})" + _TL_TIME + r"$")),
    ("xy2", _tl_re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2})" + _TL_TIME + r"$")),
    ("dmony", _tl_re.compile(r"^(\d{1,2})[-/. ]([A-Za-zä]{3,9})\.?[-/. ](\d{4}|\d{2})" + _TL_TIME + r"$")),
    ("mondy", _tl_re.compile(r"^([A-Za-zä]{3,9})\.? (\d{1,2}),? (\d{4})" + _TL_TIME + r"$")),
    ("ym", _tl_re.compile(r"^(\d{4})-(\d{1,2})$")),
    ("mony", _tl_re.compile(r"^([A-Za-zä]{3,9})\.?[ -](\d{4})$")),
    ("yq", _tl_re.compile(r"^(\d{4})-?Q([1-4])$")),
    ("yw", _tl_re.compile(r"^(\d{4})-?W(\d{1,2})$")),
]


def _tl_month(word):
    return _TL_MONTHS.get(str(word).strip(".").lower()[:3])


def _tl_year(text):
    y = int(text)
    if len(text) == 2:
        # Two-digit years: the latest year not after the current one.
        this_year = _tl_dt.date.today().year
        y += (this_year // 100) * 100
        if y > this_year:
            y -= 100
    return y


def _tl_timestamp(y, m, d, time_groups):
    hh, mm, ss, frac = (list(time_groups) + [None] * 4)[:4]
    micro = int((frac or "0").ljust(6, "0")[:6])
    try:
        return pd.Timestamp(year=y, month=m, day=d, hour=int(hh or 0), minute=int(mm or 0),
                            second=int(ss or 0), microsecond=micro)
    except (ValueError, OverflowError):
        return None


def _tl_match_date(token):
    for shape, rx in _TL_DATE_PATTERNS:
        m = rx.match(token)
        if m:
            return shape, m.groups()
    return None, None


def parse_dates(tokens):
    """Datetimes; NaT where a token is not a date.

    A date needs a year and at least a month: a bare year ("1956") or a time of
    day ("08:30") is not a date. For d/m/y versus m/d/y the whole column is
    looked at. Day first is the default (the cohorts are European): a column is
    read month first only when some value has a second part above 12 and none
    a first part above 12. A column with both ('mixed') reads each such value
    the only way it can be read and the rest day first.
    Returns (dates, info) where info has 'order' ('day-first', 'month-first',
    'mixed' or None), 'ambiguous' and 'n_unparsed'.
    """
    txt = _tl_text(tokens)
    uniq = [u for u in pd.unique(txt.dropna()) if u != ""]
    matched = {}
    day_first_votes = month_first_votes = 0
    for u in uniq:
        shape, groups = _tl_match_date(u)
        if shape is None:
            continue
        matched[u] = (shape, groups)
        if shape in ("xy4", "xy2"):
            a, b = int(groups[0]), int(groups[1])
            if a > 12 >= b:
                day_first_votes += 1
            elif b > 12 >= a:
                month_first_votes += 1
    if day_first_votes and month_first_votes:
        order = "mixed"
    elif month_first_votes:
        order = "month-first"
    elif day_first_votes or any(s in ("xy4", "xy2") for s, _g in matched.values()):
        order = "day-first"
    else:
        order = None
    ambiguous = order == "day-first" and not day_first_votes

    parsed = {}
    for u, (shape, g) in matched.items():
        ts = None
        if shape == "ymd":
            ts = _tl_timestamp(int(g[0]), int(g[1]), int(g[2]), g[3:])
        elif shape in ("xy4", "xy2"):
            a, b, y = int(g[0]), int(g[1]), _tl_year(g[2])
            if order == "month-first" or (order == "mixed" and b > 12 >= a):
                a, b = b, a
            ts = _tl_timestamp(y, b, a, g[3:])
        elif shape == "dmony":
            mo = _tl_month(g[1])
            ts = _tl_timestamp(_tl_year(g[2]), mo, int(g[0]), g[3:]) if mo else None
        elif shape == "mondy":
            mo = _tl_month(g[0])
            ts = _tl_timestamp(int(g[2]), mo, int(g[1]), g[3:]) if mo else None
        elif shape == "ym":
            ts = _tl_timestamp(int(g[0]), int(g[1]), 1, ())
        elif shape == "mony":
            mo = _tl_month(g[0])
            ts = _tl_timestamp(int(g[1]), mo, 1, ()) if mo else None
        elif shape == "yq":
            ts = _tl_timestamp(int(g[0]), 3 * (int(g[1]) - 1) + 1, 1, ())
        elif shape == "yw":
            week = int(g[1])
            if 1 <= week <= 53:
                ts = pd.Timestamp(year=int(g[0]), month=1, day=1) + pd.Timedelta(days=7 * (week - 1))
        if ts is not None:
            parsed[u] = ts
    out = txt.map(lambda t: parsed.get(t, pd.NaT) if t is not pd.NA else pd.NaT)
    out = pd.to_datetime(out, errors="coerce")
    n_present = int((txt.notna() & (txt != "")).sum())
    return out, {"order": order, "ambiguous": bool(ambiguous),
                 "n_unparsed": n_present - int(out.notna().sum())}


# A column that is neither all numbers nor all dates is categorical with this
# many distinct values or fewer; with more it is decided by the share of values
# that parse (float, date) or is free text.
_TL_CATEGORICAL_MAX_DISTINCT = 13


def infer_column_type(tokens):
    """The type the values themselves show, whatever the dictionary declares.

    `tokens` are the column's values without blanks and declared missing codes.
    Returns (type, info) with type one of 'int', 'float', 'date', 'categorical'
    and 'text', the vocabulary the profiling scripts use. info carries
    'looks_like_years' (all integers between 1800 and 2100: a year that a
    dictionary may declare as a date) and, for dates, the parse_dates info.
    Integers are categorical with 9 distinct values or fewer; any other column
    that is not all numbers or all dates with 13 or fewer.
    """
    txt = _tl_text(tokens)
    txt = txt[txt.notna() & (txt != "")]
    info = {"looks_like_years": False}
    if len(txt) == 0:
        return "categorical", info
    # Every check runs on the distinct values, weighted by how often they occur.
    counts = txt.value_counts()
    uniq = pd.Series(counts.index.astype(str), dtype="string")
    weights = counts.to_numpy()
    n_unique = len(uniq)
    is_int = uniq.str.match(_TL_INT_RE).fillna(False).astype(bool)
    if bool(is_int.all()):
        ints = parse_integers(uniq)
        info["looks_like_years"] = bool(ints.notna().all() and ints.between(1800, 2100).all())
        return ("int" if n_unique > 9 else "categorical"), info
    is_number = uniq.str.match(_TL_NUMBER_RE).fillna(False).astype(bool)
    if bool(is_number.all()):
        return "float", info
    dates, date_info = parse_dates(uniq)
    info["dates"] = date_info
    is_date = dates.notna()
    if bool(is_date.all()):
        return "date", info
    if n_unique <= _TL_CATEGORICAL_MAX_DISTINCT:
        return "categorical", info
    # Mixed content with many distinct values: decide by the share that parses,
    # so one stray "n/a" does not make a numeric column text, and a few numbers
    # do not make a text column numeric.
    total = float(weights.sum())
    number_rate = float((is_number.to_numpy() * weights).sum() / total)
    date_rate = float((is_date.to_numpy() * weights).sum() / total)
    info["number_rate"], info["date_rate"] = number_rate, date_rate
    if number_rate >= 0.5 and number_rate >= date_rate:
        return "float", info
    if date_rate >= 0.5:
        return "date", info
    return "text", info


# ---------------------------------------------------------------------------
# Tokens, missing codes and outlier capping
# ---------------------------------------------------------------------------

def canonical_token(value):
    """One spelling per value, for comparing codes: "1", "1.0", "1.00" and " 1 " give "1".

    Numbers are compared as numbers ("72.50" gives "72.5", "1e3" gives "1000",
    exactly, without a detour through floats); text is only stripped.
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    if s == "" or not _tl_re.match(_TL_NUMBER_RE, s):
        return s
    try:
        d = _tl_decimal.Decimal(s)
    except _tl_decimal.InvalidOperation:
        return s
    if abs(d.adjusted()) > 30:
        # Far beyond any code or measurement: compared as written (writing 1e5000
        # out in full raises an error, and 1e999999999 would never finish).
        return s
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


_TL_GROUPED_CODE = _tl_re.compile(r"^([+-]?[0-9]+)[ ,]([0-9]{3})$")
# A MISSING cell holding one of these declares no code.
_TL_NO_CODE = ("", "nan", "na", "n/a", "none", "null", "-")


def parse_missing_codes(raw):
    """The missing codes declared in one dictionary MISSING cell.

    Codes are separated by "|" or ";" (or "," where the comma is not part of a
    number); "999=unknown" declares 999. A number written with a space or comma
    before three digits ("9999 000") is ambiguous, so every reading is kept:
    9999.000, 9999000 and 9999 (never the 000 alone, which would make every
    genuine zero a missing value). "NA", "none" and the like declare no code.
    """
    if raw is None:
        return []
    try:
        if pd.isna(raw):
            return []
    except (TypeError, ValueError):
        pass
    s = str(raw).strip()
    if s.lower() in _TL_NO_CODE:
        return []
    out = []

    def add(code):
        code = code.strip()
        if code.lower() not in _TL_NO_CODE and code not in out:
            out.append(code)

    for piece_with_label in _tl_re.split(r"[|;]", s):
        part = piece_with_label.split("=", 1)[0].strip()
        m = _TL_GROUPED_CODE.match(part)
        if m:
            head, tail = m.group(1), m.group(2)
            for v in (head + "." + tail, head + tail, head):
                add(v)
        else:
            for piece in part.split(","):
                add(piece)
    return out


def dictionary_missing_codes(dictionary):
    """{variable name, lower-cased: [codes]} from a dictionary's MISSING column ({} without one)."""
    cols = {str(c).strip().upper(): c for c in dictionary.columns}
    name_col = next((cols[k] for k in ("VARIABLENAME", "VARIABLE NAME", "VAR NAME", "VARNAME", "VAR_NAME")
                     if k in cols), None)
    miss_col = cols.get("MISSING")
    codes = {}
    if name_col is None or miss_col is None:
        return codes
    for name, raw in zip(dictionary[name_col], dictionary[miss_col]):
        parsed = parse_missing_codes(raw)
        if parsed:
            codes[str(name).strip().lower()] = parsed
    return codes


# The spellings of the needed columns that the explorer's upload accepts, mapped
# as it maps them (upload.normalize_column_name): spaces as written, any case.
_TL_DICTIONARY_SPELLINGS = {"VARIABLE NAME": "VARIABLENAME", "VARIABLE LABEL": "VARIABLELABEL", "VAR TYPE": "VARTYPE"}
_TL_DICTIONARY_NEEDED = ("VARIABLENAME", "VARIABLELABEL", "VARTYPE")


def check_dictionary(dictionary, data_columns=None):
    """The data dictionary as the scripts look it up, or a StructureProblem naming every problem.

    `dictionary` is a dictionary file as load_table read it. Its column names
    are stripped and upper-cased, with VARIABLE NAME, VARIABLE LABEL and VAR TYPE
    written VARIABLENAME, VARIABLELABEL and VARTYPE, as the upload writes them;
    rows with no value at all are left out. The problems:
    - a column the scripts need is missing (VARIABLENAME, VARIABLELABEL, VARTYPE),
      or two columns are the same once spelled that way;
    - a row holds values but no variable name;
    - a variable name is used twice (without case and surrounding spaces);
    - the dictionary describes no variable, or none of its variables is a column
      of the data (data_columns, when given): the dictionary of another cohort.
    Rows are numbered as in a spreadsheet (the header is row 1).
    """
    names = []
    for c in dictionary.columns:
        key = str(c).strip().upper()
        names.append(_TL_DICTIONARY_SPELLINGS.get(key, key))
    problems, first_at = [], {}
    for pos, name in enumerate(names):
        if name in first_at:
            problems.append(f"Columns {first_at[name] + 1} ('{dictionary.columns[first_at[name]]}') and {pos + 1} "
                            f"('{dictionary.columns[pos]}') are the same column, {name}.")
        else:
            first_at[name] = pos
    missing = [n for n in _TL_DICTIONARY_NEEDED if n not in first_at]
    if missing:
        problems.append(f"The column(s) {', '.join(missing)} are missing (VARIABLE NAME, VARIABLE LABEL and "
                        "VAR TYPE are accepted for them too).")
    if problems:
        raise StructureProblem(problems)

    d = dictionary.copy()
    d.columns = names
    filled = d.apply(lambda col: col.astype(str).str.strip() != "")
    d = d[filled.any(axis=1)]
    name = d["VARIABLENAME"].astype(str).str.strip()
    nameless = [int(i) + 2 for i in name.index[name == ""]]
    if nameless:
        listed = ", ".join(str(r) for r in nameless[:20]) + (f" and {len(nameless) - 20} more" if len(nameless) > 20 else "")
        problems.append(f"{len(nameless)} row(s) hold values but no variable name: row(s) {listed}.")
    key = name.str.lower()
    repeated = key[(key != "") & key.duplicated(keep=False)]
    if len(repeated):
        rows_of = {}
        for i, k in repeated.items():
            rows_of.setdefault(k, []).append(int(i) + 2)
        listed = "; ".join(f"'{name[repeated.index[repeated == k][0]]}' (rows {', '.join(map(str, r))})"
                           for k, r in list(rows_of.items())[:20])
        more = f"; and {len(rows_of) - 20} more" if len(rows_of) > 20 else ""
        problems.append(f"{len(rows_of)} variable name(s) are used more than once (names are compared without "
                        f"case and surrounding spaces): {listed}{more}.")
    named = set(key[key != ""])
    if not named:
        problems.append("The dictionary describes no variable.")
    elif data_columns is not None and not named & {str(c).strip().lower() for c in data_columns}:
        problems.append(f"None of its {len(named)} variable names is a column of the data file, which has "
                        f"{len(data_columns)} columns: it may be the dictionary of another cohort, or the data file "
                        "another cohort's.")
    if problems:
        raise StructureProblem(problems)
    return d.reset_index(drop=True)


# A number written with a decimal comma: 72,5 and 1.234,5 (dots grouping the
# thousands), or 1,234 (a comma grouping the thousands): no plain number either way.
_TL_DECIMAL_COMMA_RE = r"^[+-]?(?:\d+|\d{1,3}(?:\.\d{3})+),\d+$"
_TL_DECIMAL_POINT_RE = r"^[+-]?\d*\.\d+(?:[eE][+-]?\d+)?$"


def _tl_declared_numeric_columns(data, dictionary):
    # The data columns of the variables a checked dictionary declares INT or FLOAT.
    by_key = {str(c).strip().lower(): c for c in data.columns}
    out = []
    for name, vartype in zip(dictionary["VARIABLENAME"], dictionary["VARTYPE"]):
        col = by_key.get(str(name).strip().lower())
        if col is not None and str(vartype).strip().upper() in ("INT", "FLOAT") and col not in out:
            out.append(col)
    return out


def decimal_comma_problems(data, columns, info=None, codes=None):
    """One sentence per column of `columns` (columns declared numeric, by the
    dictionary or a no-code spec) that holds a number written with a decimal
    comma, all of its decimals or only some; [] when there is none.

    The scripts read numbers with a decimal point only: such values would be
    left out of the statistics and of the outlier capping of the airlock and
    the shuffled sample, so a script stops on them (read_inputs). Blanks and
    declared missing codes (`codes`: {column name, lower case: codes}) are not
    looked at. Rows are spreadsheet rows (SPSS: case numbers); never values.
    """
    offset, unit = (1, "case") if (info or {}).get("format") == "spss" else (2, "row")
    out = []
    for col in columns:
        tokens = present_tokens(data[col], (codes or {}).get(str(col).strip().lower(), []))
        if not len(tokens):
            continue
        comma = tokens.str.match(_TL_DECIMAL_COMMA_RE).fillna(False).astype(bool)
        if not comma.any():
            continue
        n_point = int(tokens.str.match(_TL_DECIMAL_POINT_RE).fillna(False).astype(bool).sum())
        rows = [int(i) + offset for i in tokens.index[comma.to_numpy()]]
        listed = ", ".join(map(str, rows[:20])) + (f" and {len(rows) - 20} more" if len(rows) > 20 else "")
        if n_point:
            out.append(f"{col} mixes decimal points ({n_point} values) and decimal commas ({len(rows)} values, "
                       f"on {unit}(s) {listed}).")
        else:
            out.append(f"{col} writes its decimals with a comma ({len(rows)} values, on {unit}(s) {listed}).")
    if out:
        out.append("The scripts read numbers with a decimal point only (72.5, not 72,5), so these values would be "
                   "left out of the statistics and of the outlier capping. Export the file with a decimal point and "
                   "without thousands separators, or correct the values on the rows listed.")
    return out


# ---------------------------------------------------------------------------
# The participant identifier
# ---------------------------------------------------------------------------

# OMOP's patient identifier concepts, and the SNOMED code of "patient identifier".
_TL_PATIENT_OMOP_IDS = ("4086934", "40757164")
_TL_PATIENT_CODES = ("184107009",) + _TL_PATIENT_OMOP_IDS
# Column names that look like a participant identifier's, compared without case
# and separators ("Patient ID", "patient_id" and "PATIENTID" are one).
_TL_ID_NAMES = {"id", "pid", "patientid", "patientno", "patientnr", "patientnumber", "patientcode", "recordid",
                "recordno", "subjectid", "subjectno", "usubjid", "studysubjectid", "caseid", "participantid"}


def is_patient_id(omop_id="", concept_code=""):
    """Whether a variable is the participant identifier, from its VARIABLE OMOP ID
    and VARIABLE CONCEPT CODE: the one rule of every clean-room script and of the
    explorer. OMOP ID 4086934 or 40757164, or a concept code 184107009 (SNOMED),
    4086934 or 40757164, with any prefix (snomed:, omop:) or none. Codes compare
    exactly, as numbers ("4086934.0" is 4086934), never as parts of a longer
    code (14086934 is not 4086934)."""
    if canonical_token(omop_id) in _TL_PATIENT_OMOP_IDS:
        return True
    for code in _tl_re.split(r"[|;,\s]+", str(concept_code if concept_code is not None else "").strip()):
        if canonical_token(code.split(":")[-1]) in _TL_PATIENT_CODES:
            return True
    return False


def patient_id_variables(dictionary):
    """The names, as written, of the variables a checked dictionary (check_dictionary) marks as the participant identifier."""
    blank = [""] * len(dictionary)
    omop = dictionary["VARIABLE OMOP ID"] if "VARIABLE OMOP ID" in dictionary.columns else blank
    code = dictionary["VARIABLE CONCEPT CODE"] if "VARIABLE CONCEPT CODE" in dictionary.columns else blank
    return [str(n).strip() for n, o, c in zip(dictionary["VARIABLENAME"], omop, code) if is_patient_id(o, c)]


def identifier_columns(data, dictionary):
    """The columns of `data` that the dictionary marks as the participant identifier (matched without case and spaces)."""
    marked = {n.lower() for n in patient_id_variables(dictionary)}
    return [c for c in data.columns if str(c).strip().lower() in marked]


def looks_like_id_column(name):
    """Whether a column's name looks like a participant identifier's (id, patient_id, Subject ID, ...)."""
    key = _tl_re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())
    return key in _TL_ID_NAMES or key.endswith("patientid") or key.endswith("subjectid")


def stop_if_identifier_unknown(data, id_columns, dictionary, what):
    """Stop the script (stop_run) when no participant identifier column is known
    (`id_columns` empty) but a column's name looks like one: `what` (an airlock
    or shuffled sample) is shared with people who are not the data owners, so
    it is not made without knowing which column to leave out."""
    if id_columns:
        return
    lookalikes = [str(c) for c in data.columns if looks_like_id_column(c)]
    if not lookalikes:
        return
    marked = patient_id_variables(dictionary) if dictionary is not None else []
    if marked:
        first = (f"The data dictionary marks {', '.join(marked)} as the participant identifier, but the data has no "
                 "column of that name")
    else:
        first = "No variable of the data dictionary is marked as the participant identifier"
    stop_run(f"{first}, and these columns of the data look like one: {', '.join(lookalikes)}. {what} is shared with "
             "people who are not the data owners, so it is not made without knowing which column to leave out. Mark "
             "the identifier in the cohort's data dictionary (VARIABLE OMOP ID 4086934, or VARIABLE CONCEPT CODE "
             "snomed:184107009), give the corrected dictionary to this clean room, and run this script again.")


def missing_code_mask(values, codes):
    """True where a value is one of the missing codes, compared as canonical tokens (case-insensitive)."""
    txt = pd.Series(values)
    keys = {canonical_token(c).lower() for c in (codes or [])} - {""}
    if not keys:
        return pd.Series(False, index=txt.index)
    hits = {u: canonical_token(u).lower() in keys for u in pd.unique(txt.dropna())}
    return txt.map(lambda v: bool(hits.get(v, False)) if v is not None and v is not pd.NA else False).astype(bool)


def present_tokens(values, codes=()):
    """The stripped text of the cells that hold a value: neither blank (or NaN) nor a declared missing code."""
    txt = pd.Series(values).astype("string").str.strip()
    keep = txt.notna() & (txt != "")
    keep &= ~missing_code_mask(txt.where(keep, None).astype(object), codes)
    return txt[keep].astype(object)


def is_numeric_column(values, codes=()):
    """True when the column holds at least one value and every value (missing codes aside) is a number."""
    toks = present_tokens(values, codes)
    return len(toks) > 0 and bool(parse_numbers(toks).notna().all())


def _tl_decimals(token):
    t = str(token).strip()
    return len(t.split(".", 1)[1]) if "." in t and "e" not in t.lower() else 0


def cap_outliers(full, part=None, codes=(), z=2.0):
    """Cap values beyond mean +/- z SD, working on the text (the airlock rule).

    The mean and SD come from `full`: its numbers, blanks and declared missing
    codes left out. In `part` (by default `full` itself) a number beyond a limit
    is replaced by the limit, written with as many decimals as the column's
    values have and rounded inwards so that it stays within the limits. Every
    other cell, missing codes included, keeps its text. Returns (capped part,
    stats); stats is None when the column has no spread to cap by.
    """
    part = full if part is None else part
    toks = present_tokens(full, codes)
    vals = parse_numbers(toks).dropna()
    if len(vals) < 2:
        return part.copy(), None
    mean, std = float(vals.mean()), float(vals.std())
    if not std > 0:
        return part.copy(), None
    lower, upper = mean - z * std, mean + z * std
    pvals = parse_numbers(present_tokens(part, codes)).dropna()
    low_idx, high_idx = pvals.index[pvals < lower], pvals.index[pvals > upper]
    out = part.copy()
    if len(low_idx) or len(high_idx):
        decimals = max(_tl_decimals(t) for t in toks[vals.index])
        scale = 10 ** decimals
        out = out.astype(object)
        out[low_idx] = f"{_tl_math.ceil(lower * scale) / scale:.{decimals}f}"
        out[high_idx] = f"{_tl_math.floor(upper * scale) / scale:.{decimals}f}"
    return out, {
        "mean": mean, "median": float(vals.median()), "std": std,
        "lower_limit": lower, "upper_limit": upper,
        "capped_below": len(low_idx), "capped_above": len(high_idx),
        "total_capped": len(low_idx) + len(high_idx),
    }
