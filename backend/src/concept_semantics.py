"""Whether a dictionary's concept annotations are right, beyond whether code and
id agree: specification checks S10 to S14, as the data quality framework
defines them (Data Quality Metrics, 19.11.2026).

The concept check in CohortVarLinker (validate_cde.py) covers S10, that a
concept's code and OMOP id refer to the same concept. This module adds, per
annotated concept (variable, additional context, category, unit, visit), and
against the local OMOP vocabulary graph only (the framework does not use the
Athena web search, which is not a stable reference):

- S11, wrong vocabulary or domain. One table of accepted vocabularies per
  field: a unit from UCUM; a variable by its DOMAIN (measurement LOINC or
  SNOMED, condition SNOMED, drug RxNorm, RxNorm Extension or ATC, procedure
  SNOMED or CPT4, observation SNOMED or LOINC); a category SNOMED, LOINC or
  OMOP; an additional context SNOMED, LOINC or OMOP; a visit SNOMED, LOINC,
  OMOP or CDISC until the framework declares one. And the concept's domain: a
  unit concept in the Unit domain, no category in it, a variable concept in
  the domain of the OMOP table its row's DOMAIN names.
- S12, non-standard: a concept that "Maps to" another one in the graph, which
  is then its standard counterpart. Deprecated concepts cannot be told from
  the graph (the vocabulary preprocessing keeps valid concepts only); a
  concept the graph does not hold is reported as not assessable.
- S13, concept name differs from the vocabulary's name and synonyms, compared
  after case, spacing and punctuation are set aside.
- S14, declaration implausible for the concept, for LOINC variable concepts:
  VARTYPE against the LOINC scale (a quantitative test declared STR), and the
  unit's dimension against the LOINC property (a mass concentration in mmol/L).

Codes of the project's own ICARE vocabulary are reported as custom and not
verifiable, never as a pass. A concept whose code and id already disagree is
left to S10: whatever else is said about it would be about the wrong concept.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

import pandas as pd


logger = logging.getLogger(__name__)


# Field → (column of names, column of codes, column of OMOP ids, label for messages).
FIELDS = {
    "variable": ("VARIABLE CONCEPT NAME", "VARIABLE CONCEPT CODE", "VARIABLE OMOP ID", "Variable concept"),
    "additional_context": ("ADDITIONAL CONTEXT CONCEPT NAME", "ADDITIONAL CONTEXT CONCEPT CODE",
                           "ADDITIONAL CONTEXT OMOP ID", "Additional context concept"),
    "categorical": ("CATEGORICAL VALUE CONCEPT NAME", "CATEGORICAL VALUE CONCEPT CODE",
                    "CATEGORICAL VALUE OMOP ID", "Category concept"),
    "unit": ("UNIT CONCEPT NAME", "UNIT CONCEPT CODE", "UNIT OMOP ID", "Unit concept"),
    "visit": ("VISIT CONCEPT NAME", "VISIT CONCEPT CODE", "VISIT OMOP ID", "Visit concept"),
}
_LIST_FIELDS = {"additional_context", "categorical"}

# S11: accepted vocabularies per field, by the prefix written in the dictionary
# (upper-cased, with its spelling variants folded).
_VOCAB_ALIASES = {"SNOMEDCT": "SNOMED", "SNOMED-CT": "SNOMED", "RXNORM_EXTENSION": "RXNORMEXTENSION"}
_FIELD_VOCABS = {
    "unit": {"UCUM"},
    "categorical": {"SNOMED", "LOINC", "OMOP"},
    "additional_context": {"SNOMED", "LOINC", "OMOP"},
    "visit": {"SNOMED", "LOINC", "OMOP", "CDISC"},
}
# A variable concept's vocabulary depends on the OMOP table its DOMAIN names.
_VARIABLE_VOCABS = {
    "measurement": {"LOINC", "SNOMED"},
    "condition_occurrence": {"SNOMED"},
    "condition_era": {"SNOMED"},
    "drug_exposure": {"RXNORM", "RXNORMEXTENSION", "ATC"},
    "drug_era": {"RXNORM", "RXNORMEXTENSION", "ATC"},
    "procedure_occurrence": {"SNOMED", "CPT4"},
    "observation": {"SNOMED", "LOINC"},
}
_VOCAB_NAMES = {"SNOMED": "SNOMED", "LOINC": "LOINC", "OMOP": "OMOP", "UCUM": "UCUM", "CDISC": "CDISC",
                "RXNORM": "RxNorm", "RXNORMEXTENSION": "RxNorm Extension", "ATC": "ATC", "CPT4": "CPT4"}
_CUSTOM = {"ICARE"}


def _vocab_list(vocabs: set[str]) -> str:
    names = sorted(_VOCAB_NAMES.get(v, v) for v in vocabs)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]

# S11: the OMOP domain a variable concept should have, by the DOMAIN column
# (which names the OMOP table). Tables without one domain are not checked.
_TABLE_DOMAIN = {
    "measurement": "Measurement",
    "condition_occurrence": "Condition",
    "condition_era": "Condition",
    "observation": "Observation",
    "procedure_occurrence": "Procedure",
    "drug_exposure": "Drug",
    "drug_era": "Drug",
    "device_exposure": "Device",
    "specimen": "Specimen",
    "visit_occurrence": "Visit",
}

# S14: the physical dimension a LOINC property implies, as pint dimensionality.
# Properties without a fixed dimension (arbitrary concentration, presence,
# type, finding) are not checked.
_MASS_CONC = frozenset({("[mass]", 1.0), ("[length]", -3.0)})
_SUBST_CONC = frozenset({("[substance]", 1.0), ("[length]", -3.0)})
_CATALYTIC_CONC = frozenset({("[substance]", 1.0), ("[time]", -1.0), ("[length]", -3.0)})
_NUMBER_CONC = frozenset({("[length]", -3.0)})
_DIMENSIONLESS = frozenset()
_PROPERTY_DIMS: dict[str, tuple[frozenset, str]] = {
    "mcnc": (_MASS_CONC, "a mass concentration (such as mg/L)"),
    "mass concentration": (_MASS_CONC, "a mass concentration (such as mg/L)"),
    "scnc": (_SUBST_CONC, "a substance concentration (such as mmol/L)"),
    "substance concentration": (_SUBST_CONC, "a substance concentration (such as mmol/L)"),
    "ccnc": (_CATALYTIC_CONC, "a catalytic concentration (such as U/L)"),
    "catalytic concentration": (_CATALYTIC_CONC, "a catalytic concentration (such as U/L)"),
    "ncnc": (_NUMBER_CONC, "a number concentration (such as 10^3/uL)"),
    "number concentration": (_NUMBER_CONC, "a number concentration (such as 10^3/uL)"),
    "mfr": (_DIMENSIONLESS, "a fraction (such as %)"),
    "nfr": (_DIMENSIONLESS, "a fraction (such as %)"),
    "vfr": (_DIMENSIONLESS, "a fraction (such as %)"),
    "sfr": (_DIMENSIONLESS, "a fraction (such as %)"),
    "mass fraction": (_DIMENSIONLESS, "a fraction (such as %)"),
    "number fraction": (_DIMENSIONLESS, "a fraction (such as %)"),
    "volume fraction": (_DIMENSIONLESS, "a fraction (such as %)"),
    "time": (frozenset({("[time]", 1.0)}), "a time (such as ms or days)"),
    "len": (frozenset({("[length]", 1.0)}), "a length (such as mm)"),
    "length": (frozenset({("[length]", 1.0)}), "a length (such as mm)"),
    "mass": (frozenset({("[mass]", 1.0)}), "a mass (such as kg)"),
    "vol": (frozenset({("[length]", 3.0)}), "a volume (such as mL)"),
    "volume": (frozenset({("[length]", 3.0)}), "a volume (such as mL)"),
    "area": (frozenset({("[length]", 2.0)}), "an area (such as cm2)"),
    "pres": (frozenset({("[mass]", 1.0), ("[length]", -1.0), ("[time]", -2.0)}), "a pressure (such as mmHg)"),
    "pressure": (frozenset({("[mass]", 1.0), ("[length]", -1.0), ("[time]", -2.0)}), "a pressure (such as mmHg)"),
    "vel": (frozenset({("[length]", 1.0), ("[time]", -1.0)}), "a velocity (such as cm/s)"),
    "velocity": (frozenset({("[length]", 1.0), ("[time]", -1.0)}), "a velocity (such as cm/s)"),
    "nrat": (frozenset({("[time]", -1.0)}), "a rate (such as /min)"),
    "number rate": (frozenset({("[time]", -1.0)}), "a rate (such as /min)"),
}

# S14: what VARTYPE a LOINC scale allows.
_QUANTITATIVE = {"qn", "quantitative"}
_CATEGORICAL_SCALES = {"ord", "nom", "ordinal", "nominal"}


# ---------------------------------------------------------------------------
# Reading the dictionary
# ---------------------------------------------------------------------------

def _cell(row: pd.Series, col: str) -> str:
    v = row.get(col, "")
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip()
    return "" if s.lower() in ("nan", "na", "none") else s


def _split(s: str) -> list[str]:
    return [p.strip() for p in s.split("|")] if s else []


def _to_int(s: str) -> Optional[int]:
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def _prefix(code: str) -> tuple[str, str]:
    """'loinc:8302-2' → ('LOINC', '8302-2'); no colon → ('', code)."""
    if ":" not in code:
        return "", code.strip()
    pre, post = code.split(":", 1)
    return pre.strip().upper(), post.strip()


def _annotations(row: pd.Series) -> list[dict[str, Any]]:
    """Every concept annotation of one dictionary row."""
    out = []
    for field, (name_col, code_col, id_col, label) in FIELDS.items():
        names, codes, ids = _cell(row, name_col), _cell(row, code_col), _cell(row, id_col)
        if not codes and not ids:
            continue
        if field in _LIST_FIELDS:
            n, c, i = _split(names), _split(codes), _split(ids)
            if not (len(c) == len(i) and (not n or len(n) == len(c))):
                continue  # a count mismatch is S9, reported by the syntax check
            triples = zip(n or [""] * len(c), c, i)
        else:
            if "|" in codes or "|" in ids:
                continue  # several codes in one cell is S1, reported by the syntax check
            triples = [(names, codes, ids)]
        for name, code, oid in triples:
            vocab, bare = _prefix(code)
            out.append({"field": field, "field_label": label, "name": name, "code": code,
                        "vocab": vocab, "bare_code": bare, "omop_id": _to_int(oid)})
    return out


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def _norm_name(s: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", (s or "").lower()).split())


def _graph_record(g: Any, cid: Optional[int]) -> Optional[dict[str, Any]]:
    if cid is None:
        return None
    meta = g.graph.graph.get("meta")
    if meta is None or cid not in meta.index:
        return None
    row = meta.loc[cid]
    def get(col: str) -> str:
        v = row.get(col, "") if col in meta.columns else ""
        return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()
    synonyms = [s.strip() for s in re.split(r"[|;]", get("concept_synonym")) if s.strip()]
    return {"name": get("concept_name"), "code": get("concept_code"), "vocabulary": get("concept_vocabulary"),
            "domain": get("concept_domain"), "class": get("concept_class"), "synonyms": synonyms}


def _standard_counterparts(g: Any, cid: Optional[int]) -> list[int]:
    """The concepts this one "Maps to" in the graph (other than itself): its
    standard counterparts, so it is non-standard when there are any."""
    graph = getattr(g, "graph", None)
    if cid is None or graph is None or cid not in graph:
        return []
    rev = graph.graph.get("rel_map_rev", {})
    out = []
    for v in graph.successors(cid):
        if v == cid:
            continue
        data = graph.get_edge_data(cid, v) or {}
        rels = data.get("all_r") or frozenset({data.get("r", 0)})
        if any(rev.get(r) == "maps to" for r in rels):
            out.append(v)
    return out


# The vocabulary names the graph stores, by the prefix written in the
# dictionary, compared lower-cased without spaces, dashes or underscores.
_PREFIX_GRAPH_VOCABS = {
    "SNOMED": {"snomed", "snomedveterinary"},
    "OMOP": {"omopextension", "omop"},
    "OMOPGENOMIC": {"omopgenomic"},
    "UKBIOBANK": {"ukbiobank"},
}


def _squash(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", (name or "").lower())


def _vocab_agrees(prefix: str, graph_vocab: str) -> bool:
    """Whether the vocabulary a code's prefix names is the one the graph holds
    the concept in (SNOMED written for a LOINC concept does not agree)."""
    if not prefix or not graph_vocab:
        return True
    prefix = _VOCAB_ALIASES.get(prefix.upper(), prefix.upper())
    return _squash(graph_vocab) in _PREFIX_GRAPH_VOCABS.get(prefix, {_squash(prefix)})


def _codes_agree(given_vocab: str, given_code: str, vocab: str, code: str) -> bool:
    """Whether a written code is the code of the graph's record of its OMOP id:
    the same vocabulary, and the same code, with case ignored except for UCUM,
    where case carries meaning (A is ampere, a is year)."""
    if not code:
        return True
    if not _vocab_agrees(given_vocab, vocab):
        return False
    if given_vocab == "UCUM" or (vocab or "").upper() == "UCUM":
        return given_code == code
    return given_code.lower() == code.lower()


# S11: the shape a code has in its vocabulary, for a code the local graph does
# not hold (so its prefix cannot be checked against a record). SNOMED codes are
# digits only; LOINC codes are digits with a check digit, or a part (LP), answer
# (LA) or group (LG) code.
_LOINC_SHAPE = re.compile(r"^(?:L[APGL])?\d+-\d$", re.I)
_SNOMED_SHAPE = re.compile(r"^\d+$")


def _shape_vocabulary(code: str) -> Optional[str]:
    """The vocabulary a code's shape points to, when it is unmistakable."""
    if _LOINC_SHAPE.match(code):
        return "LOINC part" if code[:2].upper() == "LP" else "LOINC answer" if code[:2].upper() == "LA" else "LOINC"
    return None


def _codes_by_any_vocabulary(g: Any, codes: set[str]) -> dict[str, list[tuple[str, int]]]:
    """For each of these codes (lower-cased), the vocabularies the local graph
    holds it in, with the concept's OMOP id."""
    index = g.graph.graph.get("code_index") or {}
    out: dict[str, list[tuple[str, int]]] = {}
    if not codes:
        return out
    for (vocab, code), cid in index.items():
        key = str(code).lower()
        if key in codes:
            out.setdefault(key, []).append((str(vocab), int(cid)))
    return out


def _graph_vocab_name(g: Any, cid: int, fallback: str) -> str:
    rec = _graph_record(g, cid)
    return (rec or {}).get("vocabulary") or fallback


def _describe(a: dict[str, Any]) -> str:
    bits = [a["code"]] + ([f"OMOP {a['omop_id']}"] if a["omop_id"] is not None else [])
    name = f" '{a['name']}'" if a["name"] else ""
    return f"{a['field_label']}{name} ({', '.join(bits)})"


def _concept_phrase(a: dict[str, Any]) -> str:
    """"variable concept 'Exacerbation of heart failure' (omop:OMOP5166003, OMOP 1340348)"."""
    field = a["field_label"][0].lower() + a["field_label"][1:]
    name = f" '{a['name']}'" if a["name"] else ""
    omop = f", OMOP {a['omop_id']}" if a["omop_id"] is not None else ""
    return f"{field}{name} ({a['code']}{omop})"


def _issue(issue_type: str, variable: Optional[str], row: int, a: dict[str, Any], text: str) -> dict[str, Any]:
    return {"type": issue_type, "variable": variable, "row": row, "field": a["field"],
            "message": f"{_describe(a)}: {text}"}


def check_dictionary(dict_path: str) -> dict[str, Any]:
    """S10 to S14 for one dictionary. Returns the issues and a note of what
    could not be checked."""
    from CohortVarLinker.src.units import parse_unit
    from CohortVarLinker.validate_cde import get_omop_graph
    from src.upload import normalize_column_name

    df = pd.read_csv(dict_path, na_values=[""], keep_default_na=False, dtype=str).fillna("")
    df.columns = [normalize_column_name(c) for c in df.columns]
    g = get_omop_graph()

    rows: list[tuple[int, pd.Series, list[dict[str, Any]]]] = []
    ids: set[int] = set()
    custom: list[tuple[int, pd.Series, dict[str, Any]]] = []
    for i, row in df.iterrows():
        anns = []
        for a in _annotations(row):
            a["vocab"] = _VOCAB_ALIASES.get(a["vocab"], a["vocab"])
            if a["vocab"] in _CUSTOM:
                custom.append((int(i) + 2, row, a))
                continue
            a["graph"] = _graph_record(g, a["omop_id"])
            if a["omop_id"] is not None:
                ids.add(a["omop_id"])
            anns.append(a)
        rows.append((int(i) + 2, row, anns))  # +2: header line, 1-based like the syntax check

    issues: list[dict[str, Any]] = []
    # Annotations already reported under S10 or as a wrong prefix, by (row, field, code, id).
    flagged: set[tuple[int, str, str, Optional[int]]] = set()
    by_code = _codes_by_any_vocabulary(g, {a["bare_code"].lower() for _, _, anns in rows for a in anns if a["bare_code"]})

    # The project's own codes: reported, since no standard vocabulary can vouch for them.
    for row_no, row, a in custom:
        issues.append({"type": "concepts.custom_concept", "variable": _cell(row, "VARIABLENAME") or None,
                       "row": row_no, "field": a["field"],
                       "message": (f"The dictionary uses {_concept_phrase(a)} from the project's own ICARE "
                                   f"vocabulary, which no standard vocabulary defines, so it could not be verified.")})

    for row_no, row, anns in rows:
        variable = _cell(row, "VARIABLENAME") or None
        for a in anns:
            rec = a["graph"]
            concept = _concept_phrase(a)

            # S10: the OMOP id written as the concept code (or the two swapped).
            if a["omop_id"] is not None and a["bare_code"] == str(a["omop_id"]):
                held = (f" In the local OMOP vocabulary, OMOP id {a['omop_id']} is '{rec['name']}' with code "
                        f"{rec['vocabulary']}:{rec['code']}." if rec else "")
                issues.append({"type": "concepts.code_id_mismatch", "variable": variable, "row": row_no,
                               "field": a["field"],
                               "message": (f"The dictionary gives {concept}: the concept code is the OMOP id, so the "
                                           f"code and the OMOP id are swapped or the id was copied into the code.{held}")})
                flagged.add((row_no, a["field"], a["code"], a["omop_id"]))
                continue

            # S11: the prefix names a vocabulary that does not hold the code,
            # while another one does (snomed:LP56835-9 is a LOINC part code).
            wrong_prefix = False
            if a["vocab"] and a["bare_code"]:
                held_in = by_code.get(a["bare_code"].lower(), [])
                if held_in and not any(_vocab_agrees(a["vocab"], v) for v, _ in held_in):
                    vocab_name, cid = held_in[0]
                    vocab_name = _graph_vocab_name(g, cid, vocab_name)
                    if vocab_name.upper() == "LOINC":
                        vocab_name = _shape_vocabulary(a["bare_code"]) or vocab_name
                    wrong_prefix = True
                elif not held_in:
                    shape = _shape_vocabulary(a["bare_code"])
                    if a["vocab"] == "SNOMED" and not _SNOMED_SHAPE.match(a["bare_code"]):
                        vocab_name, cid, wrong_prefix = shape, None, True
                    elif a["vocab"] == "LOINC" and not _LOINC_SHAPE.match(a["bare_code"]) and _SNOMED_SHAPE.match(a["bare_code"]):
                        vocab_name, cid, wrong_prefix = "SNOMED", None, True
                if wrong_prefix:
                    given = _VOCAB_NAMES.get(a["vocab"], a["vocab"])
                    if vocab_name:
                        known = f" (OMOP {cid})" if cid is not None else ""
                        text = (f"The dictionary gives {concept} with the prefix {a['vocab'].lower()}, but "
                                f"{a['bare_code']} is a {vocab_name} code{known}, not a {given} code.")
                    else:
                        text = (f"The dictionary gives {concept} with the prefix {a['vocab'].lower()}, but "
                                f"{a['bare_code']} is not a {given} code ({given} codes are digits only).")
                    issues.append({"type": "concepts.wrong_vocabulary", "variable": variable, "row": row_no,
                                   "field": a["field"], "message": text})
                    flagged.add((row_no, a["field"], a["code"], a["omop_id"]))

            # S11: vocabulary for the field, from the prefix alone.
            if a["vocab"]:
                if a["field"] == "variable":
                    table = _cell(row, "DOMAIN").lower()
                    accepted = _VARIABLE_VOCABS.get(table)
                    where = f'a variable in DOMAIN "{table}"'
                else:
                    accepted = _FIELD_VOCABS.get(a["field"])
                    where = {"unit": "a unit", "categorical": "a category", "additional_context": "an additional context",
                             "visit": "a visit"}.get(a["field"], "this field")
                if accepted and a["vocab"] not in accepted:
                    issues.append({"type": "concepts.wrong_vocabulary", "variable": variable, "row": row_no, "field": a["field"],
                                   "message": (f"The dictionary uses {concept} for {where}, which takes concepts from "
                                               f"{_vocab_list(accepted)}; {_VOCAB_NAMES.get(a['vocab'], a['vocab'])} is not one of them.")})

            # Not in the local vocabulary: nothing more can be checked.
            if rec is None:
                if a["omop_id"] is not None:
                    issues.append({"type": "concepts.not_in_vocabulary", "variable": variable, "row": row_no, "field": a["field"],
                                   "message": (f"OMOP id {a['omop_id']} of {concept} is not in the local OMOP vocabulary: "
                                               f"it may be deprecated, or from a vocabulary that is not loaded, so it could "
                                               f"not be checked.")})
                continue
            # S10: the code and the OMOP id must name the same concept: the
            # graph's record of the id has the dictionary's vocabulary and code.
            if wrong_prefix and a["bare_code"].lower() == rec["code"].lower():
                pass  # the right concept under the wrong prefix: reported above
            elif not _codes_agree(a["vocab"], a["bare_code"], rec["vocabulary"], rec["code"]):
                held = f"{rec['vocabulary']}:{rec['code']}"
                if (_vocab_agrees(a["vocab"], rec["vocabulary"]) and a["bare_code"].lower() == rec["code"].lower()):
                    why = (f"the code differs from the vocabulary's {held} only in capitalization, which matters "
                           f"in {rec['vocabulary']}")
                else:
                    why = f"in the local OMOP vocabulary, OMOP id {a['omop_id']} is '{rec['name']}' with code {held}"
                issues.append({"type": "concepts.code_id_mismatch", "variable": variable, "row": row_no,
                               "field": a["field"],
                               "message": f"The dictionary gives {concept}, but {why}."})
                flagged.add((row_no, a["field"], a["code"], a["omop_id"]))
                continue  # whatever else is said about it would be about the wrong concept

            # S11: domain for the field. Plain wording: what the dictionary says,
            # and what the concept's domain actually is.
            domain = rec.get("domain") or ""
            if domain:
                shown = domain[:1].upper() + domain[1:]
                message = None
                if a["field"] == "unit" and domain.lower() != "unit":
                    message = f'The dictionary uses {concept} as a unit. Its domain is "{shown}"; a unit\'s domain is "Unit".'
                elif a["field"] == "categorical" and domain.lower() == "unit":
                    message = f'The dictionary uses {concept} as a category, but it is a unit (domain "Unit").'
                elif a["field"] == "variable":
                    expected = _TABLE_DOMAIN.get(_cell(row, "DOMAIN").lower())
                    if expected and domain.lower() != expected.lower():
                        message = f'The dictionary declares {concept} to be in domain "{expected}". Correct domain: "{shown}".'
                if message:
                    issues.append({"type": "concepts.wrong_domain", "variable": variable, "row": row_no,
                                   "field": a["field"], "message": message})

            # S12: non-standard, with its standard counterpart, from the graph.
            standards = _standard_counterparts(g, a["omop_id"])
            if standards:
                described = []
                for sid in standards[:3]:
                    srec = _graph_record(g, sid) or {}
                    described.append(f"'{srec.get('name') or sid}' ({srec.get('vocabulary', '')}:{srec.get('code', '')}, OMOP {sid})")
                issues.append({"type": "concepts.non_standard", "variable": variable, "row": row_no, "field": a["field"],
                               "message": (f"The dictionary uses {concept}, a non-standard concept. Its standard "
                                           f"counterpart in OMOP is {' or '.join(described)}.")})

            # S13: the name.
            vocab_name = rec.get("name") or ""
            if a["name"] and vocab_name:
                written = _norm_name(a["name"])
                known = {_norm_name(vocab_name)} | {_norm_name(s) for s in (rec or {}).get("synonyms", [])}
                if written and written not in known:
                    # Plainly: what the dictionary calls the code, and what the
                    # code's own vocabulary calls it.
                    vocabulary = ((rec or {}).get("vocabulary") or a["vocab"] or "the vocabulary").strip()
                    field = a["field_label"][0].lower() + a["field_label"][1:]
                    id_part = f" (OMOP {a['omop_id']})" if a["omop_id"] is not None else ""
                    issues.append({
                        "type": "concepts.name_mismatch", "variable": variable, "row": row_no, "field": a["field"],
                        "message": (f"The dictionary associates {field} {a['code']}{id_part} with the name "
                                    f"'{a['name']}'. {vocabulary} instead associates {a['code']} with the "
                                    f"name '{vocab_name}'."),
                    })

            # S14: declarations against what a LOINC variable concept implies.
            if a["field"] == "variable" and a["omop_id"] is not None:
                axes = g.get_loinc_axes(a["omop_id"]) or {}
                scale = str((axes.get("scale_type") or (None, ""))[1] or "").strip().lower()
                vartype = _cell(row, "VARTYPE").upper()
                if scale in _QUANTITATIVE and vartype in ("STR", "DATETIME"):
                    issues.append(_issue("concepts.vartype_implausible", variable, row_no, a,
                                         f"LOINC measures this quantitatively, but VARTYPE is {vartype}."))
                elif scale in _CATEGORICAL_SCALES and vartype in ("FLOAT", "DATETIME"):
                    issues.append(_issue("concepts.vartype_implausible", variable, row_no, a,
                                         f"LOINC records this on an {scale} scale (categories), but VARTYPE is {vartype}."))
                prop = str((axes.get("property") or (None, ""))[1] or "").strip().lower()
                expected = _PROPERTY_DIMS.get(prop)
                unit_code = _cell(row, "UNIT CONCEPT CODE")
                unit_text = unit_code.split(":", 1)[1] if unit_code.lower().startswith("ucum:") else _cell(row, "UNITS")
                if expected and unit_text:
                    parsed = parse_unit(unit_text)
                    if parsed is not None and parsed[1] != expected[0]:
                        issues.append(_issue("concepts.unit_implausible", variable, row_no, a,
                                             f"LOINC measures {expected[1]}, which '{unit_text}' is not."))

    issues.extend(_inconsistent_annotations(g, rows, flagged, by_code))
    return {"issues": issues, "concepts_checked": len(ids)}


def _inconsistent_annotations(g: Any, rows: list[tuple[int, pd.Series, list[dict[str, Any]]]],
                              flagged: set[tuple[int, str, str, Optional[int]]],
                              held: dict[str, list[tuple[str, int]]]) -> list[dict[str, Any]]:
    """S10 across the dictionary: one code given with different OMOP ids, or one
    OMOP id with different codes. Where the local graph knows the code, only the
    annotations with another id are reported; otherwise all of them, since the
    dictionary cannot be right everywhere. Annotations already reported on their
    own row are left out."""
    entries = [(row_no, _cell(row, "VARIABLENAME") or None, a) for row_no, row, anns in rows for a in anns
               if a["bare_code"] and a["omop_id"] is not None]
    by_code: dict[tuple[str, str], list] = {}
    by_id: dict[int, list] = {}
    for e in entries:
        a = e[2]
        by_code.setdefault((a["vocab"], a["bare_code"].lower()), []).append(e)
        by_id.setdefault(a["omop_id"], []).append(e)

    def where(group: list, value_of) -> str:
        parts = {}
        for row_no, variable, a in group:
            parts.setdefault(value_of(a), []).append(f"row {row_no}" + (f" ({variable})" if variable else ""))
        return "; ".join(f"{value}: {', '.join(places[:5])}{' and more' if len(places) > 5 else ''}"
                         for value, places in parts.items())

    out = []
    for (vocab, code), group in by_code.items():
        if len({a["omop_id"] for _, _, a in group}) < 2:
            continue
        correct = next((cid for v, cid in held.get(code, []) if vocab and _vocab_agrees(vocab, v)), None)
        written = group[0][2]["code"]
        known = ""
        if correct is not None:
            rec = _graph_record(g, correct) or {}
            known = f" In the local OMOP vocabulary, {written} is OMOP {correct} ('{rec.get('name', '')}')."
        listing = where(group, lambda a: f"OMOP {a['omop_id']}")
        for row_no, variable, a in group:
            if correct is not None and a["omop_id"] == correct:
                continue
            if (row_no, a["field"], a["code"], a["omop_id"]) in flagged:
                continue
            out.append({"type": "concepts.code_id_mismatch", "variable": variable, "row": row_no, "field": a["field"],
                        "message": (f"The dictionary gives {_concept_phrase(a)}, but gives the same code with other "
                                    f"OMOP ids elsewhere ({listing}).{known}")})
    for omop_id, group in by_id.items():
        codes = {(a["vocab"], a["bare_code"].lower()) for _, _, a in group}
        if len(codes) < 2:
            continue
        rec = _graph_record(g, omop_id)
        listing = where(group, lambda a: a["code"])
        known = (f" In the local OMOP vocabulary, OMOP {omop_id} is '{rec['name']}' with code "
                 f"{rec['vocabulary']}:{rec['code']}." if rec else "")
        for row_no, variable, a in group:
            if rec and _codes_agree(a["vocab"], a["bare_code"], rec["vocabulary"], rec["code"]):
                continue
            if (row_no, a["field"], a["code"], a["omop_id"]) in flagged:
                continue
            out.append({"type": "concepts.code_id_mismatch", "variable": variable, "row": row_no, "field": a["field"],
                        "message": (f"The dictionary gives {_concept_phrase(a)}, but gives the same OMOP id with "
                                    f"other codes elsewhere ({listing}).{known}")})
    return out
