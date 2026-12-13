"""Derived variables: rows for variables a study can compute but does not have.

A derived variable (settings.DERIVED_VARIABLES_LIST, e.g. BMI from height and
weight) is added for a pair of studies when:

    one study has it and the other can compute it   -> real variable <-> derived_<name>
    neither has it but both can compute it          -> derived_<name> <-> derived_<name>
    both have it                                    -> nothing; ordinary matching pairs them

"Has it" and "has an input" use the OMOP graph, not only the configured id: a
study variable counts when it is the same concept (OmopGraphNX.check_concept_match),
e.g. TIME-CHF body surface area coded as LOINC 3005424 instead of the configured
SNOMED 4201235, or triglycerides in mmol/L (3025839) instead of mg/dL (3022192).

A study computes a variable only at visits where all its inputs occur. A
computed side has no min, max or data type (those need the data); a side with
the real variable keeps its own.

An optional "condition" on a definition restricts when the formula is valid,
e.g. Friedewald LDL only for triglycerides < 400 mg/dL:

    "condition": {"input": 3022192, "op": "<", "value": 400, "unit": "mg/dL",
                  "converted": {"mmol/L": 4.52}, "note": "fasting sample"}

It is checked per computing study against the input's min and max:
    all      max (or min) is on the valid side: every patient qualifies
    none     no patient qualifies: the study does not get the derived variable
    some     the range straddles the threshold: derive, and filter per patient
             when the formula is applied to the data
    unknown  no min/max for the input, or its unit has no threshold
The result goes into <side>_derivation_condition and the condition text into
transformation_rule.
"""

from typing import Any, Dict, Iterable, List, Optional, Set

import pandas as pd

from .data_model import ContextMatchType, MappingRelation
from .fuzz_match import FuzzyMatcher

_OPS = {"<", "<=", ">", ">="}


def _as_int(value) -> Optional[int]:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _visit(value) -> str:
    return str(value or "").strip().lower()


def _norm_unit(unit) -> str:
    return str(unit or "").strip().lower().removeprefix("ucum:")


def same_concept_ids(graph, concept_id: int, study_ids: Iterable[int]) -> Set[int]:
    """concept_id plus the study concept ids the OMOP graph matches to it."""
    ids = {int(concept_id)}
    if graph is None:
        return ids
    for i in study_ids:
        if i not in ids and graph.check_concept_match(i, concept_id)[0]:
            ids.add(i)
    return ids


def _rows_with_ids(rows: list, ids: Set[int], key: str = "omop_id") -> list:
    return [r for r in rows if _as_int(r.get(key)) in ids]


def _input_visits(context: dict, input_ids: List[Set[int]], side: str,
                  fixed: Optional[List[bool]] = None) -> Set[str]:
    """Visits at which every input occurs on `side` (empty: cannot compute).

    A fixed input (definition "fixed_inputs", e.g. sex assigned at birth) does
    not change over time: it must occur at some visit but is reused at every
    visit of the other inputs. If all inputs are fixed, their own visits count.
    """
    id_key = "somop_id" if side == "source" else "tomop_id"
    visit_key = "source_visit" if side == "source" else "target_visit"
    fixed = fixed or [False] * len(input_ids)
    per_input: List[Set[str]] = []
    fixed_visits: List[Set[str]] = []
    for ids, is_fixed in zip(input_ids, fixed):
        rows = _rows_with_ids(context[side], ids)
        if rows:
            visits = {_visit(r.get("visit")) for r in rows}
        else:
            visits = {_visit(r.get(visit_key)) for r in _rows_with_ids(context["mapped"], ids, id_key)}
        visits.discard("")
        # An input with no visit-resolved occurrence cannot anchor a shared-visit
        # derivation, so the side cannot compute the variable.
        if not visits:
            return set()
        (fixed_visits if is_fixed else per_input).append(visits)
    if per_input:
        return set.intersection(*per_input)
    return set.intersection(*fixed_visits) if fixed_visits else set()


def condition_text(condition: Optional[dict]) -> str:
    if not condition:
        return ""
    text = f"valid only where concept {condition['input']} {condition['op']} {condition['value']} {condition['unit']}"
    for unit, value in (condition.get("converted") or {}).items():
        text += f" ({value} {unit})"
    if condition.get("note"):
        text += f"; {condition['note']}"
    return text


def check_condition(condition: dict, input_ids: Set[int], nodes: Iterable[Any], visit: str) -> str:
    """all / some / none / unknown for one study at one visit, from the input's min and max."""
    op = condition["op"]
    if op not in _OPS:
        raise ValueError(f"unknown condition operator {op!r}")
    thresholds = {_norm_unit(condition["unit"]): float(condition["value"])}
    thresholds.update({_norm_unit(u): float(v) for u, v in (condition.get("converted") or {}).items()})

    lows, highs = [], []
    for node in nodes:
        if _as_int(node.main_id) not in input_ids or _visit(node.visit) != visit:
            continue
        threshold = thresholds.get(_norm_unit(node.unit))
        stats = node.statistics[0] if isinstance(node.statistics, tuple) else node.statistics
        lo = getattr(stats, "min_val", None)
        hi = getattr(stats, "max_val", None)
        if threshold is None or lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
            return "unknown"
        # Shift each range so the threshold is 0; ranges in different units then combine.
        lows.append(float(lo) - threshold)
        highs.append(float(hi) - threshold)
    if not lows:
        return "unknown"
    lo, hi = min(lows), max(highs)
    if op == "<":
        return "all" if hi < 0 else "none" if lo >= 0 else "some"
    if op == "<=":
        return "all" if hi <= 0 else "none" if lo > 0 else "some"
    if op == ">":
        return "all" if lo > 0 else "none" if hi <= 0 else "some"
    return "all" if lo >= 0 else "none" if hi < 0 else "some"


def _input_names(context: dict, input_ids: List[Set[int]], side: str, visit: str,
                 preferred: Set[int] = frozenset(), fixed: Optional[List[bool]] = None) -> str:
    """Variables on `side` the derived variable is computed from at `visit`, '|'-joined.

    When several variables qualify for one input, those with a preferred concept
    (definition "preferred_input_omops", e.g. lying over standing blood pressure)
    are kept; without one, all are listed.
    """
    id_key = "somop_id" if side == "source" else "tomop_id"
    visit_key = "source_visit" if side == "source" else "target_visit"
    fixed = fixed or [False] * len(input_ids)
    names: List[str] = []
    for ids, is_fixed in zip(input_ids, fixed):
        rows = [r for r in _rows_with_ids(context[side], ids) if _visit(r.get("visit")) == visit]
        if not rows:
            rows = [r for r in _rows_with_ids(context["mapped"], ids, id_key)
                    if _visit(r.get(visit_key)) == visit]
        if not rows and is_fixed:
            rows = _rows_with_ids(context[side], ids) or _rows_with_ids(context["mapped"], ids, id_key)
        id_key_row = "omop_id" if rows and "omop_id" in rows[0] else id_key
        best = [r for r in rows if _as_int(r.get(id_key_row)) in preferred]
        rows = best or rows
        for r in rows:
            # a stand-in for a derived input lists the real variables beneath it
            names.extend(str(r.get("derived_inputs") or r.get(side) or "").split("|"))
    return "|".join(dict.fromkeys(n for n in names if n))


def _name_for_visit(rows: list, visit: str, default: str, key: str) -> str:
    for row in rows:
        if _visit(row.get("visit")) == visit:
            return row.get(key) or default
    return default


def derived_variable_rows(
    context: dict,
    definition: dict,
    derived_ids: Set[int],
    input_ids: List[Set[int]],
    condition_ids: Set[int],
    nodes: Dict[str, list],
) -> List[Dict[str, Any]]:
    """Rows for one derived variable between two studies (empty if none apply)."""
    name = definition["name"]
    code, label = definition["code"], definition["label"]
    omop_id = int(definition["omop_id"])
    condition = definition.get("condition")
    preferred = {int(i) for i in definition.get("preferred_input_omops", [])}
    fixed = fixed_mask(definition)

    source_has = _rows_with_ids(context["source"], derived_ids)
    target_has = _rows_with_ids(context["target"], derived_ids)
    if source_has and target_has:
        return []
    for row in context["mapped"]:
        if _as_int(row.get("somop_id")) in derived_ids and _as_int(row.get("tomop_id")) in derived_ids:
            return []

    source_visits = _input_visits(context, input_ids, "source", fixed)
    target_visits = _input_visits(context, input_ids, "target", fixed)
    source_visits |= {_visit(r.get("visit")) for r in source_has} - {""}
    target_visits |= {_visit(r.get("visit")) for r in target_has} - {""}
    if not source_visits or not target_visits:
        return []

    aligned = [(s, t) for s in source_visits for t in target_visits
               if FuzzyMatcher.check_visit_string(s, t)]
    if not aligned:
        return []

    stats_type = "continuous_variable"
    has_rows = source_has + target_has
    if has_rows and has_rows[0].get("stats_type"):
        stats_type = has_rows[0].get("stats_type")
    src_unit = source_has[0].get("unit_label") if source_has else ""
    tgt_unit = target_has[0].get("unit_label") if target_has and not src_unit else ""
    unit = definition.get("unit", "")

    rule = derivation_rule(definition)

    rows = []
    for src_visit, tgt_visit in aligned:
        derived_name = f"derived_{name}"
        source_name = _name_for_visit(source_has, src_visit, derived_name, "source")
        target_name = _name_for_visit(target_has, tgt_visit, derived_name, "target")

        checks = {}
        for side, var, visit in (("source", source_name, src_visit), ("target", target_name, tgt_visit)):
            computed = var == derived_name
            checks[side] = (check_condition(condition, condition_ids, nodes[side], visit)
                            if condition and computed else "")
        if "none" in checks.values():
            continue

        row = {
            "source": source_name, "target": target_name,
            # A side that only computes the variable has no dictionary label;
            # it falls back to the standard label.
            "source_label": _name_for_visit(source_has, src_visit, label, "description"),
            "target_label": _name_for_visit(target_has, tgt_visit, label, "description"),
            "somop_id": omop_id, "tomop_id": omop_id,
            "scode": code, "slabel": label, "tcode": code, "tlabel": label,
            "source_visit": src_visit, "target_visit": tgt_visit,
            "category": definition["category"],
            "source_type": stats_type, "target_type": stats_type,
            "source_unit": src_unit or unit, "target_unit": tgt_unit or unit,
            "source_composite_code_labels": label, "source_composite_code_omop_ids": f"{omop_id}",
            "target_composite_code_labels": label, "target_composite_code_omop_ids": f"{omop_id}",
            "mapping_relation": MappingRelation.SymbolicCloseMatch.value,
            "context_match_type": ContextMatchType.PARTIAL.value,
            "sim_score": 0.8,
            "derived_variable_name": name,
            "transformation_rule": rule,
            "source_derivation_condition": checks["source"],
            "target_derivation_condition": checks["target"],
            # input variables of a computed side; blank where the study has the variable
            "source_derivation_inputs": _input_names(context, input_ids, "source", src_visit, preferred, fixed)
                                        if source_name == derived_name else "",
            "target_derivation_inputs": _input_names(context, input_ids, "target", tgt_visit, preferred, fixed)
                                        if target_name == derived_name else "",
        }
        rows.append(row)
    return rows


def fixed_mask(definition: dict) -> List[bool]:
    """Per required input: True if the definition lists it in "fixed_inputs"."""
    fixed = {int(i) for i in definition.get("fixed_inputs", [])}
    return [int(i) in fixed for i in definition["required_omops"]]


def derivation_rule(definition: dict) -> str:
    """transformation_rule text: the formula (when configured), the inputs and the condition."""
    name, inputs = definition["name"], definition["required_omops"]
    formula = definition.get("formula")
    rule = (f"Derived variable {name}: {formula}. Inputs: {inputs}." if formula
            else f"Derived variable {name} using parameter columns {inputs}.")
    if definition.get("fixed_inputs"):
        rule += f" Fixed inputs (do not change over time, reused at every visit): {definition['fixed_inputs']}."
    if definition.get("condition"):
        rule += f" Condition: {condition_text(definition['condition'])}."
    return rule


def _real_variable_stats(row: dict, nodes_by_name: Dict[str, Dict[str, Any]]) -> None:
    """A side with the real variable keeps its own min, max and data type."""
    for side in ("source", "target"):
        node = nodes_by_name[side].get(row.get(side))
        if node is None:
            continue
        stats = node.statistics[0] if isinstance(node.statistics, tuple) else node.statistics
        row[f"{side}_min_val"] = getattr(stats, "min_val", None)
        row[f"{side}_max_val"] = getattr(stats, "max_val", None)
        row[f"{side}_data_type"] = node.data_type or ""


def _is_input_of_another(graph, definition: dict, definitions: List[dict]) -> bool:
    """True if some other definition lists this one's concept among its inputs."""
    own = int(definition["omop_id"])
    for other in definitions:
        if other is definition:
            continue
        for i in other["required_omops"]:
            if int(i) == own or (graph is not None and graph.check_concept_match(own, int(i))[0]):
                return True
    return False


def _derived_input_stand_ins(context: dict, graph, definitions: List[dict],
                             study_ids: Set[int]) -> Dict[int, Dict[str, list]]:
    """Stand-in variables for derived variables that are inputs of other definitions.

    A study that lacks such a variable (e.g. Age) but can compute it from real
    variables at a visit gets a stand-in element there, so a definition that
    needs it (e.g. CKD-EPI) can be computed. Stand-ins are built from real
    variables only: one level of derivation, no chains or loops. They only
    serve as inputs and never become rows themselves.
    """
    out: Dict[int, Dict[str, list]] = {}
    for definition in definitions:
        if not _is_input_of_another(graph, definition, definitions):
            continue
        omop_id = int(definition["omop_id"])
        own_ids = same_concept_ids(graph, omop_id, study_ids)
        input_ids = [same_concept_ids(graph, i, study_ids) for i in definition["required_omops"]]
        fixed = fixed_mask(definition)
        name = f"derived_{definition['name']}"
        per_side = {}
        for side in ("source", "target"):
            have = {_visit(r.get("visit")) for r in _rows_with_ids(context[side], own_ids)}
            per_side[side] = [
                {"omop_id": omop_id, "visit": visit, side: name, "source": name,
                 "description": definition["label"],
                 "derived_inputs": _input_names(context, input_ids, side, visit, fixed=fixed)}
                for visit in sorted(_input_visits(context, input_ids, side, fixed) - have)
            ]
        if per_side["source"] or per_side["target"]:
            out[omop_id] = per_side
    return out


def compute_derived_variables(df: pd.DataFrame, src_collection, tgt_collection,
                              graph, definitions: List[dict]) -> pd.DataFrame:
    """Append derived-variable rows to the mapped DataFrame."""
    nodes = {"source": list(src_collection.variables), "target": list(tgt_collection.variables)}
    context = {
        "source": [n.to_element_dict("source") for n in nodes["source"]],
        "target": [n.to_element_dict("target") for n in nodes["target"]],
        "mapped": df.to_dict("records"),
    }
    study_ids = {i for n in nodes["source"] + nodes["target"] if (i := _as_int(n.main_id)) is not None}

    stand_ins = _derived_input_stand_ins(context, graph, definitions, study_ids)
    study_ids |= set(stand_ins)

    new_rows = []
    for definition in definitions:
        condition = definition.get("condition")
        derived_ids = same_concept_ids(graph, definition["omop_id"], study_ids)
        # other definitions' stand-ins may serve as inputs; never the variable's own
        ctx = {**context, **{side: context[side] + [r for d, rows in stand_ins.items()
                                                     if int(d) not in derived_ids
                                                     for r in rows[side]]
                             for side in ("source", "target")}}
        new_rows.extend(derived_variable_rows(
            ctx, definition,
            derived_ids=derived_ids,
            input_ids=[same_concept_ids(graph, i, study_ids) for i in definition["required_omops"]],
            condition_ids=same_concept_ids(graph, condition["input"], study_ids) if condition else set(),
            nodes=nodes,
        ))

    nodes_by_name = {side: {n.name: n for n in nodes[side]} for side in nodes}
    for row in new_rows:
        _real_variable_stats(row, nodes_by_name)

    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    return df
