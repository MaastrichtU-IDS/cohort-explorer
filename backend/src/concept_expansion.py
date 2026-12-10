"""Concept-hierarchy matching for the explore page's sentence search (/cohorts-new).

A search term such as "beta blocker" should find a variable mapped to the RxNorm
ingredient metoprolol, although neither its label nor its concept name says
"beta blocker": metoprolol is equivalent to ATC C07AB02, which "is a" C07AB
"Beta blocking agents, selective", which "is a" C07A "BETA BLOCKING AGENTS".

For every OMOP concept the catalogue's variables are mapped to, this module walks
the OMOP graph CohortVarLinker builds (validate_cde.get_omop_graph): the concept's
equivalence closure (ATC ↔ RxNorm ↔ SNOMED …), then "is a" upwards, a few levels.
A variable matches a term when the term's words (lightly stemmed: "blocker" and
"blocking" agree) all occur in the name or a synonym of the concept itself or of
one of those ancestors. Each hit says which concept it matched through, and how
many levels up, so the page can show why.

  POST /api/concept-expansion  {"terms": ["beta blocker", ...]}
    → {"available": true,
       "results": {"beta blocker": {"concepts": [{id, name, vocabulary, code}],
                                    "too_broad": false,
                                    "hits": {"<cohort>": [{var_name, via_id, via_name,
                                                           via_vocabulary, via_code, depth}]}}}}
    → {"available": false, "reason": "..."} when the OMOP graph cannot be loaded.

The ancestor index is built once per load of the cohorts cache (a few thousand
concepts) and kept in memory.
"""

import logging
import re
import threading
from typing import Any

from fastapi import APIRouter, Depends

from src.auth import get_current_user
from src.cohort_cache import get_cohorts_from_cache

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_UP = 6            # "is a" levels above the variable's concept
MAX_TERMS = 12
MAX_CONCEPTS = 400    # a term matching more concepts than this is too generic to expand
_lock = threading.Lock()
_state: dict[str, Any] = {"key": None, "vars": {}, "anc": {}, "names": {}}

_SUFFIXES = ("ings", "ing", "ers", "er", "ors", "or", "ies", "es", "s")


def _stem(word: str) -> str:
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)] + ("y" if suf == "ies" else "")
    return word


def _words(text: str) -> set[str]:
    return {_stem(w) for w in re.split(r"[^a-z0-9]+", str(text).lower()) if len(w) >= 2}


def _attr(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _to_int(value: Any) -> int | None:
    try:
        s = str(value).strip()
        return int(float(s)) if s and s.lower() not in ("nan", "none") else None
    except (TypeError, ValueError):
        return None


def _build_index(g: Any, cohorts: dict[str, Any]) -> None:
    """omop id → the catalogue variables mapped to it; omop id → {ancestor: depth};
    ancestor → (stemmed words of its name and synonyms, display record)."""
    by_concept: dict[int, list[tuple[str, str]]] = {}
    for cohort_id, cohort in cohorts.items():
        for var_name, var in (_attr(cohort, "variables") or {}).items():
            oid = _to_int(_attr(var, "omop_id"))
            if oid is not None:
                by_concept.setdefault(oid, []).append((cohort_id, var_name))
    anc: dict[int, dict[int, int]] = {}
    names: dict[int, tuple[set[str], dict[str, Any]]] = {}
    for oid in by_concept:
        if oid not in g.graph:
            continue
        seeds = set(g._equiv_closure(oid)) | {oid}
        reach = {s: 0 for s in seeds}
        for node, depth in g._bfs_dir(seeds, MAX_UP, "up").items():
            reach.setdefault(node, depth)
        anc[oid] = reach
        for node in reach:
            if node in names:
                continue
            name = g.get_node_attr(node, "concept_name")
            syn = g.get_node_attr(node, "synonyms")
            names[node] = (_words(f"{name} {syn}"), {
                "id": node, "name": name,
                "vocabulary": g.get_node_attr(node, "vocabulary"), "code": g.get_node_attr(node, "code"),
            })
    _state.update(vars=by_concept, anc=anc, names=names)
    logger.info("Concept expansion index: %d catalogue concepts, %d concepts with their ancestors", len(anc), len(names))


def _ensure_index() -> str | None:
    """Builds the index when the cohorts cache changed; returns a reason when it cannot."""
    try:
        from CohortVarLinker.validate_cde import get_omop_graph
    except Exception as exc:  # pragma: no cover - deployment without CohortVarLinker
        return f"OMOP graph unavailable: {exc}"
    cohorts = get_cohorts_from_cache("")
    key = (len(cohorts), sum(len(_attr(c, "variables") or {}) for c in cohorts.values()))
    with _lock:
        if _state["key"] == key:
            return None
        try:
            g = get_omop_graph()
        except Exception as exc:
            logger.warning("Concept expansion: cannot load the OMOP graph: %s", exc)
            return f"OMOP graph unavailable: {exc}"
        _build_index(g, cohorts)
        _state["key"] = key
    return None


def expand(term: str) -> dict[str, Any]:
    want = _words(term)
    if not want:
        return {"concepts": [], "too_broad": False, "hits": {}}
    matched = {nid for nid, (words, _) in _state["names"].items() if want <= words}
    if len(matched) > MAX_CONCEPTS:
        return {"concepts": [], "too_broad": True, "hits": {}}
    hits: dict[str, list[dict[str, Any]]] = {}
    used: dict[int, int] = {}
    for oid, reach in _state["anc"].items():
        best = min(((d, n) for n, d in reach.items() if n in matched), default=None)
        if best is None:
            continue
        depth, via = best
        used[via] = used.get(via, 0) + 1
        rec = _state["names"][via][1]
        for cohort_id, var_name in _state["vars"].get(oid, []):
            hits.setdefault(cohort_id, []).append({
                "var_name": var_name, "via_id": via, "via_name": rec["name"],
                "via_vocabulary": rec["vocabulary"], "via_code": rec["code"], "depth": depth,
            })
    concepts = [_state["names"][n][1] for n, _ in sorted(used.items(), key=lambda x: -x[1])[:8]]
    return {"concepts": concepts, "too_broad": False, "hits": hits}


@router.post("/concept-expansion")
def concept_expansion(body: dict[str, Any], user: Any = Depends(get_current_user)) -> dict[str, Any]:
    terms = [str(t).strip() for t in (body.get("terms") or []) if len(str(t).strip()) >= 3][:MAX_TERMS]
    reason = _ensure_index()
    if reason:
        return {"available": False, "reason": reason, "results": {}}
    return {"available": True, "results": {t: expand(t) for t in terms}}
