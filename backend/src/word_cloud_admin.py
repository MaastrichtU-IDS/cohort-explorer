"""Word clouds of the explore page's sentence builder (/cohorts-new): what admins
have changed in them: the phrases they excluded, the items they merged (e.g.
"acei" into "ace inhibitor"), and the merge suggestions they rejected.

The clouds themselves are computed in the browser from the variable labels of
every cohort (frontend/src/components/explore-lab/phrases.ts), one per criterion
type: medication ("drug") and recorded data ("records": every other variable).
Lists stored for the former per-domain clouds (measurement, condition,
observation) are read as recorded data, and saved that way on the next change. Phrases that only repeat
a longer one are dropped there automatically ("redundant"); this module keeps the
other exclusion list, "admin excluded", chosen by hand on /word-clouds, and the
merges. Items are named by their folded key (lower case, no punctuation, no
spaces, singular: frontend/src/components/explore-lab/fold.ts).

  GET  /api/word-cloud-exclusions   {"admin_excluded": {"<domain>": ["key", ...]},
                                     "merges": {"<domain>": {"from key": "into key"}},
                                     "rejected_merges": {"<domain>": ["from key>into key", ...]}}
                                    any signed-in user (the explore page reads it)
  POST /api/word-cloud-exclusions   {"domain": ..., "phrase": ..., "excluded": bool}
                                    admins only; returns the updated settings
  POST /api/word-cloud-merges       {"domain": ..., "from": ..., "to": ..., "action": "merge" | "split" | "reject" | "unreject"}
                                    admins only; returns the updated settings

Stored in <data folder>/word_cloud_exclusions.json.
"""

import json
import logging
import os
import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from src.auth import get_current_user
from src.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()

DOMAINS = ("drug", "records")
LEGACY = ("measurement", "condition", "observation")  # now part of "records"
_lock = threading.Lock()


def _path() -> str:
    return os.path.join(settings.data_folder, "word_cloud_exclusions.json")


def _keys(raw: Any) -> list[str]:
    return sorted({str(p).strip().lower() for p in (raw or []) if str(p).strip()})


def _read() -> dict[str, Any]:
    try:
        with open(_path(), encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        raw = {}
    except Exception as exc:  # a broken file must not break the explore page
        logger.warning("Cannot read word cloud settings: %s", exc)
        raw = {}
    excluded = raw.get("admin_excluded", {}) or {}
    merges = raw.get("merges", {}) or {}
    rejected = raw.get("rejected_merges", {}) or {}

    def parts(d: str) -> tuple[str, ...]:
        return (*LEGACY, d) if d == "records" else (d,)

    def merged_map(d: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for part in parts(d):
            out.update({str(k).lower(): str(v).lower() for k, v in (merges.get(part) or {}).items() if k and v and k != v})
        return out

    return {
        "admin_excluded": {d: _keys([p for part in parts(d) for p in (excluded.get(part) or [])]) for d in DOMAINS},
        "merges": {d: merged_map(d) for d in DOMAINS},
        "rejected_merges": {d: _keys([p for part in parts(d) for p in (rejected.get(part) or [])]) for d in DOMAINS},
    }


def _write(data: dict[str, Any]) -> None:
    path = _path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _require_admin(user: Any) -> str:
    email = (user.get("email") or "").lower()
    if email not in settings.admins_list:
        raise HTTPException(status_code=403, detail="Admins only.")
    return email


def _domain(body: dict[str, Any]) -> str:
    domain = str(body.get("domain") or "")
    if domain not in DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {', '.join(DOMAINS)}")
    return domain


def _key(body: dict[str, Any], field: str) -> str:
    key = str(body.get(field) or "").strip().lower()
    if not key or len(key) > 300:
        raise HTTPException(status_code=400, detail=f"{field} is required (at most 300 characters)")
    return key


def _root(merges: dict[str, str], key: str) -> str:
    seen = set()
    while key in merges and key not in seen:
        seen.add(key)
        key = merges[key]
    return key


@router.get("/word-cloud-exclusions")
def get_exclusions(user: Any = Depends(get_current_user)) -> dict[str, Any]:
    return _read()


@router.post("/word-cloud-exclusions")
def set_exclusion(body: dict[str, Any], user: Any = Depends(get_current_user)) -> dict[str, Any]:
    email = _require_admin(user)
    domain = _domain(body)
    phrase = _key(body, "phrase")
    with _lock:
        data = _read()
        current = set(data["admin_excluded"][domain])
        if body.get("excluded", True):
            current.add(phrase)
        else:
            current.discard(phrase)
        data["admin_excluded"][domain] = sorted(current)
        _write(data)
    logger.info("Word cloud exclusion by %s: %s '%s' -> %s", email, domain, phrase, bool(body.get("excluded", True)))
    return data


@router.post("/word-cloud-merges")
def set_merge(body: dict[str, Any], user: Any = Depends(get_current_user)) -> dict[str, Any]:
    """Merge one item into another, split it off again, or reject (un-reject) a
    suggestion to merge them."""
    email = _require_admin(user)
    domain = _domain(body)
    action = str(body.get("action") or ("merge" if body.get("to") else "split"))
    if action not in ("merge", "split", "reject", "unreject"):
        raise HTTPException(status_code=400, detail="action must be merge, split, reject or unreject")
    src = _key(body, "from")
    with _lock:
        data = _read()
        merges = data["merges"][domain]
        rejected = set(data["rejected_merges"][domain])
        if action == "split":
            merges.pop(src, None)
        else:
            dst = _key(body, "to")
            if action == "merge":
                if _root(merges, dst) == src or dst == src:
                    raise HTTPException(status_code=400, detail="An item cannot be merged into itself or into an item merged into it.")
                merges[src] = dst
                rejected.discard(f"{src}>{dst}")
            elif action == "reject":
                rejected.add(f"{src}>{dst}")
            else:
                rejected.discard(f"{src}>{dst}")
        data["rejected_merges"][domain] = sorted(rejected)
        _write(data)
    logger.info("Word cloud merge by %s: %s %s '%s' -> '%s'", email, domain, action, src, body.get("to"))
    return data
