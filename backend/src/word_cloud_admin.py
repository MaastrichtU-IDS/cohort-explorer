"""Word clouds of the explore page's sentence builder (/cohorts-new): the list of
phrases admins have excluded from them.

The clouds themselves are computed in the browser from the variable labels of
every cohort (frontend/src/components/explore-lab/phrases.ts), one per criterion
type (medication, measurement, condition, observation). Phrases that only repeat
a longer one are dropped there automatically ("redundant"); this module keeps the
other exclusion list, "admin excluded", chosen by hand on /word-clouds.

  GET  /api/word-cloud-exclusions   {"admin_excluded": {"<domain>": ["phrase", ...]}}
                                    any signed-in user (the explore page reads it)
  POST /api/word-cloud-exclusions   {"domain": ..., "phrase": ..., "excluded": bool}
                                    admins only; returns the updated list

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

DOMAINS = ("drug", "measurement", "condition", "observation")
_lock = threading.Lock()


def _path() -> str:
    return os.path.join(settings.data_folder, "word_cloud_exclusions.json")


def _read() -> dict[str, list[str]]:
    try:
        with open(_path(), encoding="utf-8") as f:
            raw = json.load(f).get("admin_excluded", {})
    except FileNotFoundError:
        raw = {}
    except Exception as exc:  # a broken file must not break the explore page
        logger.warning("Cannot read word cloud exclusions: %s", exc)
        raw = {}
    return {d: sorted({str(p).strip().lower() for p in raw.get(d, []) if str(p).strip()}) for d in DOMAINS}


def _write(data: dict[str, list[str]]) -> None:
    path = _path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"admin_excluded": data}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


@router.get("/word-cloud-exclusions")
def get_exclusions(user: Any = Depends(get_current_user)) -> dict[str, Any]:
    return {"admin_excluded": _read()}


@router.post("/word-cloud-exclusions")
def set_exclusion(body: dict[str, Any], user: Any = Depends(get_current_user)) -> dict[str, Any]:
    email = (user.get("email") or "").lower()
    if email not in settings.admins_list:
        raise HTTPException(status_code=403, detail="Admins only.")
    domain = str(body.get("domain") or "")
    phrase = str(body.get("phrase") or "").strip().lower()
    if domain not in DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {', '.join(DOMAINS)}")
    if not phrase or len(phrase) > 300:
        raise HTTPException(status_code=400, detail="phrase is required (at most 300 characters)")
    with _lock:
        data = _read()
        current = set(data[domain])
        if body.get("excluded", True):
            current.add(phrase)
        else:
            current.discard(phrase)
        data[domain] = sorted(current)
        _write(data)
    logger.info("Word cloud exclusion by %s: %s '%s' -> %s", email, domain, phrase, bool(body.get("excluded", True)))
    return {"admin_excluded": data}
