"""Manage mapping cache: admin endpoints over the cached pair CSVs.

The mapping cache is the folder of per-pair CSVs that CohortVarLinker writes
(CohortVarLinker settings.output_dir). A pair's current file is the one the
cache lookup serves (find_cached_csv: the newest non-empty CSV named for the
pair). Files it replaced live in the replaced_due_to_* subfolders
(CohortVarLinker.main.REPLACED_SUBFOLDERS, archive_replaced_csv).

  GET  /api/admin/mapping-cache                  every pair: current file, other
                                                 files in the cache folder, archived versions
  POST /api/admin/mapping-cache/upload-preview   check an uploaded file for a pair and
                                                 count it against the current file
  POST /api/admin/mapping-cache/upload-confirm   archive the current file
                                                 (replaced_due_to_manual_upload/) and put
                                                 the uploaded one in its place
  GET  /api/admin/mapping-cache/file?path=...    download a listed file (current or archived)

Upload is two calls on purpose: the preview changes nothing; the confirm call
sends the file again with the current file it was compared with, and is refused
(409) if that file changed in between or a mapping run holds the mapping lock.
Every endpoint is admin-only on the server.
"""

import csv
import io
import json
import logging
import os
import re
import sys
import threading
import time
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from src.auth import get_current_user
from src.config import settings

try:
    import fcntl
except ImportError:  # pragma: no cover - not on Windows
    fcntl = None

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../CohortVarLinker')))

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
# In a subfolder: /get-cached-mapping-file serves any top-level file by name.
UPLOAD_LOG_NAME = os.path.join(".manual_uploads", "log.jsonl")
_ARCHIVE_SUFFIX = re.compile(r"__replaced_\d{8}-\d{6}(?:_\d+)?$")


def _require_admin(user: dict) -> str:
    email = (user.get("email") or "").lower()
    if email not in settings.admins_list:
        raise HTTPException(status_code=403, detail="Admins only.")
    return email


def _output_dir() -> str:
    from CohortVarLinker.src.config import settings as cvl_settings
    return os.path.realpath(cvl_settings.output_dir)


def _archive_folders() -> dict[str, str]:
    """reason key -> subfolder name."""
    from CohortVarLinker.main import REPLACED_SUBFOLDERS
    return dict(REPLACED_SUBFOLDERS)


# ---------------------------------------------------------------------------
# Filenames
# ---------------------------------------------------------------------------

def _known_cohort_ids() -> set[str]:
    try:
        from src.mapping_maintenance import _cohort_folders
        return {f.lower().replace(" ", "-") for f in _cohort_folders()} | {f.lower() for f in _cohort_folders()}
    except Exception:
        return set()


def _parse_pair(filename: str, known: set[str]) -> Optional[tuple[str, str]]:
    """(source, target) of a pair CSV name, archived names included, or None.

    Names are {source}_{target}[_{embed}+{llm}_{mode}[_full]].csv. The cohorts
    are the parts before the one holding '+'; a name without the config is just
    the two cohorts. Cohort names with an underscore are split where both
    halves are known cohort ids.
    """
    if not filename.lower().endswith(".csv"):
        return None
    stem = _ARCHIVE_SUFFIX.sub("", filename[:-4])
    parts = stem.split("_")
    plus = next((i for i, p in enumerate(parts) if "+" in p), None)
    cohorts = parts[:plus] if plus is not None else parts
    if len(cohorts) == 2:
        return cohorts[0].lower(), cohorts[1].lower()
    if len(cohorts) > 2:
        for i in range(1, len(cohorts)):
            s, t = "_".join(cohorts[:i]).lower(), "_".join(cohorts[i:]).lower()
            if s in known and t in known:
                return s, t
    return None


def _spans(name: str, needle: str) -> list[tuple[int, int]]:
    out, start = [], 0
    while needle:
        i = name.find(needle, start)
        if i < 0:
            break
        out.append((i, i + len(needle)))
        start = i + 1
    return out


def _filename_names_pair(filename: str, source: str, target: str) -> bool:
    """Whether the filename holds both cohort names (any case), at places that
    do not overlap, so 'chf' inside 'time-chf' does not count for both."""
    name = filename.lower()
    for a in _spans(name, source.lower()):
        for b in _spans(name, target.lower()):
            if a[1] <= b[0] or b[1] <= a[0]:
                return True
    return False


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

_stats_cache: dict[str, tuple[float, int, dict]] = {}
_stats_lock = threading.Lock()


def _count_rows(reader: csv.DictReader) -> dict:
    """Mappings (data rows with a source), distinct source and target
    variables, and the harmonization status breakdown. A source variable is
    (source_study, source) when the file names the study per row (source-family
    rows share one file), else the source column alone; the same for targets."""
    fields = reader.fieldnames or []
    has_src_study, has_tgt_study = "source_study" in fields, "target_study" in fields
    n = 0
    sources: set = set()
    targets: set = set()
    status: dict[str, int] = {}
    for row in reader:
        src = (row.get("source") or "").strip()
        tgt = (row.get("target") or "").strip()
        if not src and not tgt:
            continue
        n += 1
        if src:
            sources.add(((row.get("source_study") or "").strip().lower(), src) if has_src_study else src)
        if tgt:
            targets.add(((row.get("target_study") or "").strip().lower(), tgt) if has_tgt_study else tgt)
        hs = (row.get("harmonization_status") or "").strip() or "(none)"
        status[hs] = status.get(hs, 0) + 1
    return {
        "mappings": n,
        "source_variables": len(sources),
        "target_variables": len(targets),
        "harmonization_status": status,
        "columns": list(fields),
    }


def _file_stats(path: str) -> dict:
    """Counts for a CSV on disk, cached by path, mtime and size."""
    st = os.stat(path)
    with _stats_lock:
        hit = _stats_cache.get(path)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            stats = _count_rows(csv.DictReader(fh))
    except Exception as e:
        stats = {"error": f"Could not read the file: {e}"}
    with _stats_lock:
        _stats_cache[path] = (st.st_mtime, st.st_size, stats)
    return stats


def _parse_upload(content: bytes) -> dict:
    """Counts for an uploaded CSV; 400 if it is not a usable pair CSV."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="The file is not UTF-8 text.")
    try:
        stats = _count_rows(csv.DictReader(io.StringIO(text, newline="")))
    except csv.Error as e:
        raise HTTPException(status_code=400, detail=f"The file is not a readable CSV: {e}")
    missing = [c for c in ("source", "target") if c not in stats["columns"]]
    if missing:
        raise HTTPException(status_code=400, detail=(
            f"The file has no {' and no '.join(repr(c) for c in missing)} column. "
            "A mapping file has one row per mapping, with the source variable in 'source' "
            "and the target variable in 'target'."))
    if stats["mappings"] == 0:
        raise HTTPException(status_code=400, detail="The file holds no mappings (no data rows).")
    return stats


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------

def _upload_log(output_dir: str) -> list[dict]:
    path = os.path.join(output_dir, UPLOAD_LOG_NAME)
    entries = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return entries


def _file_info(output_dir: str, path: str, with_stats: bool = True) -> dict:
    st = os.stat(path)
    info = {
        "path": os.path.relpath(path, output_dir),
        "filename": os.path.basename(path),
        "timestamp": st.st_mtime,
        "size": st.st_size,
    }
    if with_stats:
        info["stats"] = _file_stats(path)
    return info


def _has_rows(path: str) -> bool:
    from CohortVarLinker.main import _csv_has_rows
    return _csv_has_rows(path)


def _current_file(output_dir: str, source: str, target: str) -> Optional[str]:
    from CohortVarLinker.main import find_cached_csv
    path = find_cached_csv(source, target, output_dir)
    return os.path.realpath(path) if path else None


def _list_pairs(output_dir: str) -> dict:
    known = _known_cohort_ids()
    folders = _archive_folders()
    pairs: dict[tuple[str, str], dict] = {}
    unparsed: list[str] = []

    def pair(key):
        return pairs.setdefault(key, {"source": key[0], "target": key[1],
                                      "current": None, "others": [], "archived": []})

    top = [f for f in os.listdir(output_dir)
           if f.lower().endswith(".csv") and os.path.isfile(os.path.join(output_dir, f))]
    for f in top:
        key = _parse_pair(f, known)
        if key is None:
            unparsed.append(f)
            continue
        pair(key)["_top"] = pair(key).get("_top", []) + [f]

    for reason, folder in folders.items():
        d = os.path.join(output_dir, folder)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            p = os.path.join(d, f)
            if not f.lower().endswith(".csv") or not os.path.isfile(p):
                continue
            key = _parse_pair(f, known)
            if key is None:
                unparsed.append(os.path.join(folder, f))
                continue
            info = _file_info(output_dir, p)
            info["reason"] = reason
            pair(key)["archived"].append(info)

    uploads = {}
    for e in _upload_log(output_dir):
        uploads[e.get("filename")] = e  # the latest upload under a name wins

    for key, entry in pairs.items():
        current = _current_file(output_dir, *key) if entry.get("_top") else None
        for f in entry.pop("_top", []):
            p = os.path.realpath(os.path.join(output_dir, f))
            if p == current:
                info = _file_info(output_dir, p)
                up = uploads.get(f)
                # An upload log entry applies only while the file is the one uploaded.
                if up and abs(float(up.get("file_mtime") or 0) - info["timestamp"]) < 1:
                    info["manual_upload"] = {k: up.get(k) for k in ("uploaded_by", "uploaded_at", "original_filename")}
                else:
                    try:
                        from CohortVarLinker.src import llm_decisions
                        info["compute"] = llm_decisions.pair_stats(*key)
                    except Exception:
                        info["compute"] = None
                entry["current"] = info
            else:
                info = _file_info(output_dir, p, with_stats=_has_rows(p))
                info["empty"] = not _has_rows(p)
                entry["others"].append(info)
        entry["others"].sort(key=lambda x: x["timestamp"], reverse=True)
        entry["archived"].sort(key=lambda x: x["timestamp"], reverse=True)

    ordered = sorted(pairs.values(), key=lambda e: (
        e["current"] is None, -(e["current"] or {}).get("timestamp", 0), e["source"], e["target"]))
    return {"pairs": ordered, "unparsed": sorted(unparsed), "archive_folders": folders}


@router.get("/admin/mapping-cache")
def list_mapping_cache(user: Any = Depends(get_current_user)):
    _require_admin(user)
    output_dir = _output_dir()
    if not os.path.isdir(output_dir):
        return {"pairs": [], "unparsed": [], "archive_folders": _archive_folders(), "output_dir_missing": True}
    return _list_pairs(output_dir)


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

async def _read_upload(file: UploadFile, source: str, target: str) -> tuple[str, bytes]:
    source, target = source.strip().lower(), target.strip().lower()
    if not source or not target:
        raise HTTPException(status_code=400, detail="Source and target cohort are required.")
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="The mapping file must be a .csv file.")
    if not _filename_names_pair(filename, source, target):
        raise HTTPException(status_code=400, detail=(
            f"The file name '{filename}' must contain both the source cohort name '{source}' "
            f"and the target cohort name '{target}'. Rename the file and try again."))
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail=f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    return filename, content


def _column_diff(current: Optional[dict], new: dict) -> dict:
    if not current or "columns" not in current:
        return {"missing": [], "extra": []}
    cur, nw = current["columns"], new["columns"]
    return {"missing": [c for c in cur if c not in nw], "extra": [c for c in nw if c not in cur]}


def _public_stats(stats: Optional[dict]) -> Optional[dict]:
    return None if stats is None else {k: v for k, v in stats.items() if k != "columns"}


@router.post("/admin/mapping-cache/upload-preview")
async def upload_preview(
    source: str = Form(...),
    target: str = Form(...),
    file: UploadFile = File(...),
    user: Any = Depends(get_current_user),
):
    """Check an uploaded pair CSV and count it next to the current file.
    Changes nothing on disk."""
    _require_admin(user)
    filename, content = await _read_upload(file, source, target)
    new_stats = await run_in_threadpool(_parse_upload, content)
    output_dir = _output_dir()
    source, target = source.strip().lower(), target.strip().lower()
    current_path = _current_file(output_dir, source, target) if os.path.isdir(output_dir) else None
    current = _file_info(output_dir, current_path) if current_path else None
    return {
        "source": source,
        "target": target,
        "uploaded_filename": filename,
        "uploaded_size": len(content),
        "new": _public_stats(new_stats),
        "current": None if current is None else {**current, "stats": _public_stats(current["stats"])},
        "columns": _column_diff(current["stats"] if current else None, new_stats),
        "stored_as": os.path.basename(current_path) if current_path else _default_name(source, target),
    }


def _default_name(source: str, target: str) -> str:
    from CohortVarLinker.naming import csv_name
    return csv_name(source, target)


class _MappingLockBusy(Exception):
    pass


class _try_mapping_lock:
    """The mapping lock of CohortVarLinker.main (thread lock, then the flock on
    output_dir/.mapping.lock), taken without waiting: a mapping run holds it
    for up to the better part of an hour, so a busy lock is reported instead."""

    def __enter__(self):
        from CohortVarLinker.main import _pipeline_lock, _LOCKFILE_NAME
        self._tlock = _pipeline_lock
        if not self._tlock.acquire(blocking=False):
            raise _MappingLockBusy()
        self._fh = None
        if fcntl is not None:
            try:
                out = _output_dir()
                os.makedirs(out, exist_ok=True)
                self._fh = open(os.path.join(out, _LOCKFILE_NAME), "a")
                fcntl.flock(self._fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self._fh.close()
                self._tlock.release()
                raise _MappingLockBusy()
            except Exception:
                if self._fh:
                    self._fh.close()
                self._tlock.release()
                raise
        return self

    def __exit__(self, *exc):
        if self._fh is not None:
            try:
                fcntl.flock(self._fh, fcntl.LOCK_UN)
            finally:
                self._fh.close()
        self._tlock.release()
        return False


@router.post("/admin/mapping-cache/upload-confirm")
async def upload_confirm(
    source: str = Form(...),
    target: str = Form(...),
    file: UploadFile = File(...),
    expected_current: str = Form(""),
    expected_current_mtime: Optional[float] = Form(None),
    user: Any = Depends(get_current_user),
):
    """Archive the pair's current file and store the uploaded one in its place.

    expected_current (filename, empty for none) and expected_current_mtime are
    what the preview compared with; if the current file is no longer that, the
    call is refused (409) and nothing changes. The new file is written under the
    current file's name (else the default name for the pair), so every cache
    lookup serves it. Any other file the mapping run would read before it (the
    default-config name or its legacy *_full twin) is archived too.
    """
    email = _require_admin(user)
    filename, content = await _read_upload(file, source, target)
    new_stats = await run_in_threadpool(_parse_upload, content)
    source, target = source.strip().lower(), target.strip().lower()
    output_dir = _output_dir()
    os.makedirs(output_dir, exist_ok=True)

    from CohortVarLinker.main import _find_pair_csv, archive_replaced_csv
    from CohortVarLinker.naming import config_tag

    try:
        with _try_mapping_lock():
            current_path = _current_file(output_dir, source, target)
            current_name = os.path.basename(current_path) if current_path else ""
            changed = current_name != (expected_current or "")
            if current_path and not changed and expected_current_mtime is not None:
                changed = abs(os.path.getmtime(current_path) - float(expected_current_mtime)) >= 1
            if changed:
                raise HTTPException(status_code=409, detail=(
                    "The current file of this pair changed since the preview. "
                    "Reload the page and upload again."))

            dest_name = current_name or _default_name(source, target)
            dest = os.path.join(output_dir, dest_name)
            if os.path.dirname(os.path.realpath(dest)) != output_dir:
                raise HTTPException(status_code=400, detail="Invalid target file name.")

            tmp = f"{dest}.upload{os.getpid()}"
            with open(tmp, "wb") as fh:
                fh.write(content)
            try:
                to_archive = [current_path]
                shadow = _find_pair_csv(source, target, config_tag())
                if shadow:
                    to_archive.append(os.path.realpath(shadow))
                archived = []
                for p in dict.fromkeys(p for p in to_archive if p and os.path.exists(p)):
                    moved = archive_replaced_csv(p, "manual_upload")
                    if moved:
                        archived.append(os.path.relpath(moved, output_dir))
                os.replace(tmp, dest)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
    except _MappingLockBusy:
        raise HTTPException(status_code=409, detail=(
            "A mapping run or cache maintenance is in progress. Try again when it has finished."))

    entry = {
        "filename": dest_name,
        "source": source,
        "target": target,
        "original_filename": filename,
        "uploaded_by": email,
        "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "file_mtime": os.path.getmtime(dest),
        "archived": archived,
        "stats": _public_stats(new_stats),
    }
    try:
        log_path = os.path.join(output_dir, UPLOAD_LOG_NAME)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.warning("[mapping_cache_admin] could not write the upload log: %s", e)
    logger.info("[mapping_cache_admin] %s replaced %s -> %s with %s (archived: %s)",
                email, source, target, filename, archived)
    return {"stored_as": dest_name, "archived": archived, "stats": entry["stats"]}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

@router.get("/admin/mapping-cache/file")
def download_cache_file(path: str = Query(...), user: Any = Depends(get_current_user)):
    """A pair CSV of the cache folder or one of its archive subfolders."""
    _require_admin(user)
    output_dir = _output_dir()
    full = os.path.realpath(os.path.join(output_dir, path))
    folder = os.path.dirname(full)
    allowed = {output_dir} | {os.path.join(output_dir, f) for f in _archive_folders().values()}
    if folder not in allowed or not full.lower().endswith(".csv") or not os.path.isfile(full):
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(full, media_type="text/csv", filename=os.path.basename(full))
