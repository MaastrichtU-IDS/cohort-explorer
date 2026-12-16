import glob
import logging
import math
import os
import re
import shutil
import csv
import json
import warnings
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional
from re import sub

# Silence noisy openpyxl warnings that fire every time we read the central
# iCARE4CVD Cohorts Excel spreadsheet. The workbook contains data-validation
# drop-downs, conditional formatting, and a few custom extensions that
# openpyxl does not implement -- it just drops them. These are informational
# messages, not real errors, but they print dozens of lines per worker on
# startup and per upload.
warnings.filterwarnings(
    "ignore",
    message="Unknown extension is not supported and will be removed",
    module="openpyxl.*",
)
warnings.filterwarnings(
    "ignore",
    message="Conditional Formatting extension is not supported and will be removed",
    module="openpyxl.*",
)
warnings.filterwarnings(
    "ignore",
    message="Data Validation extension is not supported and will be removed",
    module="openpyxl.*",
)

import pandas as pd
import requests
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from rdflib import Graph, Literal, URIRef, Dataset
from rdflib.namespace import DC, RDF, RDFS, XSD
from SPARQLWrapper import SPARQLWrapper

from src.config import settings
from src.auth import get_current_user
from src.utils import (
    ICARE,
    curie_converter,
    extract_age_range,
    get_cohorts_metadata_query,
    init_graph,
    CMEO_KG,
    CMEO_LOCAL,
    OntologyNamespaces,
    study_design_class,
    term_iri,
    normalize_text,
    retrieve_cohorts_metadata,
    run_query
)
from src.cohort_cache import (
    ICD10_CODE_COLUMN, ICD10_TERM_COLUMN, add_cohort_to_cache, clear_cache, normalize_participants,
    split_semicolon_list,
)
from src.decentriq import create_provision_dcr, metadatadict_cols_schema1
from src.mapping_generation.retriever import map_csv_to_standard_codes
from src.mapping_logger import log_main, log_detail, MappingRun, PROCESS_SCM

router = APIRouter()


def update_upload_log(upload_data: dict):
    """Update the upload log with structured data similar to provision_dcr logging"""
    try:
        upload_log_file = os.path.join(settings.data_folder, "upload_dictionary_log.jsonl")
        with open(upload_log_file, "r") as f:
            log = json.load(f)
            log.append(upload_data)
    except (FileNotFoundError, json.JSONDecodeError):
        log = [upload_data]
    
    with open(upload_log_file, "w") as f:
        json.dump(log, f, indent=2, default=str)


def log_upload_event_csv(upload_data: dict):
    """Log upload events to CSV file for easy analysis"""
    upload_events_log = os.path.join(settings.data_folder, "upload_dictionary_events.csv")
    
    # Define the fieldnames for the CSV
    fieldnames = [
        "timestamp", "cohort_id", "user_email", "filename", "file_size_bytes", 
        "total_rows", "total_variables", "errors_count", "success", "processing_time_seconds",
        "source", "graph_triples_count"
    ]
    
    # Check if file exists to determine if we need to write headers
    file_exists = os.path.exists(upload_events_log)
    
    with open(upload_events_log, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(upload_data)


def publish_graph_to_endpoint(g: Graph, graph_uri: str | None = None) -> bool:
    """Insert the graph into the triplestore endpoint."""
    # url = f"{settings.sparql_endpoint}/store?{graph_uri}"
    url = f"{settings.sparql_endpoint}/store"
    if graph_uri:
        url += f"?graph={graph_uri}"
    headers = {"Content-Type": "application/trig"}
    g.serialize("/tmp/upload-data.trig", format="trig")
    with open("/tmp/upload-data.trig", "rb") as file:
        response = requests.post(url, headers=headers, data=file, timeout=120)

    # NOTE: Fails when we pass RDF as string directly
    # response = requests.post(url, headers=headers, data=graph_data)
    # Check response status and print result
    if not response.ok:
        logging.warning(f"Failed to upload data: {response.status_code}, {response.text}")
    return response.ok


def delete_existing_triples(graph_uri: str | URIRef, subject="?s", predicate="?p"):
    """Function to delete existing triples in a cohort's graph"""
    query_endpoint = SPARQLWrapper(settings.update_endpoint)
    query_endpoint.setMethod("POST")
    query_endpoint.setRequestMethod("urlencoded")
    query_endpoint.setTimeout(300)  # 5 minutes timeout
    
    try:
        # Count triples before deletion (for logging)
        count_query = f"""
            SELECT (COUNT(*) as ?count)
            WHERE {{
                GRAPH <{graph_uri!s}> {{ {subject} {predicate} ?o . }}
            }}
        """
        count_endpoint = SPARQLWrapper(settings.query_endpoint)
        count_endpoint.setReturnFormat("json")
        count_endpoint.setTimeout(300)  # 5 minutes timeout
        count_endpoint.setQuery(count_query)
        count_results = count_endpoint.query().convert()
        triples_before = count_results["results"]["bindings"][0]["count"]["value"]
        
        # Execute the delete
        delete_query = f"""
            PREFIX icare: <https://w3id.org/icare4cvd/>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            DELETE WHERE {{
                GRAPH <{graph_uri!s}> {{ {subject} {predicate} ?o . }}
            }}
        """
        query_endpoint.setQuery(delete_query)
        query_endpoint.query()
        
        # Count triples after deletion (for verification)
        count_endpoint.setQuery(count_query)
        count_results = count_endpoint.query().convert()
        triples_after = count_results["results"]["bindings"][0]["count"]["value"]
        
        logging.info(f"Deleted {int(triples_before) - int(triples_after)} triples from graph {graph_uri}")
        
        return True
    except Exception as e:
        logging.error(f"Error deleting triples: {e}")
        return False

def get_cohort_uri(cohort_id: str) -> URIRef:
    return ICARE[f"cohort/{cohort_id.replace(' ', '_')}"]


# The named graph holding every study's metadata (cohorts_metadata_file_to_graph
# writes it; kg_queries, cohort_cache and CohortVarLinker read it).
STUDIES_METADATA_GRAPH = URIRef(CMEO_KG + "graph/studies_metadata")


def get_cohort_graph_uri(cohort_id: str) -> URIRef:
    """Get the graph URI for a cohort in CMEO namespace (matches query expectations)"""
    return URIRef(CMEO_KG + f"graph/{cohort_id}")


def get_cohort_mapping_uri(cohort_id: str) -> URIRef:
    return ICARE[f"cohort/{cohort_id.replace(' ', '_')}/mappings"]


def get_var_uri(cohort_id: str | URIRef, var_id: str) -> URIRef:
    # Strip and validate inputs to prevent Invalid IRI errors
    cohort_id_clean = str(cohort_id).strip().replace(' ', '_')
    var_id_clean = str(var_id).strip().replace(' ', '_')
    if not var_id_clean:
        raise ValueError(f"Variable ID cannot be empty or whitespace-only for cohort {cohort_id}")
    return ICARE[f"cohort/{cohort_id_clean}/{var_id_clean}"]


def get_category_uri(var_uri: str | URIRef, category_id: str) -> URIRef:
    return URIRef(f"{var_uri!s}/category/{category_id}")


def get_latest_datadictionary(cohort_folder_path: str) -> str | None:
    """
    Get the latest datadictionary file from a cohort folder.
    
    Args:
        cohort_folder_path: Path to the cohort folder
        
    Returns:
        Path to the latest datadictionary file or None if no datadictionary file is found
    """
    if not os.path.isdir(cohort_folder_path):
        return None
        
    # Select most recent CSV file with 'datadictionary' in the name
    csv_candidates = [
        f for f in glob.glob(os.path.join(cohort_folder_path, "*.csv"))
        if ("datadictionary" in os.path.basename(f).lower()
        and "noheader" not in os.path.basename(f).lower())
    ]
    
    if not csv_candidates:
        return None
        
    # Pick the most recently modified file
    return max(csv_candidates, key=os.path.getmtime)


def build_variables_graph(g: Dataset, dict_path: str, cohort_id: str, cohort_graph_uri: URIRef) -> int:
    """Add a dictionary's variables to `g` under `cohort_graph_uri`, in the shape
    CohortVarLinker's mapping queries expect. Returns the number of triples added.

    Delegates to CohortVarLinker's own builder (process_variables_metadata_file)
    so the triplestore holds exactly what the mapping was written against:
    data_element -> skos:closeMatch -> code set -> cmeo:omop_id, statistical
    type, unit/visit/category concepts, EDA statistics when the cohort has a DCR
    output. The explorer itself reads variables from the CSV cache, not from the
    triplestore, so nothing else depends on the shape.

    The builder writes its quads under its own lower-cased graph IRI; they are
    re-homed into the cohort's graph so there is one graph per cohort. Revisit
    this function when CohortVarLinker changes its builder.

    Since the vocabulary rewrite (merge de89cca) the builder writes ontology
    IRIs (term_iri); graphs written before it use other IRIs and have to be
    rebuilt, all of them, with the admin graph rebuild (mapping_maintenance).
    The explorer's variables query (kg_queries.variables_metadata_query) reads
    this builder's shape.
    """
    from CohortVarLinker.src.variables_kg import process_variables_metadata_file

    graphs_dir = os.path.join(settings.data_folder, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)
    eda_candidates = glob.glob(os.path.join(settings.data_folder, f"dcr_output_{cohort_id}", "eda*.json"))
    result = process_variables_metadata_file(
        dict_path,
        cohort_name=cohort_id,
        eda_file_path=max(eda_candidates, key=os.path.getmtime) if eda_candidates else None,
        study_metadata_graph_file_path=os.path.join(graphs_dir, "studies_metadata.trig"),
    )
    # The builder returns the exception object, rather than raising, on some malformed rows.
    if not isinstance(result, tuple):
        raise RuntimeError(f"CohortVarLinker variables builder failed for {cohort_id}: {result!r}")
    built, _ = result
    if built is None:
        raise RuntimeError(f"CohortVarLinker variables builder produced no graph for {cohort_id} (empty dictionary?)")
    n = 0
    for s, p, o, _ in built.quads():
        g.add((s, p, o, cohort_graph_uri))
        n += 1
    return n


PREVIOUS_VERSIONS_FOLDER = "previous_versions_metadata"


def current_datadictionary(cohort_folder_path: str) -> str | None:
    """The dictionary a cohort folder is considered to hold right now: the
    newest plain *_datadictionary.csv (the name uploads write and the DCR code
    looks for), else the newest dictionary of any name."""
    plain = [
        f for f in glob.glob(os.path.join(cohort_folder_path, "*_datadictionary.csv"))
        if "noheader" not in os.path.basename(f).lower()
    ]
    if plain:
        return max(plain, key=os.path.getmtime)
    return get_latest_datadictionary(cohort_folder_path)


def archive_previous_dictionaries(cohort_folder_path: str, dry_run: bool = False) -> dict:
    """Move every data dictionary except the current one (and its _noHeader
    twin) into <cohort>/previous_versions_metadata/.

    Old versions used to pile up next to the live file; several places pick
    "the newest dictionary", and CohortVarLinker's vector indexing takes the
    first CSV it finds, so keeping only one per folder removes that ambiguity.
    Returns {"kept": current file name, "moved": [file names]}.
    """
    current = current_datadictionary(cohort_folder_path)
    if not current:
        return {"kept": None, "moved": []}
    keep = {os.path.basename(current),
            f"{os.path.splitext(os.path.basename(current))[0]}_noHeader.csv"}
    archive_dir = os.path.join(cohort_folder_path, PREVIOUS_VERSIONS_FOLDER)
    moved = []
    for path in glob.glob(os.path.join(cohort_folder_path, "*.csv")):
        name = os.path.basename(path)
        if name in keep or "datadictionary" not in name.lower():
            continue
        moved.append(name)
        if dry_run:
            continue
        os.makedirs(archive_dir, exist_ok=True)
        target = os.path.join(archive_dir, name)
        if os.path.exists(target):  # same name archived before: keep both
            stem, ext = os.path.splitext(name)
            target = os.path.join(archive_dir, f"{stem}_{int(os.path.getmtime(path))}{ext}")
        shutil.move(path, target)
    if moved and not dry_run:
        logging.info(f"Archived {len(moved)} previous dictionary file(s) in {archive_dir}")
    return {"kept": os.path.basename(current), "moved": moved}


# TODO
@router.post(
    "/insert-triples",
    name="Insert triples about a cohort variable in the triplestore",
    response_description="Upload result",
)
def insert_triples(
    cohort_id: str = Form(...),
    var_id: str = Form(...),
    predicate: str = Form(...),
    value: str = Form(...),
    label: str | None = Form(None),
    category_id: str | None = Form(None),
    user: Any = Depends(get_current_user),
) -> None:
    """Insert triples about mappings for cohorts variables or variables categories into the triplestore"""
    # Use cache instead of SPARQL query for better performance
    from src.cohort_cache import get_cohorts_from_cache
    cohorts = get_cohorts_from_cache(user["email"])
    cohort_info = cohorts.get(cohort_id)
    if not cohort_info:
        raise HTTPException(
            status_code=403,
            detail=f"Cohort ID {cohort_id} does not exists",
        )
    if not cohort_info.can_edit:
        raise HTTPException(
            status_code=403,
            detail=f"User {user['email']} cannot edit cohort {cohort_id}",
        )
    graph_uri = get_cohort_mapping_uri(cohort_id)
    subject_uri = get_var_uri(cohort_id, var_id)
    if category_id:
        subject_uri = get_category_uri(subject_uri, category_id)
        # TODO: handle when a category is provided (we add triple to the category instead of the variable)
    delete_existing_triples(graph_uri, f"<{subject_uri!s}>", predicate)
    label_part = ""
    object_uri = f"<{curie_converter.expand(value)}>"
    if label:
        delete_existing_triples(graph_uri, f"{object_uri}", "rdfs:label")
        label_part = f'{object_uri} rdfs:label "{label}" .'
    # TODO: some namespaces like Gender are not in the bioregistry
    query = f"""
    PREFIX icare: <https://w3id.org/icare4cvd/>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    INSERT DATA {{
        GRAPH <{graph_uri!s}> {{ <{subject_uri!s}> {predicate} {object_uri} . {label_part} }}
    }}
    """
    # print(query)
    query_endpoint = SPARQLWrapper(f"{settings.sparql_endpoint}/update")
    query_endpoint.setMethod("POST")
    query_endpoint.setRequestMethod("urlencoded")
    query_endpoint.setTimeout(300)  # 5 minutes timeout
    query_endpoint.setQuery(query)
    query_endpoint.query()


def parse_categorical_string(s: str) -> list[dict[str, str]]:
    """Categorical string format: "value1=label1, value2=label2" or "value1=label1 | value2=label2"""
    # Split the string into items
    split_char = "," if "|" not in s else "|"
    items = s.split(split_char)
    result = []
    for item in items:
        if item:
            try:
                key, value = map(str.strip, item.split("="))
            except Exception:
                key, value = item.strip(), item.strip()
            result.append({"value": key, "label": value})
    if s and len(result) < 1:
        raise HTTPException(
            status_code=422,
            detail="Error parsing categorical string",
        )
    return result

# Column name mappings for non-trivial normalizations only
# (e.g., removing spaces, joining words). After applying these mappings,
# all column names are uppercased.
cols_normalized = {
    # Core fields - space removal / word joining
    "variable name": "VARIABLENAME",
    "variable label": "VARIABLELABEL",
    "var type": "VARTYPE",
}


def normalize_column_name(col: str) -> str:
    """Normalize a column name: apply explicit mappings first, then uppercase.
    
    Args:
        col: Original column name
        
    Returns:
        Normalized column name (uppercase)
    """
    col_clean = col.strip()
    col_lower = col_clean.lower()
    # First check if there's an explicit mapping
    if col_lower in cols_normalized:
        return cols_normalized[col_lower]
    # Otherwise just uppercase
    return col_clean.upper()

ACCEPTED_DATATYPES = ["STR", "FLOAT", "INT", "DATETIME"]

_CAT_INT   = re.compile(r"^\s*-?\d+\s*$")
_CAT_FLOAT = re.compile(r"^\s*-?(?:\d+(?:\.\d+)?|\.\d+)\s*$")
_CAT_PAIR  = re.compile(r"\s*=\s*")
_CAT_QUOTES = "'\u2018\u2019\"\u201C\u201D"

def _cat_strip(s: str) -> str:
    return s.strip(_CAT_QUOTES + " ").strip()

def _cat_is_numeric(s: str) -> bool:
    ss = _cat_strip(s)
    return bool(_CAT_INT.match(ss) or _CAT_FLOAT.match(ss))

def _cat_is_datetime(s: str) -> bool:
    try:
        return pd.to_datetime(_cat_strip(s), errors="raise") is not None
    except Exception:
        return False

def _check_misordered_categories(categorical_raw: str, vartype: str) -> list[str]:
    """Return categorical entries where value and label appear swapped for the declared vartype.

    Convention: left of '=' is the data value (must match vartype); right is the human label.
      INT/FLOAT  → expects  number=text   e.g. '1=Yes'   flags 'Yes=1'
      STR        → expects  text=...      e.g. 'Yes=1'   flags '1=Yes'
      DATETIME   → expects  datetime=text              flags 'text=datetime'
    """
    if not isinstance(categorical_raw, str) or not categorical_raw.strip():
        return []
    dt = (vartype or "STR").upper()
    issues = []
    for raw in categorical_raw.split("|"):
        item = raw.strip()
        if not item:
            continue
        parts = _CAT_PAIR.split(item, maxsplit=1)
        if len(parts) != 2:
            continue
        left, right = parts[0], parts[1]
        if dt == "STR":
            if _cat_is_numeric(left) and not _cat_is_numeric(right):
                issues.append(item)
        elif dt in ("INT", "FLOAT"):
            if not _cat_is_numeric(left) and _cat_is_numeric(right):
                issues.append(item)
        elif dt == "DATETIME":
            if not _cat_is_datetime(left) and _cat_is_datetime(right):
                issues.append(item)
    return issues

# Tags that prefix the explanation of the two malformed-category classes, so they can be
# picked out at a glance in the metadata syntax issues report and grepped for in its text form.
_TAG_REPEATED_CODE = "[repeated category code]"
_TAG_EMPTY_LABEL = "[empty category label]"

# The tagged classes, as report key → (tag, label for the text report).
_TAGGED_ERROR_CLASSES: dict[str, tuple[str, str]] = {
    "repeated_category_codes": (_TAG_REPEATED_CODE, "Repeated category codes"),
    "empty_category_labels": (_TAG_EMPTY_LABEL, "Empty category labels"),
}

def _count_tagged_errors(errors: list[str]) -> dict[str, int]:
    """How many of these error messages belong to each tagged class."""
    return {
        key: sum(1 for e in errors if tag in e)
        for key, (tag, _label) in _TAGGED_ERROR_CLASSES.items()
    }

def _category_code_key(code: str) -> str:
    """The identity of a category code, for deciding whether two entries declare the same value.

    Codes that parse as numbers are compared numerically, so '1', '01' and '1.0' are one code.
    Everything else is compared as the literal string, after quotes and whitespace are removed,
    so a difference in case is left alone rather than guessed at.
    """
    stripped = _cat_strip(code)
    unsigned = stripped[1:].strip() if stripped.startswith("+") and len(stripped) > 1 else stripped
    if _CAT_INT.match(unsigned) or _CAT_FLOAT.match(unsigned):
        try:
            return repr(float(unsigned))
        except ValueError:
            pass
    return stripped

def _check_repeated_category_codes(categorical_raw: str) -> list[tuple[str, list[str]]]:
    """Return (code, entries) for every category code declared more than once in one cell.

    A repeated code makes the dictionary ambiguous about what the value in the data means,
    and the mapping package keeps only one of the labels, silently.
    """
    if not isinstance(categorical_raw, str) or not categorical_raw.strip():
        return []
    seen: dict[str, list[str]] = {}
    order: list[str] = []
    for raw in categorical_raw.split("|"):
        item = raw.strip()
        if not item:
            continue
        parts = _CAT_PAIR.split(item, maxsplit=1)
        if len(parts) != 2:
            continue  # a missing '=' is reported by its own check
        key = _category_code_key(parts[0])
        if not key:
            continue  # an empty code is reported by the vartype check
        if key not in seen:
            seen[key] = []
            order.append(key)
        seen[key].append(item)
    return [(_cat_strip(_CAT_PAIR.split(seen[k][0], maxsplit=1)[0]), seen[k]) for k in order if len(seen[k]) > 1]

def _check_empty_category_labels(categorical_raw: str) -> list[str]:
    """Return categorical entries that have a code but nothing on the right of '='.

    The label is what the explorer and the DCR previews show for the value, so an entry
    like '2=' leaves that category unnamed everywhere it appears.
    """
    if not isinstance(categorical_raw, str) or not categorical_raw.strip():
        return []
    issues = []
    for raw in categorical_raw.split("|"):
        item = raw.strip()
        if not item:
            continue
        parts = _CAT_PAIR.split(item, maxsplit=1)
        if len(parts) != 2:
            continue  # a missing '=' is reported by its own check
        if _cat_strip(parts[0]) and not _cat_strip(parts[1]):
            issues.append(item)
    return issues

def _check_category_codes_against_vartype(categorical_raw: str, vartype: str) -> list[tuple[str, str]]:
    """Return (entry, reason) for categorical entries whose code contradicts the declared vartype.

    The code is the left side of '='. It is the value that actually appears in the data,
    so for an INT variable it has to be an integer, for a FLOAT variable a number, and for
    a DATETIME variable a date. This is the general form of the swapped-pair check: it fires
    whether or not the label happens to look like the declared type, so 'abc=Yes' on an INT
    variable is caught even though nothing is swapped.

    An integral float such as '1.0' is accepted for an INT variable, since the intent is
    unambiguous and rejecting it would block uploads over a spelling difference. A STR
    variable is not checked here, because every code is a valid string; a numeric code on a
    STR variable is left to _check_misordered_categories.
    """
    if not isinstance(categorical_raw, str) or not categorical_raw.strip():
        return []
    dt = (vartype or "").upper()
    if dt not in ("INT", "FLOAT", "DATETIME"):
        return []
    issues: list[tuple[str, str]] = []
    for raw in categorical_raw.split("|"):
        item = raw.strip()
        if not item:
            continue
        parts = _CAT_PAIR.split(item, maxsplit=1)
        if len(parts) != 2:
            continue  # a missing '=' is reported by its own check
        code = _cat_strip(parts[0])
        if not code:
            issues.append((item, "the code on the left of '=' is empty"))
            continue
        # An explicit plus sign is a legal way to write a positive code, as in a
        # '-2=much worse|+2=much better' scale, so it does not make the code non-numeric.
        unsigned = code[1:].strip() if code.startswith("+") and len(code) > 1 else code
        if dt == "INT":
            if _CAT_INT.match(unsigned):
                continue
            if _CAT_FLOAT.match(unsigned) and float(unsigned).is_integer():
                continue
            issues.append((item, f"the code '{code}' is not an integer"))
        elif dt == "FLOAT":
            if not _cat_is_numeric(unsigned):
                issues.append((item, f"the code '{code}' is not a number"))
        elif dt == "DATETIME":
            if not _cat_is_datetime(code):
                issues.append((item, f"the code '{code}' is not a date or datetime"))
    return issues

def normalize_csv_header(file_content: str) -> str:
    """Normalize CSV header column names using the cols_normalized mapping.
    
    Args:
        file_content: Raw CSV file content as string
        
    Returns:
        CSV content with normalized header line
    """
    lines = file_content.splitlines()
    
    if not lines:
        return file_content
    
    # Normalize column names in header (first line)
    header_columns = lines[0].split(',')
    normalized_columns = [normalize_column_name(col) for col in header_columns]
    
    # Replace header with normalized version
    lines[0] = ','.join(normalized_columns)
    
    return '\n'.join(lines)

def normalize_omop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OMOP ID column values from float strings to int strings.
    
    Pandas reads integer columns with empty cells as float64, so e.g. 9529 becomes
    '9529.0'. This function converts those back to clean integer strings.
    """
    for col in df.columns:
        if "OMOP ID" in col.upper():
            def _to_int_str(x):
                s = str(x).strip()
                if not s:
                    return s
                try:
                    f = float(s)
                    if f == int(f):
                        return str(int(f))
                except ValueError:
                    pass
                return s
            df[col] = df[col].apply(_to_int_str)
    return df


# ---------------------------------------------------------------------------
# Declared range and missing codes: S1 (MIN and MAX), S6 and S7 of the data
# quality specification
# ---------------------------------------------------------------------------

def _range_number(text: str) -> Optional[float]:
    try:
        value = float(str(text).strip().strip("'\"").replace(",", "."))
    except ValueError:
        return None
    return value if value == value and abs(value) != float("inf") else None


def _range_date(text: str) -> Optional[datetime]:
    """A date or a bare year (pandas may have read it as 1970.0). Python's
    datetime rather than pandas', which stops at 2262 and would call a year of
    9999 no date at all."""
    from dateutil import parser as date_parser
    text = str(text).strip()
    year = re.fullmatch(r"(\d{4})(?:\.0+)?", text)
    if year:
        return datetime(int(year.group(1)), 1, 1) if int(year.group(1)) >= 1 else None
    try:
        return date_parser.parse(text, default=datetime(2000, 1, 1))
    except (ValueError, OverflowError, TypeError):
        return None


def _range_fmt(value: float) -> str:
    return str(int(value)) if value == int(value) else f"{value:g}"


def _cannot_be_negative(units: str) -> Optional[str]:
    """What a unit measures when that quantity has no negative values (a mass,
    an amount of substance, a length, area or volume, or a concentration of
    these), else None. Time, temperature, fractions and unitless scores can go
    below zero, so they are not judged."""
    if not units:
        return None
    from CohortVarLinker.src.units import parse_unit
    parsed = parse_unit(units)
    if parsed is None:
        return None
    dims = dict(parsed[1])
    if dims.get("[mass]", 0) > 0 and set(dims) <= {"[mass]", "[length]"}:
        return "a mass or mass concentration"
    if dims.get("[substance]", 0) > 0 and set(dims) <= {"[substance]", "[length]", "[time]"}:
        return "an amount or concentration of substance"
    if dims and set(dims) == {"[length]"}:
        return "a length, area, volume or count per volume"
    return None


def _check_declared_range_and_missing(row: pd.Series, columns: Any, vartype: str) -> list[str]:
    """Problems with a row's MIN, MAX and MISSING, without the row prefix:

    - S1: MIN or MAX that is not a number for INT or FLOAT, or not a date or
      year for DATETIME.
    - S6: MIN above MAX. (A negative MIN for a quantity that cannot be
      negative is a dashboard warning, not an upload error.)
    - S7: a declared missing code that is also a category code, so a value
      in the data cannot be told apart. (A missing code inside MIN to MAX is
      not reported: dropped on request.)
    """
    def cell(col: str) -> str:
        if col not in columns:
            return ""
        value = row.get(col, "")
        value = "" if value is None or (isinstance(value, float) and value != value) else str(value).strip()
        return "" if value.lower() in ("na", "nan", "none") else value

    out: list[str] = []
    # A year pandas read as a number comes back as 1970.0; show it as written.
    raw_min, raw_max = (re.sub(r"^(\d+)\.0+$", r"\1", cell(c)) for c in ("MIN", "MAX"))
    low = high = d_low = d_high = None
    if vartype in ("INT", "FLOAT"):
        low = _range_number(raw_min) if raw_min else None
        high = _range_number(raw_max) if raw_max else None
        for label, raw, value in (("MIN", raw_min, low), ("MAX", raw_max, high)):
            if raw and value is None:
                out.append(f"{label} '{raw}' is not a number, but VARTYPE is {vartype}.")
        if low is not None and high is not None and low > high:
            out.append(f"MIN {_range_fmt(low)} is above MAX {_range_fmt(high)}.")
        # A negative MIN for a quantity that cannot be negative is reported on
        # the Data Quality Dashboard only (dq_extended, still S6):
        # the framework's S6 compares with a per-concept hard-limit table, which
        # the unit-based lower limit only stands in for, so it does not block.
    elif vartype == "DATETIME":
        # A bare number shorter than a year (a month or day count typed
        # DATETIME) is no date to compare: a parser reads 1 as a day and 99 as
        # 1999. Such bounds are left unjudged.
        if not any(re.fullmatch(r"\d{1,3}(?:\.0+)?", r) for r in (raw_min, raw_max) if r):
            d_low = _range_date(raw_min) if raw_min else None
            d_high = _range_date(raw_max) if raw_max else None
            for label, raw, value in (("MIN", raw_min, d_low), ("MAX", raw_max, d_high)):
                if raw and value is None:
                    out.append(f"{label} '{raw}' is not a date, but VARTYPE is DATETIME.")
            if d_low is not None and d_high is not None and d_low > d_high:
                out.append(f"MIN {raw_min} is after MAX {raw_max}.")

    missing = [c.strip() for c in cell("MISSING").split("|") if c.strip()]
    if not missing:
        return out
    categories: dict[str, str] = {}
    for entry in cell("CATEGORICAL").split("|"):
        parts = _CAT_PAIR.split(entry.strip(), maxsplit=1)
        if len(parts) == 2 and _cat_strip(parts[0]):
            categories.setdefault(_category_code_key(parts[0]), entry.strip())
    for code in missing:
        entry = categories.get(_category_code_key(code))
        if entry:
            out.append(f"Missing code '{code}' is also the category '{entry}': a {code} in the data cannot be "
                       f"told apart as missing or as that category.")
    return out


def validate_metadata_dataframe(df: pd.DataFrame, cohort_id: str) -> list[str]:
    """Validate a metadata dictionary DataFrame and return a list of error messages.
    
    This function contains all validation logic and can be used during upload or report generation.
    
    Args:
        df: DataFrame with normalized column names
        cohort_id: Cohort identifier for error messages
        
    Returns:
        List of error message strings
    """
    # Normalize OMOP ID columns from float strings to int strings before any checks
    df = normalize_omop_id_columns(df)
    
    errors = []
    
    # Check for duplicate variables
    duplicate_variables = df[df.duplicated(subset=["VARIABLENAME"], keep=False)]
    if not duplicate_variables.empty:
        errors.append(f"Duplicate VARIABLENAME found: {', '.join(duplicate_variables['VARIABLENAME'].unique())}")
    
    # The OMOP ID column name after normalization
    var_omop_id_col = "VARIABLE OMOP ID"
    
    # Row-level validation
    for i, row in df.iterrows():
        var_name_for_error = row.get("VARIABLENAME", f"UNKNOWN_VAR_ROW_{i+2}")
        
        # Check if required values are present in rows
        req_fields = ["VARIABLENAME", "VARIABLELABEL", "VARTYPE", "DOMAIN", var_omop_id_col]
        for rf in req_fields:
            if not str(row.get(rf, "")).strip():
                errors.append(f"Row {i+2} (Variable: '{var_name_for_error}') is missing value for the required field: '{rf}'.")
        
        # Validate VARTYPE
        if row.get("VARTYPE") and str(row["VARTYPE"]).upper() not in ACCEPTED_DATATYPES:
            errors.append(
                f"Row {i+2} (Variable: '{var_name_for_error}') has an invalid data type: '{row['VARTYPE']}'. Accepted types: {', '.join(ACCEPTED_DATATYPES)}."
            )
        
        # Validate DOMAIN
        acc_domains = ["condition_occurrence", "visit_occurrence", "procedure_occurrence", "measurement", "drug_exposure", "device_exposure", "person", "observation", "observation_period", "death", "specimen", "condition_era"]
        if row.get('DOMAIN') and str(row['DOMAIN']).strip().lower() not in acc_domains:
            errors.append(
                f'Row {i+2} (Variable: "{var_name_for_error}") has an invalid domain: "{row["DOMAIN"]}". Accepted domains: {", ".join(acc_domains)}.'
            )
        
        # Variable Concept Code Validation
        if "VARIABLE CONCEPT CODE" in df.columns:
            var_concept_code_str = str(row.get("VARIABLE CONCEPT CODE", "")).strip()
            if var_concept_code_str and var_concept_code_str.lower() != "na":
                # Check for multiple codes separated by "|"
                if "|" in var_concept_code_str:
                    errors.append(
                        f"Row {i+2} (Variable: '{var_name_for_error}'): Multiple concept codes are not allowed in VARIABLE CONCEPT CODE. Found: '{var_concept_code_str}'. Please provide only one concept code."
                    )
                else:
                    # Validate the prefix (normalize to lowercase)
                    try:
                        normalized_code = var_concept_code_str.lower()
                        expanded_uri = curie_converter.expand(normalized_code)
                        if not expanded_uri:
                            errors.append(
                                f"Row {i+2} (Variable: '{var_name_for_error}'): The variable concept code '{var_concept_code_str}' is not valid or its prefix is not recognized. Valid prefixes (in lowercase): {', '.join(sorted(curie_converter.get_prefixes(), key=str.lower))}."
                            )
                    except Exception as curie_exc:
                        error_msg = str(curie_exc)
                        # Check if it's a missing delimiter error
                        if "missing a delimiter" in error_msg.lower():
                            if ":" not in var_concept_code_str:
                                errors.append(
                                    f"Row {i+2} (Variable: '{var_name_for_error}'): The variable concept code '{var_concept_code_str}' is missing a colon (:) separator. Expected format: 'prefix:code' (e.g., 'snomed:12345')."
                                )
                            else:
                                errors.append(
                                    f"Row {i+2} (Variable: '{var_name_for_error}'): The variable concept code '{var_concept_code_str}' is missing a valid prefix before the colon. Expected format: 'prefix:code' (e.g., 'snomed:12345')."
                                )
                        else:
                            errors.append(
                                f"Row {i+2} (Variable: '{var_name_for_error}'): Error expanding CURIE '{var_concept_code_str}': {curie_exc}."
                            )
        
        # Variable OMOP ID - must have exactly one value (no '|')
        if var_omop_id_col in df.columns:
            var_omop_id_str = str(row.get(var_omop_id_col, "")).strip()
            if var_omop_id_str and var_omop_id_str.lower() != "na":
                if "|" in var_omop_id_str:
                    errors.append(
                        f"Row {i+2} (Variable: '{var_name_for_error}'): Multiple OMOP IDs are not allowed in {var_omop_id_col}. Found: '{var_omop_id_str}'. Please provide only one OMOP ID."
                    )
        
        # All OMOP ID columns must contain integer values
        omop_id_cols = [c for c in df.columns if "OMOP ID" in c.upper()]
        for omop_col in omop_id_cols:
            omop_val_str = str(row.get(omop_col, "")).strip()
            if omop_val_str:
                for part in omop_val_str.split("|"):
                    part = part.strip()
                    if part:
                        try:
                            int(part)
                        except ValueError:
                            errors.append(
                                f"Row {i+2} (Variable: '{var_name_for_error}'): Value '{part}' in column '{omop_col}' must be an integer."
                            )
        
        # Additional Context Concept Name requires Variable Concept Name
        if "ADDITIONAL CONTEXT CONCEPT NAME" in df.columns and "VARIABLE CONCEPT NAME" in df.columns:
            additional_context_str = str(row.get("ADDITIONAL CONTEXT CONCEPT NAME", "")).strip()
            var_concept_name_str = str(row.get("VARIABLE CONCEPT NAME", "")).strip()
            if additional_context_str and additional_context_str.lower() != "na":
                if not var_concept_name_str or var_concept_name_str.lower() == "na":
                    errors.append(
                        f"Row {i+2} (Variable: '{var_name_for_error}'): ADDITIONAL CONTEXT CONCEPT NAME is provided ('{additional_context_str}'), but VARIABLE CONCEPT NAME is missing."
                    )
        
        # Additional Context - count matching for names, codes, and OMOP IDs
        # All three fields must have matching counts when provided
        additional_names = str(row.get("ADDITIONAL CONTEXT CONCEPT NAME", "")).strip() if "ADDITIONAL CONTEXT CONCEPT NAME" in df.columns else ""
        additional_codes = str(row.get("ADDITIONAL CONTEXT CONCEPT CODE", "")).strip() if "ADDITIONAL CONTEXT CONCEPT CODE" in df.columns else ""
        additional_omop_ids = str(row.get("ADDITIONAL CONTEXT OMOP ID", "")).strip() if "ADDITIONAL CONTEXT OMOP ID" in df.columns else ""
        
        # Count non-empty values in each field
        names_count = len([n for n in additional_names.split("|") if n.strip()]) if additional_names and additional_names.lower() != "na" else 0
        codes_count = len([c for c in additional_codes.split("|") if c.strip()]) if additional_codes and additional_codes.lower() != "na" else 0
        omop_ids_count = len([o for o in additional_omop_ids.split("|") if o.strip()]) if additional_omop_ids and additional_omop_ids.lower() != "na" else 0
        
        # Check if any of the fields are provided
        if names_count > 0 or codes_count > 0 or omop_ids_count > 0:
            # All three counts must be equal (absent fields count as 0, causing a mismatch)
            if not (names_count == codes_count == omop_ids_count):
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): The number of ADDITIONAL CONTEXT CONCEPT NAMEs ({names_count}), CODEs ({codes_count}), and OMOP IDs ({omop_ids_count}) must all match."
                )
        
        # Unit concepts validation
        units_value = str(row.get("UNITS", "")).strip() if "UNITS" in df.columns else ""
        
        # Check if any unit concept fields are provided
        unit_code_str = str(row.get("UNIT CONCEPT CODE", "")).strip() if "UNIT CONCEPT CODE" in df.columns else ""
        unit_omop_id_str = str(row.get("UNIT OMOP ID", "")).strip() if "UNIT OMOP ID" in df.columns else ""
        unit_name_str = str(row.get("UNIT CONCEPT NAME", "")).strip() if "UNIT CONCEPT NAME" in df.columns else ""
        
        has_unit_code = unit_code_str and unit_code_str.lower() != "na"
        has_unit_omop_id = unit_omop_id_str and unit_omop_id_str.lower() != "na"
        has_unit_name = unit_name_str and unit_name_str.lower() != "na"
        
        # Unit Concept Code - single value only (no '|')
        if has_unit_code and "|" in unit_code_str:
            errors.append(
                f"Row {i+2} (Variable: '{var_name_for_error}'): Multiple concept codes are not allowed in UNIT CONCEPT CODE. Found: '{unit_code_str}'. Please provide only one concept code."
            )
        
        # Unit OMOP ID - single value only (no '|')
        if has_unit_omop_id and "|" in unit_omop_id_str:
            errors.append(
                f"Row {i+2} (Variable: '{var_name_for_error}'): Multiple OMOP IDs are not allowed in UNIT OMOP ID. Found: '{unit_omop_id_str}'. Please provide only one OMOP ID."
            )
        
        # Check if any unit concept is provided but UNITS field is empty (only if UNITS column exists)
        if (has_unit_code or has_unit_omop_id or has_unit_name):
            if "UNITS" in df.columns and (not units_value or units_value.lower() == "na"):
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): Unit concept fields are provided, but UNITS field is empty."
                )
        
        # Visit concepts validation
        visits_value = str(row.get("VISITS", "")).strip() if "VISITS" in df.columns else ""
        
        # Check if any visit concept fields are provided
        visit_code_str = str(row.get("VISIT CONCEPT CODE", "")).strip() if "VISIT CONCEPT CODE" in df.columns else ""
        visit_omop_id_str = str(row.get("VISIT OMOP ID", "")).strip() if "VISIT OMOP ID" in df.columns else ""
        visit_name_str = str(row.get("VISIT CONCEPT NAME", "")).strip() if "VISIT CONCEPT NAME" in df.columns else ""
        
        has_visit_code = visit_code_str and visit_code_str.lower() != "na"
        has_visit_omop_id = visit_omop_id_str and visit_omop_id_str.lower() != "na"
        has_visit_name = visit_name_str and visit_name_str.lower() != "na"
        
        # Visit Concept Code - single value only (no '|')
        if has_visit_code and "|" in visit_code_str:
            errors.append(
                f"Row {i+2} (Variable: '{var_name_for_error}'): Multiple concept codes are not allowed in VISIT CONCEPT CODE. Found: '{visit_code_str}'. Please provide only one concept code."
            )
        
        # Visit OMOP ID - single value only (no '|')
        if has_visit_omop_id and "|" in visit_omop_id_str:
            errors.append(
                f"Row {i+2} (Variable: '{var_name_for_error}'): Multiple OMOP IDs are not allowed in VISIT OMOP ID. Found: '{visit_omop_id_str}'. Please provide only one OMOP ID."
            )
        
        # Check if any visit concept is provided but VISITS field is empty (only if VISITS column exists)
        if (has_visit_code or has_visit_omop_id or has_visit_name):
            if "VISITS" in df.columns and (not visits_value or visits_value.lower() == "na"):
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): Visit concept fields are provided, but VISITS field is empty."
                )
        
        # Comma-separated categories: parse_categorical_string accepts "0=no, 1=yes",
        # but CohortVarLinker splits CATEGORICAL on '|' only, sees one category, and
        # then silently drops every category concept of the variable. Require '|'.
        raw_categorical = str(row.get("CATEGORICAL", "")).strip() if "CATEGORICAL" in df.columns else ""
        if raw_categorical and "|" not in raw_categorical and raw_categorical.count("=") > 1:
            errors.append(
                f"Row {i+2} (Variable: '{var_name_for_error}'): CATEGORICAL lists several categories without the '|' separator: '{raw_categorical}'. Separate categories with '|' (e.g. '0=no | 1=yes')."
            )

        # Category Concept Validation
        current_categories = row.get("categories")
        
        # Check if any categorical concept field is provided (can have multiple pipe-separated values)
        categories_names_str = str(row.get("CATEGORICAL VALUE CONCEPT NAME", "")).strip() if "CATEGORICAL VALUE CONCEPT NAME" in df.columns else ""
        categories_codes_str = str(row.get("CATEGORICAL VALUE CONCEPT CODE", "")).strip() if "CATEGORICAL VALUE CONCEPT CODE" in df.columns else ""
        categories_omop_ids_str = str(row.get("CATEGORICAL VALUE OMOP ID", "")).strip() if "CATEGORICAL VALUE OMOP ID" in df.columns else ""
        
        has_cat_name = categories_names_str and categories_names_str.lower() != "na"
        has_cat_code = categories_codes_str and categories_codes_str.lower() != "na"
        has_cat_omop_id = categories_omop_ids_str and categories_omop_ids_str.lower() != "na"
        
        # Check if any categorical concept is provided but CATEGORICAL field is empty or invalid
        # Note: Unlike UNITS/VISITS, categorical allows multiple values, so we need to ensure
        # the CATEGORICAL column exists and is properly parsed when concept fields are provided
        if (has_cat_name or has_cat_code or has_cat_omop_id):
            if "CATEGORICAL" in df.columns and (not current_categories or not isinstance(current_categories, list)):
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): Categorical concept fields are provided, but CATEGORICAL field is empty or invalid."
                )
        
        if isinstance(current_categories, list) and current_categories:
            # Get all three categorical concept fields
            categories_names_str = str(row.get("CATEGORICAL VALUE CONCEPT NAME", "")).strip() if "CATEGORICAL VALUE CONCEPT NAME" in df.columns else ""
            categories_codes_str = str(row.get("CATEGORICAL VALUE CONCEPT CODE", "")).strip() if "CATEGORICAL VALUE CONCEPT CODE" in df.columns else ""
            categories_omop_ids_str = str(row.get("CATEGORICAL VALUE OMOP ID", "")).strip() if "CATEGORICAL VALUE OMOP ID" in df.columns else ""
            
            # Parse each field into lists
            categories_names = categories_names_str.split("|") if categories_names_str else []
            categories_codes = categories_codes_str.split("|") if categories_codes_str else []
            categories_omop_ids = categories_omop_ids_str.split("|") if categories_omop_ids_str else []
            
            # Count matching validation
            num_categories = len(current_categories)
            
            if categories_names and len(categories_names) != num_categories:
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): The number of CATEGORICAL VALUE CONCEPT NAMEs ({len(categories_names)}) does not match the number of parsed categories ({num_categories})."
                )
            
            if categories_codes and len(categories_codes) != num_categories:
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): The number of CATEGORICAL VALUE CONCEPT CODEs ({len(categories_codes)}) does not match the number of parsed categories ({num_categories})."
                )
            
            if categories_omop_ids and len(categories_omop_ids) != num_categories:
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): The number of CATEGORICAL VALUE OMOP IDs ({len(categories_omop_ids)}) does not match the number of parsed categories ({num_categories})."
                )
            
            # Per-category validation - only validate CURIE format if concept codes are provided
            for idx, category_data in enumerate(current_categories):
                category_value = category_data.get('value', f'Category_{idx}')
                
                # Get the concept code for this category (if provided)
                cat_code = categories_codes[idx].strip() if idx < len(categories_codes) else ""
                has_code = cat_code and cat_code.lower() != "na"
                
                # Validate concept code prefix if provided
                if has_code:
                    try:
                        # Normalize to lowercase before validation
                        normalized_code = cat_code.lower()
                        expanded_uri = curie_converter.expand(normalized_code)
                        if not expanded_uri:
                            errors.append(
                                f"Row {i+2} (Variable: '{var_name_for_error}', Category: '{category_value}'): The category concept code '{cat_code}' is not valid or its prefix is not recognized. Valid prefixes (in lowercase): {', '.join(sorted(curie_converter.get_prefixes(), key=str.lower))}."
                            )
                    except Exception as curie_exc:
                        error_msg = str(curie_exc)
                        # Check if it's a missing delimiter error
                        if "missing a delimiter" in error_msg.lower():
                            if ":" not in cat_code:
                                errors.append(
                                    f"Row {i+2} (Variable: '{var_name_for_error}', Category: '{category_value}'): The category concept code '{cat_code}' is missing a colon (:) separator. Expected format: 'prefix:code' (e.g., 'snomed:12345')."
                                )
                            else:
                                errors.append(
                                    f"Row {i+2} (Variable: '{var_name_for_error}', Category: '{category_value}'): The category concept code '{cat_code}' is missing a valid prefix before the colon. Expected format: 'prefix:code' (e.g., 'snomed:12345')."
                                )
                        else:
                            errors.append(
                                f"Row {i+2} (Variable: '{var_name_for_error}', Category: '{category_value}'): Error expanding CURIE '{cat_code}': {curie_exc}."
                            )
        elif row.get("CATEGORICAL") and not isinstance(current_categories, list):
            errors.append(
                f"Row {i+2} (Variable: '{var_name_for_error}') has an invalid category: '{row['CATEGORICAL']}'."
            )

        # Check for categorical entries missing '=' when other entries in the same field have it
        categorical_raw = str(row.get("CATEGORICAL", "")).strip() if "CATEGORICAL" in df.columns else ""
        if categorical_raw and categorical_raw.lower() != "na":
            parts = [p.strip() for p in categorical_raw.split("|") if p.strip()]
            if any("=" in p for p in parts):
                for p in parts:
                    if "=" not in p:
                        errors.append(
                            f"Row {i+2} (Variable: '{var_name_for_error}'): Categorical entry '{p}' is missing '=' — all entries must follow the 'value=label' format (e.g. '0=no|1=yes')."
                        )

            # A code declared twice in the same cell leaves the dictionary ambiguous about
            # what the value means, and the mapping package keeps one of the labels silently.
            for code, entries in _check_repeated_category_codes(categorical_raw):
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): {_TAG_REPEATED_CODE} The code '{code}' is "
                    f"declared more than once: {', '.join(repr(e) for e in entries)}. Each code must appear "
                    f"once, with a single label."
                )

            # A code with nothing on the right of '=' is left unnamed everywhere the label is shown.
            unlabelled = _check_empty_category_labels(categorical_raw)
            if unlabelled:
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): {_TAG_EMPTY_LABEL} The following categorical "
                    f"entries have a code but no label after '=': {', '.join(repr(e) for e in unlabelled)}. "
                    f"Give each code a human-readable label, as in '0=no|1=yes'."
                )

        # Type-aware categorical checks: the order of the pair, then the type of the code
        vartype_val = str(row.get("VARTYPE", "")).strip().upper()
        if vartype_val and categorical_raw and categorical_raw.lower() != "na":
            misordered = _check_misordered_categories(categorical_raw, vartype_val)
            if misordered:
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): The following categorical entries have value and label "
                    f"in the wrong order for the declared vartype '{vartype_val}'. "
                    f"The left side of '=' must be the actual data value (which should be of type {vartype_val}), "
                    f"and the right side must be the human-readable label. "
                    f"Reversed entries: {', '.join(repr(m) for m in misordered)}."
                )

            # Every other way the code can contradict the declared vartype: an INT variable
            # whose code is not an integer, a FLOAT variable whose code is not a number, a
            # DATETIME variable whose code is not a date. Entries already reported above as
            # swapped are left out so each entry is named once.
            swapped = set(misordered)
            bad_codes = [
                (entry, why)
                for entry, why in _check_category_codes_against_vartype(categorical_raw, vartype_val)
                if entry not in swapped
            ]
            if bad_codes:
                errors.append(
                    f"Row {i+2} (Variable: '{var_name_for_error}'): The following categorical entries have a code "
                    f"that contradicts the declared vartype '{vartype_val}'. The left side of '=' is the value that "
                    f"appears in the data, so it must be of type {vartype_val}; the right side is the label. "
                    + "; ".join(f"{entry!r}: {why}" for entry, why in bad_codes)
                    + "."
                )

        # MISSING column validation: reject codes containing spaces
        missing_raw = str(row.get("MISSING", "")).strip() if "MISSING" in df.columns else ""
        if missing_raw and missing_raw.lower() != "na":
            for part in missing_raw.split("|"):
                code = part.strip()
                if code and " " in code:
                    errors.append(
                        f"Row {i+2} (Variable: '{var_name_for_error}'): Missing code '{code}' in the MISSING column contains a space. "
                        f"Missing codes must not contain spaces. If a space was intended as a decimal or thousands separator, "
                        f"use a dot or remove it (e.g. '999.000' or '999000' instead of '999 000')."
                    )

        # Declared range and missing codes (S1, S6, S7).
        for problem in _check_declared_range_and_missing(row, df.columns, str(row.get("VARTYPE", "")).strip().upper()):
            errors.append(f"Row {i+2} (Variable: '{var_name_for_error}'): {problem}")

    return errors


def to_camelcase(s: str) -> str:
    # Special case mappings for variable concept fields
    special_mappings = {
        "VARIABLE CONCEPT CODE": "conceptCode",
        "VARIABLE CONCEPT NAME": "conceptName",
        "VARIABLE OMOP ID": "omopId",
        "VARIABLENAME": "variableName",
        "VARIABLELABEL": "variableLabel",
        "VARTYPE": "varType",
    }
    
    # Check if the uppercase string is in our special mappings
    if s.upper() in special_mappings:
        return special_mappings[s.upper()]
    
    # Otherwise, use the standard camelCase conversion
    s = sub(r"(_|-)+", " ", s).title().replace(" ", "")
    return "".join([s[0].lower(), s[1:]])



def get_athena_validation_errors(dict_path: str) -> list[str]:
    """Run Athena/OMOP concept-code validation on a dictionary CSV and return
    formatted error strings for every variable whose overall_status is FAIL.

    For each failing variable the function inspects:
      - categorical_value_status / categorical_value_reason
      - variable_status          / variable_reason
      - additional_context_status (may be a stringified ValidationLog object)
      - unit_status              / unit_reason

    Any component with status FAIL contributes its reason to the message.
    """
    import re
    from CohortVarLinker.validate_cde import validate_dictionary

    error_messages: list[str] = []
    temp_csv = dict_path + f"._athena_tmp_{os.getpid()}.csv"
    try:
        validate_dictionary(dict_path, temp_csv)
        if not os.path.exists(temp_csv):
            return []
        result_df = pd.read_csv(temp_csv)
        fail_mask = result_df.get("overall_status", pd.Series(dtype=str)) == "FAIL"
        fail_rows = result_df[fail_mask]

        # Columns with clean status/reason string pairs
        simple_pairs = [
            ("categorical_value_status", "categorical_value_reason"),
            ("variable_status",          "variable_reason"),
            ("unit_status",              "unit_reason"),
        ]

        for _, row in fail_rows.iterrows():
            var_name = str(row.get("variable name", "")).strip() or str(row.get("variable label", "")).strip() or "unknown"
            reasons: list[str] = []

            for status_col, reason_col in simple_pairs:
                if str(row.get(status_col, "")).strip() == "FAIL":
                    reason_val = str(row.get(reason_col, "")).strip()
                    if reason_val and reason_val.lower() not in ("nan", ""):
                        label = status_col.replace("_status", "").replace("_", " ").title()
                        reasons.append(f"{label}: {reason_val}")

            # additional_context_status stores the full ValidationLog repr in the CSV
            ac_raw = str(row.get("additional_context_status", ""))
            if "status='FAIL'" in ac_raw or 'status="FAIL"' in ac_raw:
                desc_match = re.search(r"description='([^']*)'", ac_raw) or re.search(r'description="([^"]*)"', ac_raw)
                ac_reason = desc_match.group(1) if desc_match else ac_raw
                reasons.append(f"Additional Context: {ac_reason}")

            if reasons:
                error_messages.append(f"Variable '{var_name}': " + "; ".join(reasons))

    except Exception as e:
        logging.warning(f"Athena validation during upload failed: {e}")
    finally:
        if os.path.exists(temp_csv):
            os.remove(temp_csv)

    return error_messages


def load_cohort_dict_file(dict_path: str, cohort_id: str, source: str = "", user_email: str = None, filename: str = None,
                          build_variables: bool = True) -> Dataset:
    """Parse the cohort dictionary uploaded as excel or CSV spreadsheet, and load it to the triplestore

    Also updates the cohort cache with the new data.

    build_variables=False returns the graph with the cohort node only: the
    upload endpoint uses it, and builds and publishes the full graph in the
    background (mapping_maintenance.publish_cohort_graph) so the request does
    not wait for CohortVarLinker's builder.
    """
    # Initialize logging variables
    start_time = datetime.now()
    file_size_bytes = 0
    total_rows = 0
    total_variables = 0
    errors = []
    success = False
    graph_triples_count = 0
    g = None  # Initialize graph variable to avoid UnboundLocalError
    
    # Get file information for logging
    if os.path.exists(dict_path):
        file_size_bytes = os.path.getsize(dict_path)
    
    print(f"NOW PROCESSING DICTIONARY FILE FOR COHORT: {cohort_id} \nFile path: {dict_path} - source: {source}")
    
    # Log the start of processing for upload dictionary calls
    if source == "upload_dict":
        logging.info(f"Starting dictionary upload processing for cohort {cohort_id} by user {user_email}. File: {filename}, Size: {file_size_bytes} bytes")
    
    if not dict_path.endswith(".csv"):
        error_msg = "Only CSV files are supported. Please convert your file to CSV and try again."
        if source == "upload_dict":
            # Log the failure
            log_data = {
                "timestamp": start_time,
                "cohort_id": cohort_id,
                "user_email": user_email or "system",
                "filename": filename or os.path.basename(dict_path),
                "file_size_bytes": file_size_bytes,
                "total_rows": 0,
                "total_variables": 0,
                "errors_count": 1,
                "success": False,
                "processing_time_seconds": (datetime.now() - start_time).total_seconds(),
                "source": source,
                "graph_triples_count": 0
            }
            log_upload_event_csv(log_data)
            update_upload_log({**log_data, "errors": [error_msg]})
            raise HTTPException(status_code=422, detail=error_msg)
        else:
            # During init_triplestore, log and return empty graph
            print(f"⚠️  SKIPPING cohort {cohort_id}: {error_msg}")
            logging.warning(f"Skipping cohort {cohort_id}: {error_msg}")
            return init_graph()  # Return empty graph
    
    try:
        df = pd.read_csv(dict_path, na_values=[""], keep_default_na=False)
        df = df.dropna(how="all") # Drop rows where all cells are NA
        df = df.fillna("") # Fill remaining NA with empty string
        
        # Capture data metrics for logging
        total_rows = len(df)
        total_variables = len(df['VARIABLENAME'].unique()) if 'VARIABLENAME' in df.columns else 0
        
        # Normalize column names using the normalize_column_name function
        df.columns = [normalize_column_name(c) for c in df.columns]
        
        # print(f"POST NORMALIZATION -- COHORT {cohort_id} -- Columns: {df.columns}")
        # --- Structural Validation: Check for required columns ---
        # Define columns absolutely essential for the row-processing logic to run without KeyErrors
        # Use actual schema column names (not uppercased) since cols_normalized maps to mixed case
        critical_column_names_for_processing = [c.name for c in metadatadict_cols_schema1]
        # Create lowercase lookup sets for case-insensitive comparison
        critical_cols_lower = {c.lower() for c in critical_column_names_for_processing}
        df_cols_lower = {c.lower() for c in df.columns}
        
        missing_columns = []
        for required_col_name in critical_column_names_for_processing:
            if required_col_name.lower() not in df_cols_lower:
                missing_columns.append(required_col_name)
        
        # Check for extra columns not in the approved list
        # SOURCENAME is an optional column for multi-source cohorts (not required, but allowed)
        optional_cols_lower = {"sourcename", "source label"}
        extra_columns = []
        for col_name in df.columns:
            if col_name.lower() not in critical_cols_lower and col_name.lower() not in optional_cols_lower:
                extra_columns.append(col_name)
        
        # If critical columns are missing, reject the upload
        if len(missing_columns) > 0:
            errors.append(f"Missing required columns: {', '.join(missing_columns)}")
            if source == "upload_dict":
                raise HTTPException(status_code=422, detail="\n\n".join(errors))

        # --- Content Pre-processing (assuming critical columns are present) ---
        try:
            df["categories"] = df["CATEGORICAL"].apply(parse_categorical_string)
        except HTTPException as e: # Catch error from parse_categorical_string
            errors.append(f"Error processing 'CATEGORICAL' column: {e.detail}")
            # If this parsing fails, we might still be able to report other errors, so don't raise immediately
            # unless it's the only error. The final check `if len(errors) > 0` will handle it.

        df["VARTYPE"] = df.apply(lambda row: str(row["VARTYPE"]).upper(), axis=1)

        # --- Content Validation: DataFrame-level and Row-level ---
        # Use centralized validation function
        validation_errors = validate_metadata_dataframe(df, cohort_id)
        errors.extend(validation_errors)

        # --- Athena / OMOP concept-code validation (upload only, runs after content checks pass) ---
        if source == "upload_dict" and len(errors) == 0:
            athena_errors = get_athena_validation_errors(dict_path)
            if athena_errors:
                errors.append("--- ATHENA CONCEPT CODE VALIDATION ---")
                errors.extend(athena_errors)

        # --- Final Error Check & Graph Generation ---
        if len(errors) > 0 and source == "upload_dict":
            raise HTTPException(
                status_code=422,
                detail="\n\n".join(errors),
            )

        # If no errors, build the cohort graph: the cohort node, plus the
        # variables in the shape the cross-study mapping reads (see
        # build_variables_graph). The upload used to write its own node per
        # variable with the OMOP columns as flat literals; the mapping never
        # read those, and once the annotated nodes were published next to them
        # every variable counted twice.
        cohort_uri = get_cohort_uri(cohort_id)
        cohort_graph_uri = get_cohort_graph_uri(cohort_id)
        g = init_graph()
        g.add((cohort_uri, RDF.type, CMEO_LOCAL.study, cohort_graph_uri))
        g.add((cohort_uri, DC.identifier, Literal(cohort_id), cohort_graph_uri))
        g.add((cohort_uri, RDFS.label, Literal(cohort_id), cohort_graph_uri))
        n_variable_triples = build_variables_graph(g, dict_path, cohort_id, cohort_graph_uri) if build_variables else 0

        print(f"Finished processing cohort dictionary: {cohort_id} ({n_variable_triples} variable triples)")
        

    except HTTPException as http_exc: # Re-raise specific HTTPExceptions (ours or from parse_categorical_string)
        # Log the collected errors that led to this for server-side records
        logging.warning(f"Validation errors for cohort {cohort_id}:\n{http_exc.detail}")
        if source == "upload_dict":
            raise http_exc
        else:
            # During init_triplestore, log prominently and return empty graph
            print(f"⚠️  SKIPPING cohort {cohort_id} due to validation errors:")
            print(f"    {http_exc.detail}")
            return init_graph()  # Return empty graph
    except pd.errors.EmptyDataError:
        logging.warning(f"Uploaded CSV for cohort {cohort_id} is empty or unreadable.")
        if source == "upload_dict":
            raise HTTPException(status_code=422, detail="The uploaded CSV file is empty or could not be read.")
        else:
            print(f"⚠️  SKIPPING cohort {cohort_id}: CSV file is empty or unreadable")
            return init_graph()  # Return empty graph
    except Exception as e:
        logging.error(f"Unexpected error during dictionary processing for {cohort_id}: {str(e)}", exc_info=True)
        errors.append(f"An unexpected error occurred during file processing: {str(e)}")
        if source == "upload_dict":
            raise HTTPException(
                status_code=500, # Use 500 for truly unexpected server-side issues
                detail="\n\n".join(errors),
            )
        else:
            print(f"⚠️  SKIPPING cohort {cohort_id} due to unexpected error: {str(e)}")
            return init_graph()  # Return empty graph
    
    # Calculate final metrics
    processing_time = (datetime.now() - start_time).total_seconds()
    success = len(errors) == 0
    graph_triples_count = len(g) if g is not None else 0
    
    # Enhanced structured logging for upload dictionary calls
    if source == "upload_dict":
        log_data = {
            "timestamp": start_time,
            "cohort_id": cohort_id,
            "user_email": user_email or "system",
            "filename": filename or os.path.basename(dict_path),
            "file_size_bytes": file_size_bytes,
            "total_rows": total_rows,
            "total_variables": total_variables,
            "errors_count": len(errors),
            "success": success,
            "processing_time_seconds": processing_time,
            "source": source,
            "graph_triples_count": graph_triples_count
        }
        
        # Log to CSV for easy analysis
        log_upload_event_csv(log_data)
        
        # Log to JSON with detailed error information
        detailed_log_data = {**log_data, "errors": errors}
        update_upload_log(detailed_log_data)
        
        # Log completion status
        if success:
            logging.info(f"Successfully processed dictionary upload for cohort {cohort_id}. Processed {total_variables} variables from {total_rows} rows in {processing_time:.2f}s. Generated {graph_triples_count} triples.")
        else:
            logging.warning(f"Dictionary upload for cohort {cohort_id} completed with {len(errors)} errors. Processing time: {processing_time:.2f}s")


    # Update the cohort cache directly from the CSV file (not from the RDF graph).
    # This ensures the cached text matches the source file verbatim and avoids any
    # SPARQL/RDF-induced normalization or concatenation.
    if source == "upload_dict":
        from src.cohort_cache import build_cohort_variables_from_csv, save_cache_to_disk
        if build_cohort_variables_from_csv(cohort_id, dict_path):
            save_cache_to_disk()
            logging.info(f"Refreshed cache variables for cohort {cohort_id} directly from CSV")
        else:
            logging.warning(f"Failed to refresh cache variables for cohort {cohort_id} from CSV")
    else:
        logging.info(f"Skipping cache update for cohort {cohort_id} - cache managed by {source}")

    return g





@router.post(
    "/normalize-all-dictionary-headers",
    name="Normalize all cohort dictionary headers",
    response_description="Normalization report file",
)
async def normalize_all_dictionary_headers(
    user: Any = Depends(get_current_user),
):
    """Normalize column headers for all existing cohort dictionaries.
    
    This endpoint:
    - Finds the latest dictionary file for each cohort
    - Records the original header
    - Applies column name normalization
    - Saves the normalized CSV
    - Generates a report of changes made
    
    Admins only.
    """
    user_email = user["email"]
    if user_email not in settings.admins_list:
        raise HTTPException(status_code=403, detail="You need to be admin to perform this action.")
    
    from fastapi.responses import FileResponse
    from src.cohort_cache import get_cohorts_from_cache
    
    # Generate timestamp for filename
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = os.path.join(settings.data_folder, f"header_normalization_report_{timestamp}.txt")
    
    # Initialize the report file
    with open(report_file, "w") as f:
        f.write(f"Dictionary Header Normalization Report - Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Performed by: {user_email}\n")
        f.write("=" * 80 + "\n\n")
    
    # Get all cohorts
    all_cohorts = get_cohorts_from_cache(user_email)
    
    total_cohorts = 0
    cohorts_normalized = 0
    cohorts_no_change = 0
    cohorts_without_dict = 0
    
    for cohort_id in sorted(all_cohorts.keys()):
        total_cohorts += 1
        cohort_folder_path = os.path.join(settings.cohort_folder, cohort_id)
        
        if not os.path.exists(cohort_folder_path):
            cohorts_without_dict += 1
            continue
        
        # Get the latest metadata dictionary file
        latest_dict_file = get_latest_datadictionary(cohort_folder_path)
        
        if not latest_dict_file:
            cohorts_without_dict += 1
            with open(report_file, "a") as f:
                f.write(f"COHORT: {cohort_id}\n")
                f.write(f"Status: No metadata dictionary file found\n")
                f.write(f"Folder: {cohort_folder_path}\n")
                f.write("-" * 80 + "\n\n")
            continue
        
        # Read the file
        try:
            with open(latest_dict_file, "r", encoding='utf-8') as f:
                file_content = f.read()
            
            # Record original header
            original_header = file_content.splitlines()[0] if file_content.splitlines() else ""
            
            # Apply normalization
            normalized_content = normalize_csv_header(file_content)
            
            # Get normalized header
            normalized_header = normalized_content.splitlines()[0] if normalized_content.splitlines() else ""
            
            # Check if anything changed
            if original_header == normalized_header:
                cohorts_no_change += 1
                with open(report_file, "a") as f:
                    f.write(f"COHORT: {cohort_id}\n")
                    f.write(f"File: {os.path.basename(latest_dict_file)}\n")
                    f.write(f"Status: No changes needed\n")
                    f.write(f"Header: {original_header}\n")
                    f.write("-" * 80 + "\n\n")
            else:
                cohorts_normalized += 1
                
                # Save the normalized file
                with open(latest_dict_file, "w", encoding='utf-8') as f:
                    f.write(normalized_content)
                
                # Record changes in report
                with open(report_file, "a") as f:
                    f.write(f"COHORT: {cohort_id}\n")
                    f.write(f"File: {os.path.basename(latest_dict_file)}\n")
                    f.write(f"Status: Headers normalized\n")
                    f.write(f"Original header:\n  {original_header}\n")
                    f.write(f"Normalized header:\n  {normalized_header}\n")
                    
                    # Show column-by-column changes
                    original_cols = [c.strip() for c in original_header.split(',')]
                    normalized_cols = [c.strip() for c in normalized_header.split(',')]
                    
                    changes = []
                    for i, (orig, norm) in enumerate(zip(original_cols, normalized_cols)):
                        if orig != norm:
                            changes.append(f"  Column {i+1}: '{orig}' → '{norm}'")
                    
                    if changes:
                        f.write(f"Changes:\n")
                        f.write('\n'.join(changes) + '\n')
                    
                    f.write("-" * 80 + "\n\n")
                
                logging.info(f"Normalized headers for cohort {cohort_id}: {os.path.basename(latest_dict_file)}")
        
        except Exception as e:
            logging.error(f"Error normalizing headers for cohort {cohort_id}: {str(e)}", exc_info=True)
            with open(report_file, "a") as f:
                f.write(f"COHORT: {cohort_id}\n")
                f.write(f"File: {os.path.basename(latest_dict_file)}\n")
                f.write(f"Status: ERROR - {str(e)}\n")
                f.write("-" * 80 + "\n\n")
    
    # Write summary
    with open(report_file, "a") as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total cohorts processed: {total_cohorts}\n")
        f.write(f"Cohorts with normalized headers: {cohorts_normalized}\n")
        f.write(f"Cohorts with no changes needed: {cohorts_no_change}\n")
        f.write(f"Cohorts without dictionary files: {cohorts_without_dict}\n")
    
    logging.info(f"Header normalization completed. Report: {report_file}")
    
    return FileResponse(
        path=report_file,
        filename=f"header_normalization_report_{timestamp}.txt",
        media_type="text/plain"
    )


# ---------------------------------------------------------------------------
# Dictionary reports
#
# Two checks over every cohort's current data dictionary, each available twice:
# the original endpoint writes a text file and returns it as a download, and
# the "-json" twin returns the same findings as data for the data quality page
# to render. Both read one collector, so the file and the page can never
# disagree about what was found.
# ---------------------------------------------------------------------------

_REPORT_RULE = "-" * 80
_REPORT_BANNER = "=" * 80


def _require_report_admin(user: Any) -> None:
    if user["email"] not in settings.admins_list:
        raise HTTPException(status_code=403, detail="You need to be admin to perform this action.")


def collect_metadata_syntax_issues() -> dict[str, Any]:
    """Validation and syntax problems in the current dictionary of every cohort.

    One record per cohort with a status: ok, errors, no_dictionary when the
    folder holds no dictionary file, no_folder when the cohort has no folder at
    all, or failed when the file could not be parsed.
    """
    from src.cohort_cache import get_cohorts_from_cache

    admin_email = settings.admins_list[0]
    all_cohorts = get_cohorts_from_cache(admin_email)
    cohorts: list[dict[str, Any]] = []
    total_errors = 0

    for cohort_id in sorted(all_cohorts.keys()):
        cohort_folder_path = os.path.join(settings.cohort_folder, cohort_id)
        if not os.path.exists(cohort_folder_path):
            cohorts.append({"cohort_id": cohort_id, "status": "no_folder", "folder": cohort_folder_path})
            continue

        latest_dict_file = get_latest_datadictionary(cohort_folder_path)
        if not latest_dict_file:
            cohorts.append({"cohort_id": cohort_id, "status": "no_dictionary", "folder": cohort_folder_path})
            continue

        dict_date = datetime.fromtimestamp(os.path.getmtime(latest_dict_file)).strftime("%Y-%m-%d %H:%M:%S")
        record: dict[str, Any] = {
            "cohort_id": cohort_id,
            "file": os.path.basename(latest_dict_file),
            "dictionary_date": dict_date,
        }
        try:
            df = pd.read_csv(latest_dict_file, na_values=[""], keep_default_na=False)
            df = df.dropna(how="all")
            df = df.fillna("")
            df.columns = [normalize_column_name(c) for c in df.columns]

            critical_column_names = [c.name for c in metadatadict_cols_schema1]
            df_cols_lower = {c.lower() for c in df.columns}
            missing_columns = [col for col in critical_column_names if col.lower() not in df_cols_lower]

            errors: list[str] = []
            if missing_columns:
                errors.append(f"Missing required columns: {', '.join(missing_columns)}")
            try:
                df["categories"] = df["CATEGORICAL"].apply(parse_categorical_string)
            except Exception:
                pass  # a malformed categorical column is reported by the validation below
            df["VARTYPE"] = df.apply(lambda row: str(row.get("VARTYPE", "")).upper(), axis=1)
            errors.extend(validate_metadata_dataframe(df, cohort_id))

            record["errors"] = errors
            record["tagged_counts"] = _count_tagged_errors(errors)
            record["status"] = "errors" if errors else "ok"
            total_errors += len(errors)
        except Exception as e:
            record["status"] = "failed"
            record["error"] = str(e)
            record["errors"] = []
            record["tagged_counts"] = _count_tagged_errors([])
            total_errors += 1
        cohorts.append(record)

    without_dict = sum(1 for c in cohorts if c["status"] in ("no_folder", "no_dictionary"))
    with_errors = sum(1 for c in cohorts if c["status"] in ("errors", "failed"))
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total_cohorts": len(cohorts),
            "cohorts_with_errors": with_errors,
            "cohorts_without_dict": without_dict,
            "total_errors": total_errors,
            # The two malformed-category classes, called out on their own because they are
            # new and a reader wants to know at a glance whether the catalogue has any.
            **{
                key: sum(c.get("tagged_counts", {}).get(key, 0) for c in cohorts)
                for key in _TAGGED_ERROR_CLASSES
            },
        },
        "cohorts": cohorts,
    }


def _format_metadata_syntax_issues(data: dict[str, Any]) -> str:
    """The collected findings as the text report this check has always produced."""
    lines = [f"Metadata Syntax Issues Report - Generated: {data['generated_at']}", _REPORT_BANNER, ""]
    for c in data["cohorts"]:
        status = c["status"]
        if status == "no_folder":
            continue  # a cohort with no folder is only counted, never listed
        lines.append(f"COHORT: {c['cohort_id']}")
        if status == "no_dictionary":
            lines.append("Status: No metadata dictionary file found")
            lines.append(f"Folder: {c['folder']}")
        else:
            lines.append(f"File: {c['file']}")
            lines.append(f"Dictionary date: {c['dictionary_date']}")
            if status == "failed":
                lines.append(f"Error: Failed to process file - {c['error']}")
            elif status == "errors":
                lines.append(f"Errors found: {len(c['errors'])}")
                tagged = c.get("tagged_counts") or {}
                for key, (_tag, label) in _TAGGED_ERROR_CLASSES.items():
                    if tagged.get(key):
                        lines.append(f"  of which {label.lower()}: {tagged[key]}")
                lines.append("")
                lines.extend(f"  {i}. {err}" for i, err in enumerate(c["errors"], 1))
            else:
                lines.append("Status: OK")
        lines.extend([_REPORT_RULE, ""])
    s = data["summary"]
    lines += [
        _REPORT_BANNER, "SUMMARY", _REPORT_BANNER,
        f"Total cohorts: {s['total_cohorts']}",
        f"Cohorts with errors: {s['cohorts_with_errors']}",
        f"Cohorts without dictionary: {s['cohorts_without_dict']}",
        f"Total errors: {s['total_errors']}",
    ]
    lines += [f"{label}: {s.get(key, 0)}" for key, (_tag, label) in _TAGGED_ERROR_CLASSES.items()]
    lines.append(f"Report generated: {data['generated_at']}")
    return "\n".join(lines) + "\n"


def collect_athena_validation() -> dict[str, Any]:
    """Concept triples of every cohort dictionary checked against the OMOP graph
    and the Athena API: the concept name, concept code and OMOP id of variables,
    additional context, categorical values, units and visits.

    One record per cohort with a status: passed, failed, structure_failed when
    the dictionary lacks required columns, no_dictionary or no_folder, or error.
    """
    from CohortVarLinker.validate_cde import validate_dictionary
    from src.cohort_cache import get_cohorts_from_cache

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports_folder = os.path.join(settings.data_folder, "ATHENA_VALIDATION_REPORTS")
    os.makedirs(reports_folder, exist_ok=True)

    admin_email = settings.admins_list[0]
    all_cohorts = get_cohorts_from_cache(admin_email)
    cohorts: list[dict[str, Any]] = []

    for cohort_id in sorted(all_cohorts.keys()):
        cohort_folder_path = os.path.join(settings.cohort_folder, cohort_id)
        if not os.path.exists(cohort_folder_path):
            cohorts.append({"cohort_id": cohort_id, "status": "no_folder"})
            continue
        latest_dict_file = get_latest_datadictionary(cohort_folder_path)
        if not latest_dict_file:
            cohorts.append({"cohort_id": cohort_id, "status": "no_dictionary"})
            continue

        # The validator writes its per-variable verdicts to a CSV we read and drop.
        out_csv = os.path.join(reports_folder, f"{cohort_id}_athena_{timestamp}.csv")
        try:
            all_pass = validate_dictionary(latest_dict_file, out_csv)
            n_pass = n_fail = n_na = 0
            fail_vars: list[str] = []
            na_vars: list[str] = []
            if os.path.exists(out_csv):
                result_df = pd.read_csv(out_csv)
                status_col = result_df.get("overall_status", pd.Series(dtype=str))
                n_pass = int((status_col == "PASS").sum())
                n_fail = int((status_col == "FAIL").sum())
                n_na = int((status_col == "N/A").sum())
                fail_vars = [str(v) for v in result_df.loc[status_col == "FAIL", "variable name"].tolist()]
                na_vars = [str(v) for v in result_df.loc[status_col == "N/A", "variable name"].tolist()]
                os.remove(out_csv)
            cohorts.append({
                "cohort_id": cohort_id,
                "status": "structure_failed" if all_pass is None else ("passed" if all_pass else "failed"),
                "file": os.path.basename(latest_dict_file),
                "n_pass": n_pass,
                "n_fail": n_fail,
                "n_na": n_na,
                "fail_variables": fail_vars,
                "na_variables": na_vars,
            })
        except Exception as e:
            if os.path.exists(out_csv):
                os.remove(out_csv)
            cohorts.append({"cohort_id": cohort_id, "status": "error", "error": str(e)})

    def _count(*statuses: str) -> int:
        return sum(1 for c in cohorts if c["status"] in statuses)

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total_cohorts": len(cohorts),
            "cohorts_passed": _count("passed"),
            "cohorts_failed": _count("failed", "structure_failed"),
            "cohorts_without_dict": _count("no_folder", "no_dictionary"),
            "cohorts_errored": _count("error"),
        },
        "cohorts": cohorts,
    }


def _format_athena_validation(data: dict[str, Any]) -> str:
    """The collected findings as the text report this check has always produced."""
    lines = [f"Athena Code Validation Report - Generated: {data['generated_at']}", _REPORT_BANNER, ""]
    for c in data["cohorts"]:
        status = c["status"]
        if status in ("no_folder", "no_dictionary"):
            continue  # counted in the summary, never listed
        lines.append(f"COHORT: {c['cohort_id']}")
        if status == "structure_failed":
            lines.append("Status: STRUCTURE CHECK FAILED (missing required columns)")
        elif status == "error":
            lines.append(f"Status: ERROR - {c['error']}")
        else:
            lines.append(f"  PASS: {c['n_pass']}  |  FAIL: {c['n_fail']}  |  N/A: {c['n_na']}")
            if c["fail_variables"]:
                lines.append(f"  FAIL variables: {', '.join(c['fail_variables'])}")
            if c["na_variables"]:
                lines.append(f"  N/A variables:  {', '.join(c['na_variables'])}")
        lines.extend([_REPORT_RULE, ""])
    s = data["summary"]
    lines += [
        _REPORT_BANNER, "SUMMARY", _REPORT_BANNER,
        f"Total cohorts: {s['total_cohorts']}",
        f"Cohorts passed: {s['cohorts_passed']}",
        f"Cohorts with failures: {s['cohorts_failed']}",
        f"Cohorts without dictionary: {s['cohorts_without_dict']}",
        f"Cohorts with errors: {s['cohorts_errored']}",
        f"Report generated: {data['generated_at']}",
    ]
    return "\n".join(lines) + "\n"


@router.post(
    "/metadata-syntax-issues-report",
    name="Metadata syntax issues report",
    response_description="Metadata syntax issues report file",
)
async def metadata_syntax_issues_report(user: Any = Depends(get_current_user)):
    """The metadata syntax issues of every cohort as a downloadable text file. Admins only."""
    from fastapi.responses import FileResponse

    _require_report_admin(user)
    data = collect_metadata_syntax_issues()
    reports_folder = os.path.join(settings.data_folder, "DICTIONARY_ISSUES_REPORTS")
    os.makedirs(reports_folder, exist_ok=True)
    errors_file = os.path.join(
        reports_folder, f"metadata_syntax_issues_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(errors_file, "w") as f:
        f.write(_format_metadata_syntax_issues(data))

    s = data["summary"]
    logging.info(f"Generated metadata issues report: {errors_file}")
    logging.info(
        f"Report summary - Total: {s['total_cohorts']}, Errors: {s['cohorts_with_errors']}, "
        f"No dict: {s['cohorts_without_dict']}"
    )
    return FileResponse(
        path=errors_file,
        media_type="text/plain",
        filename=os.path.basename(errors_file),
        headers={
            "X-Total-Cohorts": str(s["total_cohorts"]),
            "X-Cohorts-With-Errors": str(s["cohorts_with_errors"]),
            "X-Cohorts-Without-Dict": str(s["cohorts_without_dict"]),
            "X-Total-Errors": str(s["total_errors"]),
        },
    )


@router.post(
    "/metadata-syntax-issues-report-json",
    name="Metadata syntax issues report, as data",
    response_description="Metadata syntax issues per cohort",
)
async def metadata_syntax_issues_report_json(user: Any = Depends(get_current_user)) -> dict[str, Any]:
    """The same findings as /metadata-syntax-issues-report, as data for the
    data quality page to render instead of a file to download. Admins only."""
    _require_report_admin(user)
    return collect_metadata_syntax_issues()


@router.post(
    "/validate-athena-codes-all-summary",
    name="Validate Athena codes across all cohorts",
    response_description="Athena code validation report",
)
async def validate_athena_codes(user: Any = Depends(get_current_user)):
    """The Athena concept code validation of every cohort as a downloadable text file. Admins only."""
    from fastapi.responses import FileResponse

    _require_report_admin(user)
    data = collect_athena_validation()
    reports_folder = os.path.join(settings.data_folder, "ATHENA_VALIDATION_REPORTS")
    os.makedirs(reports_folder, exist_ok=True)
    summary_file = os.path.join(
        reports_folder, f"athena_validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(summary_file, "w") as f:
        f.write(_format_athena_validation(data))

    s = data["summary"]
    logging.info(f"Generated Athena validation report: {summary_file}")
    logging.info(
        f"Athena validation summary - Total: {s['total_cohorts']}, Passed: {s['cohorts_passed']}, "
        f"Failed: {s['cohorts_failed']}, No dict: {s['cohorts_without_dict']}, Errors: {s['cohorts_errored']}"
    )
    return FileResponse(
        path=summary_file,
        media_type="text/plain",
        filename=os.path.basename(summary_file),
        headers={
            "X-Total-Cohorts": str(s["total_cohorts"]),
            "X-Cohorts-Passed": str(s["cohorts_passed"]),
            "X-Cohorts-Failed": str(s["cohorts_failed"]),
            "X-Cohorts-Without-Dict": str(s["cohorts_without_dict"]),
            "X-Cohorts-Errored": str(s["cohorts_errored"]),
        },
    )


@router.post(
    "/validate-athena-codes-all-summary-json",
    name="Validate Athena codes across all cohorts, as data",
    response_description="Athena code validation per cohort",
)
async def validate_athena_codes_json(user: Any = Depends(get_current_user)) -> dict[str, Any]:
    """The same findings as /validate-athena-codes-all-summary, as data for the
    data quality page to render instead of a file to download. Admins only."""
    _require_report_admin(user)
    return collect_athena_validation()


@router.post(
    "/validate-athena-codes/{cohort_id}",
    name="Validate Athena codes for a single cohort",
    response_description="Athena code validation report for a single cohort",
)
async def validate_athena_codes_single(
    cohort_id: str,
    user: Any = Depends(get_current_user),
):
    """Validate OMOP concept codes against the OMOP graph and Athena API for a single cohort dictionary. Admins only."""
    user_email = user["email"]
    if user_email not in settings.admins_list:
        raise HTTPException(status_code=403, detail="You need to be admin to perform this action.")
    from fastapi.responses import FileResponse
    from src.cohort_cache import get_cohorts_from_cache
    from CohortVarLinker.validate_cde import validate_dictionary

    all_cohorts = get_cohorts_from_cache(user_email)
    # Case-insensitive match: resolve the supplied cohort_id to the canonical key
    lower_to_canonical = {k.lower(): k for k in all_cohorts}
    canonical_id = lower_to_canonical.get(cohort_id.lower())
    if canonical_id is None:
        raise HTTPException(status_code=404, detail=f"Cohort '{cohort_id}' does not exist in the system. Please check the cohort name and try again.")
    cohort_id = canonical_id

    cohort_folder_path = os.path.join(settings.cohort_folder, cohort_id)
    latest_dict_file = get_latest_datadictionary(cohort_folder_path) if os.path.exists(cohort_folder_path) else None
    if not latest_dict_file:
        raise HTTPException(status_code=404, detail=f"Cohort '{cohort_id}' exists but has no metadata dictionary uploaded.")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    reports_folder = os.path.join(settings.data_folder, "ATHENA_VALIDATION_REPORTS")
    os.makedirs(reports_folder, exist_ok=True)

    out_csv = os.path.join(reports_folder, f"{cohort_id}_athena_{timestamp}.csv")

    try:
        all_pass = validate_dictionary(latest_dict_file, out_csv)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Validation failed for cohort {cohort_id}: {str(e)}")

    if not os.path.exists(out_csv):
        raise HTTPException(status_code=500, detail=f"Validation produced no output for cohort {cohort_id}")

    logging.info(f"Athena validation for {cohort_id}: {'PASS' if all_pass else 'FAIL'}")

    return FileResponse(
        path=out_csv,
        media_type="text/csv",
        filename=os.path.basename(out_csv),
        headers={
            "X-Cohort-Id": cohort_id,
            "X-All-Pass": str(all_pass),
        }
    )


@router.post(
    "/get-logs",
    name="Get logs",
    response_description="Logs",
)
async def get_logs(
    user: Any = Depends(get_current_user),
) -> list[str]:
    """Get server logs (admins only)."""
    user_email = user["email"]
    if user_email not in settings.admins_list:
        raise HTTPException(status_code=403, detail="You need to be admin to perform this action.")
    with open(settings.logs_filepath) as log_file:
        logs = log_file.read()
    return logs.split("\n")
    # return {
    #     "message": f"Cohort {cohort_id} has been successfully deleted.",
    # }


@router.post(
    "/clear-cache",
    name="Clear the cohort cache",
    response_description="Cache clear result",
)
async def clear_cohort_cache(
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Clear the cohort cache (in-memory, disk files, and timestamps). Admins only."""
    user_email = user["email"]
    if user_email not in settings.admins_list:
        raise HTTPException(status_code=403, detail="You need to be admin to perform this action.")
    
    from src.cohort_cache import clear_cache, get_cache_file_path, get_cache_timestamp_file
    
    # Clear in-memory cache and remove cache file
    clear_cache()
    
    # Remove timestamp file if it exists
    timestamp_file = get_cache_timestamp_file()
    if timestamp_file.exists():
        os.remove(timestamp_file)
        logging.info(f"Removed cache timestamp file {timestamp_file}")
    
    # Remove any stale lock files
    lock_file_path = os.path.join(settings.data_folder, ".cache_init.lock")
    write_lock_path = os.path.join(settings.data_folder, ".cache_write.lock")
    
    for lock_path in [lock_file_path, write_lock_path]:
        if os.path.exists(lock_path):
            try:
                os.remove(lock_path)
                logging.info(f"Removed lock file {lock_path}")
            except Exception as e:
                logging.warning(f"Could not remove lock file {lock_path}: {e}")
    
    logging.info(f"Cache cleared by admin user {user_email}")
    return {
        "message": "Cache has been successfully cleared. It will be re-initialized on the next API request.",
        "cleared_by": user_email
    }


@router.post(
    "/refresh-cache",
    name="Refresh the cohort cache from source files",
    response_description="Cache refresh result",
)
async def refresh_cohort_cache(
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Regenerate the cohort cache directly from the source files. Admins only.

    Reads the Excel spreadsheet for cohort-level metadata and every cohort's latest
    *_datadictionary.csv for variables/categories. The triplestore is NOT consulted,
    so the cache text is guaranteed to match the source files byte-for-byte.
    """
    user_email = user["email"]
    if user_email not in settings.admins_list:
        raise HTTPException(status_code=403, detail="You need to be admin to perform this action.")

    from src.cohort_cache import initialize_cache_from_source_files

    try:
        initialize_cache_from_source_files(user_email)

        logging.info(f"Cache refreshed from source files by admin user {user_email}")
        return {
            "message": "Cache has been successfully refreshed from the source files (Excel + CSV dictionaries).",
            "refreshed_by": user_email
        }
    except Exception as e:
        logging.error(f"Error refreshing cache: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to refresh cache: {str(e)}"
        )


@router.post(
    "/delete-cohort",
    name="Delete a cohort from the database",
    response_description="Delete result",
)
async def delete_cohort(
    user: Any = Depends(get_current_user),
    cohort_id: str = Form(...),
) -> dict[str, Any]:
    """Delete a cohort from the triplestore and delete its metadata file from the server."""
    user_email = user["email"]
    if user_email not in settings.admins_list:
        raise HTTPException(status_code=403, detail="You need to be admin to perform this action.")
    delete_existing_triples(
        get_cohort_mapping_uri(cohort_id), f"<{get_cohort_uri(cohort_id)!s}>", "icare:previewEnabled"
    )
    delete_existing_triples(get_cohort_graph_uri(cohort_id))
    # Delete folder
    cohort_folder_path = os.path.join(settings.data_folder, "cohorts", cohort_id)
    if os.path.exists(cohort_folder_path) and os.path.isdir(cohort_folder_path):
        shutil.rmtree(cohort_folder_path)
    
    # Remove the cohort from the cache
    from src.cohort_cache import remove_cohort_from_cache
    remove_cohort_from_cache(cohort_id)
    logging.info(f"Removed cohort {cohort_id} from cache after deletion")
    
    return {
        "message": f"Cohort {cohort_id} has been successfully deleted.",
    }



@router.post(
    "/upload-cohort",
    name="Upload cohort metadata file",
    response_description="Upload result",
)
async def upload_cohort(
    background_tasks: BackgroundTasks,
    user: Any = Depends(get_current_user),
    # cohort_id: str = Form(..., pattern="^[a-zA-Z0-9-_\w]+$"),
    cohort_id: str = Form(...),
    cohort_dictionary: UploadFile = File(...),
    cohort_data: UploadFile | None = None,
) -> dict[str, Any]:
    """Upload a cohort metadata file to the server and add its variables to the triplestore."""
    user_email = user["email"]
    # Use cache instead of SPARQL query for better performance
    from src.cohort_cache import get_cohorts_from_cache
    cohorts = get_cohorts_from_cache(user_email)
    cohort_info = cohorts.get(cohort_id)
    if not cohort_info:
        raise HTTPException(
            status_code=403,
            detail=f"Cohort ID {cohort_id} does not exists",
        )
    if not cohort_info.can_edit:
        raise HTTPException(
            status_code=403,
            detail=f"User {user_email} cannot edit cohort {cohort_id}",
        )

    # Create directory named after cohort_id
    os.makedirs(cohort_info.folder_path, exist_ok=True)
    # Track backup info so we can restore the original dictionary if processing fails
    backed_up_original_path = None
    backed_up_to_path = None
    # Check if cohort already uploaded
    if cohort_info and len(cohort_info.variables) > 0:
        # Check for existing data dictionary file and back it up
        for file_name in os.listdir(cohort_info.folder_path):
            if file_name.endswith("_datadictionary.csv"):
                # Construct the backup file name with the current date
                backup_file_name = f"{file_name.rsplit('.', 1)[0]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                backup_file_path = os.path.join(cohort_info.folder_path, backup_file_name)
                existing_file_path = os.path.join(cohort_info.folder_path, file_name)
                # Rename (backup) the existing file
                os.rename(existing_file_path, backup_file_path)
                backed_up_original_path = existing_file_path
                backed_up_to_path = backup_file_path
                break  # Assuming there's only one data dictionary file per cohort

    # Make sure metadata file ends with _datadictionary
    metadata_filename = cohort_dictionary.filename
    filename, ext = os.path.splitext(metadata_filename)
    if not filename.endswith("_datadictionary"):
        filename += "_datadictionary"

    # Store metadata file on disk, preserving original headers
    metadata_path = os.path.join(cohort_info.folder_path, filename + ext)
    
    cohort_dictionary.file.seek(0)
    try:
        file_content = cohort_dictionary.file.read().decode('utf-8')
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=422,
            detail="The file does not appear to be saved in UTF-8 encoding. Please re-save it as UTF-8 before uploading. In Excel: File → Save As → choose CSV UTF-8 (Comma delimited). In LibreOffice: File → Save As → select 'Keep Current Format' then set character set to UTF-8.",
        )
    
    with open(metadata_path, "w", encoding='utf-8') as f:
        f.write(file_content)

    try:
        # Validates the file and refreshes the cohort cache from it. The
        # triplestore graph and the vector index are rebuilt after the response
        # (see mapping_maintenance): CohortVarLinker's builder and the embedding
        # of every cohort take minutes, and the explorer reads from the cache.
        load_cohort_dict_file(metadata_path, cohort_id, source="upload_dict", user_email=user_email,
                              filename=metadata_filename, build_variables=False)
    except Exception as e:
        # Remove the newly written (invalid) file
        if os.path.exists(metadata_path):
            os.remove(metadata_path)
        # Restore the original dictionary from backup if one was made
        if backed_up_original_path and backed_up_to_path and os.path.exists(backed_up_to_path):
            os.rename(backed_up_to_path, backed_up_original_path)
            logging.info(f"Restored original dictionary for cohort {cohort_id} after failed upload")
        raise e

    # The new dictionary is in place and published: the timestamped backup of
    # the previous one (and any older leftovers) go to previous_versions_metadata/.
    try:
        archive_previous_dictionaries(cohort_info.folder_path)
    except Exception as archive_exc:
        logging.warning(f"Could not archive previous dictionaries for {cohort_id}: {archive_exc}")

    from src.mapping_maintenance import publish_cohort_graph, request_vector_index_rebuild
    background_tasks.add_task(publish_cohort_graph, cohort_id)
    index_rebuild = request_vector_index_rebuild(background_tasks)
    logging.info(f"Cohort {cohort_id}: graph publish scheduled, vector index rebuild {index_rebuild}")

    # return {
    #     "message": f"Metadata for cohort {cohort_id} have been successfully uploaded. The variables are being mapped to standard codes and will be available in the Cohort Explorer in a few minutes.",
    #     "identifier": cohort_id,
    #     # **cohort.dict(),
    # }
    return {
        "message": f"Metadata for cohort {cohort_id} have been successfully uploaded.",
        "identifier": cohort_id,
    }



def generate_mappings(cohort_id: str, metadata_path: str, g: Graph) -> None:
    """Function to generate mappings for a cohort and publish them to the triplestore running as background task"""
    print(f"Generating mappings for cohort {cohort_id}")
    with MappingRun(PROCESS_SCM, cohort_id=cohort_id, metadata_path=metadata_path):
        map_csv_to_standard_codes(metadata_path)
    # delete_existing_triples(
    #     get_cohort_mapping_uri(cohort_id), f"<{get_cohort_uri(cohort_id)!s}>", "icare:previewEnabled"
    # )
    delete_existing_triples(get_cohort_graph_uri(cohort_id))
    if publish_graph_to_endpoint(g):
        # Refresh the cache directly from the CSV (not from SPARQL) so that any
        # text the frontend displays mirrors the file byte-for-byte.
        from src.cohort_cache import build_cohort_variables_from_csv, save_cache_to_disk
        if build_cohort_variables_from_csv(cohort_id, metadata_path):
            save_cache_to_disk()
            logging.info(f"Refreshed cache variables for cohort {cohort_id} after generating mappings")


@router.post(
    "/preview-provision-participants",
    name="Preview provision DCR participants",
    response_description="Participants that would be configured for the provision DCR",
)
async def api_preview_provision_participants(
    request: dict[str, Any],
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Preview what participants would be configured for a provision DCR without creating it."""
    import json as _json
    from src.cohort_cache import get_cohorts_from_cache
    from src.decentriq import build_dcr_participants

    cohort_id = request.get("cohort_id")
    if not cohort_id:
        raise HTTPException(status_code=400, detail="cohort_id is required")

    all_cohorts = get_cohorts_from_cache(user["email"])
    cohort_info = all_cohorts.get(cohort_id)
    if not cohort_info:
        raise HTTPException(status_code=403, detail=f"Cohort ID {cohort_id} does not exist")

    additional_analysts = request.get("additional_analysts", [])
    excluded_data_owners = request.get("excluded_data_owners", [])

    # Build a single-cohort request dict compatible with build_dcr_participants
    cohorts_request = {"cohorts": {cohort_id: True}}
    participants = build_dcr_participants(
        cohorts_request,
        user["email"],
        all_cohorts,
        additional_analysts,
        excluded_data_owners,
    )

    # Convert sets to lists for JSON serialization
    serialized = {}
    for email, roles in participants.items():
        serialized[email] = {
            "data_owner_of": list(roles.get("data_owner_of", set())),
            "analyst_of": list(roles.get("analyst_of", set())),
        }

    return {"participants": serialized}


@router.post(
    "/create-provision-dcr",
    name="Create Data Clean Room to provision the dataset",
    response_description="Creation result",
)
async def post_create_provision_dcr(
    user: Any = Depends(get_current_user),
    # cohort_id: str = Form(..., pattern="^[a-zA-Z0-9-_\w]+$"),
    cohort_id: str = Form(...),
    additional_analysts: str = Form("[]"),
    excluded_data_owners: str = Form("[]"),
    # {"excluded_defaults": ["sex"|"age", ...], "custom_variables": ["varname", ...]}
    stratifier_config: str = Form("{}"),
) -> dict[str, Any]:
    import time
    t0 = time.time()
    # Use cache instead of SPARQL query for better performance
    from src.cohort_cache import get_cohorts_from_cache
    cohorts = get_cohorts_from_cache(user["email"])
    logging.info(f"[TIMING] Retrieved cohorts from cache in {time.time() - t0:.3f}s")
    
    cohort_info = cohorts.get(cohort_id)
    if not cohort_info:
        raise HTTPException(
            status_code=403,
            detail=f"Cohort ID {cohort_id} does not exists",
        )
    if not cohort_info.can_edit:
        raise HTTPException(
            status_code=403,
            detail=f"User {user['email']} cannot publish cohort {cohort_id}",
        )
    try:
        import json as _json
        parsed_additional_analysts = _json.loads(additional_analysts) if isinstance(additional_analysts, str) else (additional_analysts or [])
        parsed_excluded_data_owners = _json.loads(excluded_data_owners) if isinstance(excluded_data_owners, str) else (excluded_data_owners or [])
        parsed_stratifier_config = _json.loads(stratifier_config) if isinstance(stratifier_config, str) else (stratifier_config or {})
        if not isinstance(parsed_stratifier_config, dict):
            parsed_stratifier_config = {}
        dcr_data = create_provision_dcr(
            user, cohort_info,
            additional_analysts=parsed_additional_analysts,
            excluded_data_owners=parsed_excluded_data_owners,
            stratifier_config=parsed_stratifier_config,
        )
    except HTTPException:
        # Already says what is wrong (e.g. a dictionary the room's scripts could not use).
        raise
    except Exception as e:
        raise HTTPException(
            status_code=422,
            detail=f"There was an issue when uploading the cohort {cohort_id} to Decentriq: {e}",
        )
    return dcr_data


COHORTS_METADATA_FILEPATH = os.path.join(settings.data_folder, "iCARE4CVD_Cohorts.xlsx")


# Columns of the cohorts spreadsheet the studies graph and the cohort cache read
# (lower-cased, as read_cohorts_sheet gives them). Only "study name" is required;
# a missing other column leaves that field empty for every cohort, so the upload
# goes through and says so. Pairs are a current name and the one it replaced.
_SHEET_COLUMNS: list[tuple[str, ...]] = [
    ("institute",), ("data provider", "study contact person"),
    ("data provider email address", "study contact person email address"),
    ("pi", "administrator"), ("pi email address", "administrator email address"),
    ("study type",), ("study design",), ("number of participants",), ("ongoing",),
    ("start date",), ("end date",), ("study objective",), ("morbidity",),
    ("primary outcome specification",), ("secondary outcome specification",),
    ("population location",), ("language",), ("mixed sex",), ("age distribution",),
    ("references",), ("part of study",),
]
_EMAIL_COLUMNS = ["data provider email address", "study contact person email address",
                  "pi email address", "administrator email address"]


# Characters str.strip() keeps that are still nothing to a reader (left over
# from copy-paste): zero-width spaces and joiners, the byte-order mark.
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")


def _cell_text(value: Any) -> str:
    """A cell's text, "" for an empty, whitespace-only or invisible-only cell."""
    text = _INVISIBLE.sub("", str(value)).strip()
    return "" if text.lower() == "nan" else text


def _sheet_study_name(row: pd.Series) -> str:
    return _cell_text(row.get("study name", ""))


def _row_has_text(df: pd.DataFrame, row: pd.Series) -> list[str]:
    """The columns of a row that hold real text."""
    return [str(c) for c in df.columns if _cell_text(row.get(c, ""))]


def check_cohorts_sheet(filepath: str) -> dict[str, Any]:
    """Everything wrong with a cohorts spreadsheet, before anything is replaced.

    problems: what stops the upload (the sheet cannot be read, no "study name"
    column, no cohort at all, two rows for one study, a row with text but no
    study name, a row the graph cannot be built from). warnings: what goes
    through but deserves a look (missing optional columns, email cells that are not email addresses, "part of study" naming no study of the
    sheet). Also the cohorts (study names in sheet order) and, when there are
    no problems, the built graph."""
    problems: list[str] = []
    warnings: list[str] = []
    result: dict[str, Any] = {"problems": problems, "warnings": warnings, "cohorts": [], "graph": None}
    try:
        df = read_cohorts_sheet(filepath)
    except ValueError as e:
        # pandas: "Worksheet named 'Descriptions' not found", or not a spreadsheet at all
        try:
            sheets = pd.ExcelFile(filepath).sheet_names
            problems.append(f'The spreadsheet has no sheet named "Descriptions" (its sheets: {", ".join(sheets)}).')
        except Exception:
            problems.append(f"The file could not be read as an Excel spreadsheet (.xlsx): {e}")
        return result
    except Exception as e:
        problems.append(f"The file could not be read as an Excel spreadsheet (.xlsx): {e}")
        return result

    # Required since the Dec-2026 format: the ICD-10 codes and terms of each study's morbidities.
    absent = [c for c in (ICD10_CODE_COLUMN, ICD10_TERM_COLUMN) if c not in df.columns]
    if absent:
        shown = " and ".join('"Morbidity ICD10 ' + c.rsplit(" ", 1)[1].capitalize() + '"' for c in absent)
        problems.append(f'The "Descriptions" sheet has no {shown} column{"s" if len(absent) > 1 else ""}. '
                        f"Both columns are required (a row's cells may be empty); several values in a cell "
                        f"are separated by a semicolon.")
    if "study name" not in df.columns:
        problems.append('The "Descriptions" sheet has no "Study Name" column, so no cohort can be read. '
                        f"Its columns: {', '.join(str(c) for c in df.columns)}.")
        return result
    for names in _SHEET_COLUMNS:
        if not any(n in df.columns for n in names):
            shown = " (or " + ", ".join(f'"{n}"' for n in names[1:]) + ")" if len(names) > 1 else ""
            warnings.append(f'Column "{names[0]}"{shown} is missing: that field will be empty for every cohort.')

    seen: dict[str, list[tuple[int, str]]] = {}
    for i, row in df.iterrows():
        line = int(i) + 2  # row 1 is the header
        name = _sheet_study_name(row)
        if not name:
            # Blank, whitespace or formatting only: not a row. Real text without a
            # study name is a mistake (a name deleted, text pasted one row low).
            filled = _row_has_text(df, row)
            if filled:
                shown = ", ".join(filled[:5]) + (" and more" if len(filled) > 5 else "")
                problems.append(f"Row {line} has no study name but has text in {shown}. Add the study name, "
                                f"or clear the row.")
            continue
        # The study name is the cohort's ID: it names the cohort's folders and its
        # data clean-room nodes, and the clean-room scripts' paths are built from it.
        if re.search(r"\s", name):
            problems.append(f'Row {line}: the study name "{name}" contains a space. A study name is the cohort\'s '
                            f"ID, used in file paths and data clean-room node names, so it cannot contain spaces; "
                            f"use - or _ instead.")
        # Two names that only differ in case or spacing are one study in the graph.
        seen.setdefault(normalize_text(name) or name.lower(), []).append((line, name))
        for col in _EMAIL_COLUMNS:
            cell = str(row.get(col, "")).strip()
            if is_valid_value(cell):  # empty and "Not Applicable" are no address, not a wrong one
                bad = [e.strip() for e in cell.split(";") if e.strip() and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", e.strip())]
                if bad:
                    warnings.append(f"Row {line} ({name}): \"{col}\" holds {', '.join(repr(b) for b in bad)}, "
                                    f"which is not an email address (several addresses are separated by ;). "
                                    f"Data access in Decentriq is granted by these addresses.")
        codes = split_semicolon_list(row.get(ICD10_CODE_COLUMN))
        terms = split_semicolon_list(row.get(ICD10_TERM_COLUMN))
        # Either cell may be empty for a row; codes and terms given together should pair up.
        if codes and terms and len(codes) != len(terms):
            warnings.append(f'Row {line} ({name}): "Morbidity ICD10 Code" has {len(codes)} value(s) and '
                            f'"Morbidity ICD10 Term" has {len(terms)}; they should pair up one to one.')
        parents = str(row.get("part of study", "")).strip()
        if parents and parents.lower() != "nan":
            result.setdefault("_parents", []).append((line, name, [p.strip() for p in parents.split(";") if p.strip()]))

    for rows in seen.values():
        if len(rows) > 1:
            listed = "; ".join(f"row {line} ({name})" for line, name in rows)
            problems.append(f"One study appears in several rows: {listed}. Each study must have exactly one row.")
    result["cohorts"] = [rows[0][1] for rows in seen.values()]
    for line, name, parents in result.pop("_parents", []):
        for parent in parents:
            if (normalize_text(parent) or parent.lower()) not in seen:
                warnings.append(f'Row {line} ({name}): "part of study" names "{parent}", which is not a study in this sheet; '
                                f"no link to it is made.")
    if not result["cohorts"]:
        problems.append("The sheet has no row with a study name, so it holds no cohort.")
    if problems:
        return result

    row_problems: list[str] = []
    g = cohorts_metadata_file_to_graph(filepath, problems=row_problems)
    problems.extend(row_problems)
    if not problems:
        result["graph"] = g
    return result


def _day_first(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%d.%m.%Y %H:%M")


def _sheet_counts(filepath: str) -> dict[str, Any]:
    """Of a stored cohorts spreadsheet: its cohorts (distinct study names, in
    order), and its rows (rows holding any text; one per cohort in a sheet
    that passed the checks)."""
    df = read_cohorts_sheet(filepath)
    if "study name" not in df.columns:
        return {"names": [], "cohorts": 0, "rows": 0}
    names: list[str] = []
    rows = 0
    for _, row in df.iterrows():
        if _row_has_text(df, row):
            rows += 1
        name = _sheet_study_name(row)
        if name:
            names.append(name)
    names = list(dict.fromkeys(names))
    return {"names": names, "cohorts": len(names), "rows": rows}


@router.get(
    "/cohorts-metadata-info",
    name="The cohorts spreadsheet in effect",
)
def cohorts_metadata_info(user: Any = Depends(get_current_user)) -> dict[str, Any]:
    """When the cohorts spreadsheet in effect was uploaded, and how many cohorts
    and rows it has (for the admin page)."""
    if user["email"] not in settings.admins_list:
        raise HTTPException(status_code=403, detail="You need to be admin to perform this action.")
    if not os.path.exists(COHORTS_METADATA_FILEPATH):
        return {"uploaded": None, "cohorts": None, "rows": None, "error": None}
    info: dict[str, Any] = {"uploaded": _day_first(os.path.getmtime(COHORTS_METADATA_FILEPATH)),
                            "cohorts": None, "rows": None, "error": None}
    try:
        counts = _sheet_counts(COHORTS_METADATA_FILEPATH)
        info.update(cohorts=counts["cohorts"], rows=counts["rows"])
    except Exception as e:
        info["error"] = f"The spreadsheet could not be read: {e}"
    return info


@router.post(
    "/upload-cohorts-metadata",
    name="Upload metadata file for all cohorts",
    response_description="Upload result",
)
def upload_cohorts_metadata(
    background_tasks: BackgroundTasks,
    user: Any = Depends(get_current_user),
    cohorts_metadata: UploadFile = File(...),
) -> dict[str, Any]:
    """Replace the cohorts spreadsheet and the studies graph built from it.

    The upload is checked first, in a file of its own: when it has problems
    nothing is replaced and the answer (422) lists every problem with its row.
    Otherwise the previous spreadsheet is kept in previous_cohorts_metadata/,
    the studies graph is replaced, the cohort cache is refreshed in the
    background, and the answer sums up the change: cohorts in the new sheet,
    in the previous one and its date, which were added or removed, and any
    warnings. (A plain def: the work is blocking and runs in the thread pool.)
    """
    if user["email"] not in settings.admins_list:
        raise HTTPException(status_code=403, detail="You need to be admin to perform this action.")

    folder = os.path.dirname(COHORTS_METADATA_FILEPATH)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    incoming = os.path.join(folder, f".iCARE4CVD_Cohorts.upload_{stamp}_{os.getpid()}.xlsx")
    with open(incoming, "wb") as buffer:
        shutil.copyfileobj(cohorts_metadata.file, buffer)

    try:
        check = check_cohorts_sheet(incoming)
        if check["problems"]:
            raise HTTPException(status_code=422, detail={
                "message": (f"The spreadsheet was not uploaded: {len(check['problems'])} problem(s) to fix. "
                            "Nothing was changed."),
                "problems": check["problems"],
                "warnings": check["warnings"],
            })

        # The sheet it replaces: how many cohorts it had, and from when.
        previous: dict[str, Any] = {"cohorts": None, "date": None, "names": []}
        if os.path.exists(COHORTS_METADATA_FILEPATH):
            previous["date"] = _day_first(os.path.getmtime(COHORTS_METADATA_FILEPATH))
            try:
                counts = _sheet_counts(COHORTS_METADATA_FILEPATH)
                previous["names"] = counts["names"]
                previous["cohorts"] = counts["cohorts"]
            except Exception as e:
                logging.warning(f"Previous cohorts spreadsheet could not be read: {e}")

        g = check["graph"]
        # The graph is REPLACED, not appended to: the store call adds triples, so
        # the current studies graph is emptied first (the legacy icare graph too).
        delete_existing_triples(STUDIES_METADATA_GRAPH)
        delete_existing_triples(ICARE["graph/metadata"])
        if not publish_graph_to_endpoint(g):
            # Put the previous studies graph back, so the explorer is not left without one.
            restored = False
            if os.path.exists(COHORTS_METADATA_FILEPATH):
                try:
                    delete_existing_triples(STUDIES_METADATA_GRAPH)
                    restored = publish_graph_to_endpoint(cohorts_metadata_file_to_graph(COHORTS_METADATA_FILEPATH))
                except Exception as e:
                    logging.error(f"Restoring the previous studies graph failed: {e}")
            raise HTTPException(status_code=502, detail={
                "message": ("The spreadsheet is fine, but the triplestore refused the new studies graph "
                            "(see the backend log). Nothing was replaced; "
                            + ("the previous studies graph was put back." if restored
                               else "putting the previous studies graph back failed too: rebuild it from the "
                                    "previous spreadsheet (admin graph rebuild).")),
                "problems": [], "warnings": check["warnings"],
            })

        # Keep the previous sheet, then put the new one in its place.
        if os.path.exists(COHORTS_METADATA_FILEPATH):
            archive = os.path.join(folder, "previous_cohorts_metadata")
            os.makedirs(archive, exist_ok=True)
            old_stamp = datetime.fromtimestamp(os.path.getmtime(COHORTS_METADATA_FILEPATH)).strftime("%Y%m%d_%H%M%S")
            shutil.copy2(COHORTS_METADATA_FILEPATH, os.path.join(archive, f"iCARE4CVD_Cohorts_{old_stamp}.xlsx"))
        os.replace(incoming, COHORTS_METADATA_FILEPATH)
    finally:
        if os.path.exists(incoming):
            os.remove(incoming)

    # Refresh the cache from the Excel file just saved, independent of the
    # triplestore; in the background, so the answer does not wait for it.
    from src.cohort_cache import initialize_cache_from_excel
    background_tasks.add_task(initialize_cache_from_excel, COHORTS_METADATA_FILEPATH, user["email"])
    logging.info("Cache refresh (from Excel source file) scheduled after cohorts metadata update")

    new_names = check["cohorts"]
    old_key = {n.lower(): n for n in previous["names"]}
    new_key = {n.lower(): n for n in new_names}
    added = [n for k, n in new_key.items() if k not in old_key]
    removed = [n for k, n in old_key.items() if k not in new_key]
    with_dictionary = [n for n in removed if os.path.isdir(os.path.join(settings.cohort_folder, n))]

    if previous["cohorts"] is not None:
        summary = (f"Uploaded. The new sheet has {len(new_names)} cohorts; the previous sheet "
                   f"(uploaded {previous['date']}) had {previous['cohorts']}.")
    elif previous["date"]:
        summary = (f"Uploaded. The new sheet has {len(new_names)} cohorts; the previous sheet "
                   f"(uploaded {previous['date']}) could not be read.")
    else:
        summary = f"Uploaded. The new sheet has {len(new_names)} cohorts; there was no previous sheet."
    if added:
        summary += f" Added: {', '.join(added)}."
    if removed:
        summary += f" Removed: {', '.join(removed)}."
    if with_dictionary:
        summary += (f" {', '.join(with_dictionary)} still {'has' if len(with_dictionary) == 1 else 'have'} an uploaded "
                    f"dictionary but will no longer show on the explore page.")
    if check["warnings"]:
        summary += f" {len(check['warnings'])} warning(s) below."
    summary += " The explore page updates in a few minutes."

    return {
        "message": summary,
        "cohorts_in_new_sheet": len(new_names),
        "cohorts_in_previous_sheet": previous["cohorts"],
        "previous_sheet_uploaded": previous["date"],
        "added": added,
        "removed": removed,
        "removed_with_dictionary": with_dictionary,
        "warnings": check["warnings"],
        "triples_count": len(g),
    }


def is_valid_value(value: Any) -> bool:
    """
    Check if a value is valid (not empty and not 'Not Applicable')
    Handles various data types, not just strings.
    """
    # Handle None, empty values, NaN
    if value is None or value == "" or (isinstance(value, float) and math.isnan(value)):
        return False
    
    # Convert to string for text-based checks
    try:
        # Handle numeric values that should be considered valid
        if isinstance(value, (int, float)):
            # Zero is considered valid
            return True
        # Convert to string for text comparison
        str_value = str(value).strip().lower()
        if str_value == "" or str_value == "not applicable" or str_value == "nan":
            return False
        return True
    except:
        # If any error occurs during conversion, consider it invalid
        return False

# The studies_metadata graph. Two layers on the same nodes:
#   - the study-design structure CohortVarLinker reads (study_kg.generate_studies_kg
#     is the reference shape; its queries anchor on the execution's dc:identifier,
#     walk has_member/member_of between study designs, type the design with
#     study_design_class() and the criteria with term_iri()); every class and
#     property comes from CohortVarLinker's term table via OntologyNamespaces /
#     term_iri, so this writer and those queries cannot drift apart;
#   - cohort-level literals the explorer itself needs (CMEO_LOCAL: email for the
#     DCR permissions, institution, studyType, availableDataTypes, ...), plain
#     KG-local predicates with no ontology class.
# kg_queries.cohorts_metadata_query and cohort_cache's email query read it.
def read_cohorts_sheet(filepath: str) -> pd.DataFrame:
    """The "Descriptions" sheet of the cohorts spreadsheet, empty cells as "",
    headers trimmed, inner whitespace collapsed and lower-cased (a stray space or
    a line break in a header cell must not hide a column)."""
    df = pd.read_excel(filepath, sheet_name="Descriptions")
    df = df.fillna("")
    df.columns = [" ".join(str(c).split()).lower() for c in df.columns]
    return df


def cohorts_metadata_file_to_graph(filepath: str, problems: list[str] | None = None) -> Dataset:
    """The studies_metadata graph of the cohorts spreadsheet. A row that cannot be
    turned into triples raises a ValueError naming the row; with `problems`
    given, it is recorded there instead and the remaining rows are still built
    (so every broken row is reported at once)."""
    df = read_cohorts_sheet(filepath)
    g = init_graph()
    metadata_graph = STUDIES_METADATA_GRAPH
    study_designs: dict[str, URIRef] = {}   # normalized study name -> study design node
    parent_studies: dict[str, list[str]] = {}  # normalized study name -> normalized "part of study" names

    for _i, row in df.iterrows():
        cohort_id = _sheet_study_name(row)
        # A row without a study name (a stray note or formatting further down the
        # sheet) is not a study; CohortVarLinker's generate_studies_kg skips it too.
        if not cohort_id or cohort_id.lower() == "nan":
            logging.info(f"Cohorts metadata: row {_i + 2} has no study name, skipped")
            continue
        try:
            print("now processing cohorts' metadata row: ", _i, row)
            # print(cohort_id)
            cohort_uri = get_cohort_uri(cohort_id)
            # Use CMEO ontology: cmeo:study instead of icare:Cohort
            g.add((cohort_uri, RDF.type, CMEO_LOCAL.study, metadata_graph))
            g.add((cohort_uri, DC.identifier, Literal(cohort_id), metadata_graph))
            g.add((cohort_uri, RDFS.label, Literal(cohort_id), metadata_graph))
            # Study design execution - needed for SPARQL query to find organization
            study_design_execution_uri = URIRef(cohort_uri + "/study_design_execution")
            g.add((study_design_execution_uri, RDF.type, OntologyNamespaces.OBI.value.study_design_execution, metadata_graph))
        
            # Institute/Organization - create OBI structure matching study_kg.py
            if is_valid_value(row.get("institute", "")):
                organization_uri = URIRef(cohort_uri + "/institute")
                g.add((organization_uri, RDF.type, OntologyNamespaces.OBI.value.organization, metadata_graph))
                g.add((study_design_execution_uri, OntologyNamespaces.RO.value.has_participant, organization_uri, metadata_graph))
                g.add((organization_uri, OntologyNamespaces.CMEO.value.has_value, Literal(row["institute"], datatype=XSD.string), metadata_graph))
                # Also keep the simple predicate for backward compatibility
                g.add((cohort_uri, CMEO_LOCAL.institution, Literal(row["institute"]), metadata_graph))
            
                # Contact columns: current names first, previous ones as fallback.
                def _col(*names: str) -> str:
                    for name in names:
                        v = row.get(name, "")
                        if is_valid_value(v):
                            return str(v)
                    return ""
                # Data provider (previously "study contact person") - OBI structure matching study_kg.py
                if _col("data provider", "study contact person"):
                    contact_person_name = _col("data provider", "study contact person")
                    contact_uri = URIRef(cohort_uri + "/" + normalize_text(contact_person_name))
                    study_contact_person_role_uri = URIRef(cohort_uri + "/study_contact_person_role")
                
                    # Person entity
                    g.add((contact_uri, RDF.type, OntologyNamespaces.NCBI.value.homo_sapiens, metadata_graph))
                    g.add((organization_uri, OntologyNamespaces.OBI.value.has_member, contact_uri, metadata_graph))
                    g.add((contact_uri, OntologyNamespaces.OBI.value.member_of, organization_uri, metadata_graph))
                    g.add((contact_uri, OntologyNamespaces.CMEO.value.has_value, Literal(contact_person_name, datatype=XSD.string), metadata_graph))
                
                    # Role entity
                    g.add((study_contact_person_role_uri, RDF.type, OntologyNamespaces.CMEO.value.study_contact_person_role, metadata_graph))
                    g.add((contact_uri, OntologyNamespaces.RO.value.has_role, study_contact_person_role_uri, metadata_graph))
                    g.add((study_contact_person_role_uri, OntologyNamespaces.RO.value.role_of, contact_uri, metadata_graph))
                    g.add((study_contact_person_role_uri, OntologyNamespaces.CMEO.value.has_value, Literal(contact_person_name, datatype=XSD.string), metadata_graph))
                
                    # Email entity for contact person
                    if _col("data provider email address", "study contact person email address"):
                        contact_email = _col("data provider email address", "study contact person email address").strip()
                        email_uri = URIRef(study_contact_person_role_uri + "/email_address")
                        g.add((email_uri, RDF.type, OntologyNamespaces.OBI.value.email_address, metadata_graph))
                        g.add((email_uri, OntologyNamespaces.IAO.value.is_about, contact_uri, metadata_graph))
                        g.add((email_uri, OntologyNamespaces.CMEO.value.has_value, Literal(contact_email, datatype=XSD.string), metadata_graph))
                        # Also add to cmeo:email for permissions
                        for email in contact_email.split(";"):
                            g.add((cohort_uri, CMEO_LOCAL.email, Literal(email.strip().lower()), metadata_graph))
            
                # PI (previously "administrator") - OBI structure matching study_kg.py
                if _col("pi", "administrator"):
                    admin_name = _col("pi", "administrator")
                    administrator_person_uri = URIRef(cohort_uri + "/" + normalize_text(admin_name))
                
                    # Person entity
                    g.add((administrator_person_uri, RDF.type, OntologyNamespaces.NCBI.value.homo_sapiens, metadata_graph))
                    g.add((administrator_person_uri, OntologyNamespaces.OBI.value.member_of, organization_uri, metadata_graph))
                    g.add((administrator_person_uri, OntologyNamespaces.CMEO.value.has_value, Literal(admin_name, datatype=XSD.string), metadata_graph))
                
                    # Role entity
                    administrator_role_uri = URIRef(cohort_uri + "/administrator_role")
                    g.add((administrator_role_uri, RDF.type, OntologyNamespaces.CMEO.value.administrator_role, metadata_graph))
                    g.add((administrator_person_uri, OntologyNamespaces.RO.value.has_role, administrator_role_uri, metadata_graph))
                    g.add((administrator_role_uri, OntologyNamespaces.RO.value.role_of, administrator_person_uri, metadata_graph))
                    g.add((administrator_role_uri, OntologyNamespaces.CMEO.value.has_value, Literal(admin_name, datatype=XSD.string), metadata_graph))
                
                    # Email entity for administrator
                    if _col("pi email address", "administrator email address"):
                        admin_email = _col("pi email address", "administrator email address").strip()
                        email_uri = URIRef(administrator_person_uri + "/email_address")
                        g.add((email_uri, RDF.type, OntologyNamespaces.OBI.value.email_address, metadata_graph))
                        g.add((email_uri, OntologyNamespaces.IAO.value.is_about, administrator_person_uri, metadata_graph))
                        g.add((email_uri, OntologyNamespaces.CMEO.value.has_value, Literal(admin_email, datatype=XSD.string), metadata_graph))
                        # Also add to cmeo:email for permissions
                        for email in admin_email.split(";"):
                            g.add((cohort_uri, CMEO_LOCAL.email, Literal(email.strip().lower()), metadata_graph))
            # References
            if is_valid_value(row.get("references", "")):
                for reference in str(row["references"]).split(";"):
                    g.add((cohort_uri, CMEO_LOCAL.references, Literal(reference.strip()), metadata_graph))
                
            # Additional metadata fields
            if is_valid_value(row.get("population location", "")):
                g.add((cohort_uri, CMEO_LOCAL.populationLocation, Literal(row["population location"]), metadata_graph))
            if is_valid_value(row.get("language", "")):
                g.add((cohort_uri, CMEO_LOCAL.language, Literal(row["language"]), metadata_graph))
            if is_valid_value(row.get("frequency of data collection", "")):
                g.add((cohort_uri, CMEO_LOCAL.dataCollectionFrequency, Literal(row["frequency of data collection"]), metadata_graph))
            if is_valid_value(row.get("interventions", "")):
                g.add((cohort_uri, CMEO_LOCAL.interventions, Literal(row["interventions"]), metadata_graph))
            # Oct-2025 column, kept verbatim as a cohort-level literal. The sheet's "data access"
            # and "data available in dec" columns are not stored: DCR profiling is
            # tracked by the explorer itself.
            # Dec-2026 columns, one literal per value (the explore page reads them from the cache).
            for code in split_semicolon_list(row.get(ICD10_CODE_COLUMN)):
                g.add((cohort_uri, CMEO_LOCAL.morbidityIcd10Code, Literal(code), metadata_graph))
            for term in split_semicolon_list(row.get(ICD10_TERM_COLUMN)):
                g.add((cohort_uri, CMEO_LOCAL.morbidityIcd10Term, Literal(term), metadata_graph))
            if is_valid_value(row.get("available data types", "")):
                g.add((cohort_uri, CMEO_LOCAL.availableDataTypes, Literal(str(row["available data types"]).strip()), metadata_graph))
            if is_valid_value(row.get("study type", "")):
                # Split study types on '/' and add each as a separate triple
                study_types = [st.strip() for st in str(row["study type"]).split("/")]
                for study_type in study_types:
                    g.add((cohort_uri, CMEO_LOCAL.cohortType, Literal(study_type), metadata_graph))
            if is_valid_value(row.get("study design", "")):
                g.add((cohort_uri, CMEO_LOCAL.studyType, Literal(row["study design"]), metadata_graph))
            #if is_valid_value(row["Study duration"]):
            #    g.add((cohort_uri, ICARE.studyDuration, Literal(row["Study duration"]), cohorts_graph))
            if is_valid_value(row.get("start date", "")) and is_valid_value(row.get("end date", "")):
                g.add((cohort_uri, CMEO_LOCAL.studyStart, Literal(row["start date"]), metadata_graph))
                g.add((cohort_uri, CMEO_LOCAL.studyEnd, Literal(row["end date"]), metadata_graph))
            if is_valid_value(row.get("number of participants", "")):
                g.add((cohort_uri, CMEO_LOCAL.studyParticipants, Literal(normalize_participants(row["number of participants"])), metadata_graph))
            if is_valid_value(row.get("ongoing", "")):
                g.add((cohort_uri, CMEO_LOCAL.studyOngoing, Literal(row["ongoing"]), metadata_graph))
            #if is_valid_value(row["Patient population"]):
            #    g.add((cohort_uri, CMEO_LOCAL.studyPopulation, Literal(row["Patient population"]), metadata_graph))
            if is_valid_value(row.get("study objective", "")):
                g.add((cohort_uri, CMEO_LOCAL.studyObjective, Literal(row["study objective"]), metadata_graph))
            
            # Handle primary outcome specification
            if "primary outcome specification" in row and is_valid_value(row["primary outcome specification"]):
                g.add((cohort_uri, CMEO_LOCAL.primaryOutcomeSpec, Literal(row["primary outcome specification"]), metadata_graph))
            
            # Handle secondary outcome specification
            if "secondary outcome specification" in row and is_valid_value(row["secondary outcome specification"]):
                g.add((cohort_uri, CMEO_LOCAL.secondaryOutcomeSpec, Literal(row["secondary outcome specification"]), metadata_graph))
            
            # Handle morbidity
            if "morbidity" in row and is_valid_value(row["morbidity"]):
                g.add((cohort_uri, CMEO_LOCAL.morbidity, Literal(row["morbidity"]), metadata_graph))
            
            # Keep original study name for identifier, normalized for URI
            original_study_name = cohort_id
            study_name = normalize_text(original_study_name)
            study_uri = URIRef(CMEO_KG + study_name)
            study_design_execution_uri = URIRef(study_uri + "/study_design_execution")
        
            # Study design execution. The explorer's queries anchor on the study design's
            # dc:identifier (added below); CohortVarLinker's study-context query
            # (query_builder.build_study_context_query) anchors on the execution's, so
            # both carry the spreadsheet spelling of the study name.
            g.add((study_design_execution_uri, RDF.type, OntologyNamespaces.OBI.value.study_design_execution, metadata_graph))
            g.add((study_design_execution_uri, DC.identifier, Literal(original_study_name, datatype=XSD.string), metadata_graph))
        
            # Create study design and protocol structure
            study_design_value = str(row.get("study design", "")).lower().strip() if pd.notna(row.get("study design", "")) else None
            if study_design_value:
                study_design_value = normalize_text(study_design_value)
                study_design_uri = URIRef(study_uri + "/" + study_design_value)
                g.add((study_design_uri, OntologyNamespaces.CMEO.value.has_value, Literal(study_design_value, datatype=XSD.string), metadata_graph))
                g.add((study_design_uri, DC.identifier, Literal(original_study_name, datatype=XSD.string), metadata_graph))
                g.add((study_design_uri, RDF.type, study_design_class(study_design_value), metadata_graph))
                protocol_uri = URIRef(study_uri + "/" + study_design_value + "/protocol")
                g.add((protocol_uri, RDF.type, OntologyNamespaces.OBI.value.protocol, metadata_graph))
                g.add((study_design_uri, OntologyNamespaces.RO.value.has_part, protocol_uri, metadata_graph))
            else:
                study_design_uri = URIRef(study_uri + "/study_design")
                protocol_uri = URIRef(study_uri + "/protocol")
                g.add((protocol_uri, RDF.type, OntologyNamespaces.OBI.value.protocol, metadata_graph))
                g.add((study_design_uri, RDF.type, OntologyNamespaces.OBI.value.study_design, metadata_graph))
                g.add((study_design_uri, OntologyNamespaces.RO.value.has_part, protocol_uri, metadata_graph))
                g.add((study_design_uri, DC.identifier, Literal(original_study_name, datatype=XSD.string), metadata_graph))
            
            g.add((study_design_execution_uri, OntologyNamespaces.RO.value.concretizes, study_design_uri, metadata_graph))
            g.add((study_design_uri, OntologyNamespaces.RO.value.is_concretized_by, study_design_execution_uri, metadata_graph))
        
            # Create study design variable specification
            study_design_variable_specification_uri = URIRef(study_uri + "/study_design_variable_specification")
            g.add((study_design_variable_specification_uri, RDFS.label, Literal("study design variable specification", datatype=XSD.string), metadata_graph))
            g.add((study_design_variable_specification_uri, RDF.type, OntologyNamespaces.CMEO.value.study_design_variable_specification, metadata_graph))
            g.add((protocol_uri, OntologyNamespaces.RO.value.has_part, study_design_variable_specification_uri, metadata_graph))
        
            # Duration of observation (Oct-2025 column), same shape as CohortVarLinker's
            # study_kg.add_study_timing and as the explorer's metadata query reads it.
            if is_valid_value(row.get("duration of observation", "")):
                duration_uri = URIRef(study_design_execution_uri + "/duration_of_observation")
                g.add((duration_uri, RDF.type, OntologyNamespaces.CMEO.value.duration_of_observation, metadata_graph))
                g.add((duration_uri, OntologyNamespaces.IAO.value.is_about, study_design_execution_uri, metadata_graph))
                g.add((duration_uri, OntologyNamespaces.CMEO.value.has_value, Literal(str(row["duration of observation"]).strip().lower(), datatype=XSD.string), metadata_graph))

            # Remembered for the membership links added after the loop.
            study_designs[normalize_text(original_study_name)] = study_design_uri
            if is_valid_value(row.get("part of study", "")):
                parent_studies[normalize_text(original_study_name)] = [
                    normalize_text(p) for p in str(row["part of study"]).split(";") if p.strip()]

            # Process all metadata fields using unified mapping
            g = process_all_metadata_fields(g, row, study_design_execution_uri, study_design_uri, study_uri, protocol_uri, metadata_graph)
        except Exception as e:
            # Reported with the row and study it came from, so the person uploading
            # can find it in the sheet (row 1 is the header).
            message = f"Row {_i + 2} ({cohort_id}): {type(e).__name__}: {e}"
            if problems is None:
                raise ValueError(message) from e
            problems.append(message)
        
    # "Part of study": obi:member_of / obi:has_member between the two study design
    # nodes, which is what CohortVarLinker's get_member_studies() walks to treat a
    # sub-study and its parent as one family (same-family pairs are not mapped).
    # Linked only when the parent is a row of the same spreadsheet.
    for child, parents in parent_studies.items():
        for parent in parents:
            if parent in study_designs and parent != child:
                g.add((study_designs[child], OntologyNamespaces.OBI.value.member_of, study_designs[parent], metadata_graph))
                g.add((study_designs[parent], OntologyNamespaces.OBI.value.has_member, study_designs[child], metadata_graph))
            else:
                print(f"⚠️ {child}: 'part of study' {parent!r} is not a study in the spreadsheet; no membership link")

    print(f"✅ Cohorts metadata graph created with {len(g)} triples")
    return g


def process_all_metadata_fields(g: Graph, row: pd.Series, study_design_execution_uri: URIRef, 
                               study_design_uri: URIRef, study_uri: URIRef, protocol_uri: URIRef, 
                               metadata_graph: URIRef) -> Graph:
    """Process ALL metadata fields using unified mapping to eliminate code repetition"""
    
    # Simplified field mapping - only essential info, rest is derived
    # Using OntologyNamespaces enum consistently with study_kg.py
    field_config = {
        # Direct properties (no entity creation)
        "language": "direct_property",
        
        # Entity fields - minimal config, smart defaults
        "study type": {"ns": "SIO", "type": "descriptor", "target": "study_design", "rel": "is_about", "rel_ns": "IAO", "use_rdfs_label": True},
        "study objective": {"ns": "OBI", "type": "objective_specification", "target": "protocol"},
        "number of participants": {"ns": "CMEO", "type": "number_of_participants", "target": "protocol", "label": True},
        "start date": {"ns": "CMEO", "type": "start_time", "target": "execution", "rel": "has_time_stamp", "rel_ns": "IAO"},
        "end date": {"ns": "CMEO", "type": "end_time", "target": "execution", "rel": "has_time_stamp", "rel_ns": "IAO"},
        "ongoing": {"ns": "SIO", "type": "ongoing", "target": "execution", "rel": "is_about", "rel_ns": "IAO", "datatype": "boolean"},
        # NOTE: age distribution, population location, and morbidity handled in handle_special_fields (need output_population structure)
        # "age distribution": {"ns": "OBI", "type": "age_distribution", "target": "execution", "label": True},
        # "population location": {"ns": "BFO", "type": "site", "target": "execution"},
        "institute": {"ns": "OBI", "type": "organization", "target": "execution", "rel": "has_participant"},
        # Note: primary/secondary outcome specifications, morbidity, age distribution, population location handled in handle_special_fields (need nested structure)
        # "morbidity": {"ns": "OBI", "type": "morbidity", "target": "protocol"},
        "administrator": {"ns": "NCBI", "type": "homo_sapiens", "target": "execution", "rel": "has_participant"},
        "study contact person": {"ns": "NCBI", "type": "homo_sapiens", "target": "execution", "rel": "has_participant"},
        # Current spreadsheet names of the same two people
        "pi": {"ns": "NCBI", "type": "homo_sapiens", "target": "execution", "rel": "has_participant"},
        "data provider": {"ns": "NCBI", "type": "homo_sapiens", "target": "execution", "rel": "has_participant"},
        # Additional fields to match CohortVarLinker
        "frequency of data collection": {"ns": "CMEO", "type": "timeline_specification", "target": "protocol"},
        "interventions": {"ns": "CMEO", "type": "intervention_specification", "target": "protocol", "label": True},
    }
    
    # Smart defaults and derivation logic
    def get_subject_uri(target):
        targets = {"execution": study_design_execution_uri, "protocol": protocol_uri, "study_design": study_design_uri}
        return targets[target]
    
    def get_uri_suffix(field_name):
        # Special case mappings to match CohortVarLinker URIs
        uri_mappings = {
            "study type": "/descriptor",  # Must match CohortVarLinker
            "frequency of data collection": "/timeline_specification",  # Must match CohortVarLinker
            "interventions": "/intervention",  # Must match CohortVarLinker (singular!)
        }
        if field_name in uri_mappings:
            return uri_mappings[field_name]
        return "/" + field_name.replace(" ", "_")
    
    def get_default_relationship(rdf_type):
        return "has_part"  # Most common default
    
    # Process all fields using simplified mapping with smart defaults
    for excel_field, config in field_config.items():
        # A column the spreadsheet does not have is skipped (the Oct-2025 format
        # dropped "administrator" and "study contact person" for "pi" and "data
        # provider"; row[...] on a missing column raised KeyError). An empty cell
        # is still written as before: the explorer's metadata query needs the
        # descriptor and dc:language nodes to exist even when they are empty.
        if excel_field not in row or pd.isna(row[excel_field]):
            continue
            
        # Handle direct properties
        if config == "direct_property":
            if excel_field == "language":
                value = str(row[excel_field]).lower().strip()
                g.add((study_design_execution_uri, DC.language, Literal(value, datatype=XSD.string), metadata_graph))
            continue
            
        # Process value with smart defaults
        if config.get("datatype") == "boolean":
            value = True if str(row[excel_field]).lower().strip() == "yes" else False
            datatype = XSD.boolean
        else:
            value = str(row[excel_field]).strip()
            datatype = XSD.string
            
        # Create entity with derived properties
        rdf_type = config["type"]
        subject_uri = get_subject_uri(config["target"])
        uri_suffix = get_uri_suffix(excel_field)
        relationship = config.get("rel", get_default_relationship(rdf_type))

        # Add RDF triples. The class and the relation come from CohortVarLinker's
        # term table (the "ns" / "rel_ns" of the config only document which
        # ontology the name belongs to; term_iri knows the IRI).
        entity_uri = URIRef(study_uri + uri_suffix)
        g.add((entity_uri, RDF.type, term_iri(rdf_type), metadata_graph))

        # Add relationship
        g.add((subject_uri, term_iri(relationship), entity_uri, metadata_graph))
            
        # Add label if specified
        if config.get("label"):
            g.add((entity_uri, RDFS.label, Literal(excel_field, datatype=XSD.string), metadata_graph))
            
        # Add rdfs:label with the value itself (for query compatibility)
        if config.get("use_rdfs_label"):
            g.add((entity_uri, RDFS.label, Literal(value, datatype=XSD.string), metadata_graph))
            
        # Add value
        g.add((entity_uri, OntologyNamespaces.CMEO.value.has_value, Literal(value, datatype=datatype), metadata_graph))
    
    # Handle special cases that need custom logic
    g = handle_special_fields(g, row, study_design_execution_uri, study_uri, protocol_uri, metadata_graph)
    return g


def handle_special_fields(g: Graph, row: pd.Series, study_design_execution_uri: URIRef,
                         study_uri: URIRef, protocol_uri: URIRef, metadata_graph: URIRef) -> Graph:
    """Handle only the truly special cases that can't be mapped generically"""
    
    # Create eligibility criterion container (matches study_kg.py structure)
    eligibility_criterion_uri = URIRef(study_uri + "/eligibility_criterion")
    g.add((eligibility_criterion_uri, RDF.type, OntologyNamespaces.OBI.value.eligibility_criterion, metadata_graph))
    g.add((protocol_uri, OntologyNamespaces.RO.value.has_part, eligibility_criterion_uri, metadata_graph))
    
    # Create enrollment and population entities (matches study_kg.py and query expectations)
    human_subject_enrollment = URIRef(study_uri + "/human_subject_enrollment")
    g.add((human_subject_enrollment, RDF.type, OntologyNamespaces.CMEO.value.human_subject_enrollment, metadata_graph))
    g.add((eligibility_criterion_uri, OntologyNamespaces.RO.value.is_concretized_by, human_subject_enrollment, metadata_graph))
    
    input_population_uri = URIRef(study_uri + "/input_population")
    g.add((input_population_uri, RDF.type, OntologyNamespaces.OBI.value.population, metadata_graph))
    g.add((human_subject_enrollment, OntologyNamespaces.RO.value.has_input, input_population_uri, metadata_graph))
    
    output_population_uri = URIRef(study_uri + "/output_population")
    g.add((output_population_uri, RDF.type, OntologyNamespaces.OBI.value.population, metadata_graph))
    g.add((human_subject_enrollment, OntologyNamespaces.RO.value.has_output, output_population_uri, metadata_graph))
    
    # Handle Mixed Sex field with male/female percentage parsing and as characteristic of output population
    if pd.notna(row.get("mixed sex", "")):
        mixed_sex_value = str(row["mixed sex"])
        male_percentage = None
        female_percentage = None
        
        # Add mixed sex quality of output population (matches study_kg.py)
        mixed_sex_quality = URIRef(study_uri + "/mixed_sex")
        g.add((mixed_sex_quality, RDF.type, OntologyNamespaces.OBI.value.mixed_sex, metadata_graph))
        g.add((output_population_uri, OntologyNamespaces.RO.value.has_characteristic, mixed_sex_quality, metadata_graph))
        g.add((mixed_sex_quality, RDFS.label, Literal("mixed sex", datatype=XSD.string), metadata_graph))
        g.add((mixed_sex_quality, OntologyNamespaces.CMEO.value.has_value, Literal(mixed_sex_value, datatype=XSD.string), metadata_graph))
        
        # Parse percentages from mixed sex field - handles multiple formats:
        # "50% male; 50% female", "male 50%; female 50%", "44% male and 56% female"
        # "male 48.5% and female 51.5%", "male 0.49 and female 0.51"
        parts = mixed_sex_value.split(";") if ";" in mixed_sex_value else mixed_sex_value.split("and") if "and" in mixed_sex_value else [mixed_sex_value]
        
        for part in parts:
            part = part.strip().lower().replace(",", ".")
            # Extract number (including decimals)
            number_match = re.search(r'(\d+\.?\d*)', part)
            if number_match:
                try:
                    value = float(number_match.group(1))
                    # Convert decimal format (0.49) to percentage (49%)
                    if value < 1.0 and value > 0:
                        value = value * 100
                    # Round to nearest integer
                    value = round(value)
                    
                    if "male" in part and "female" not in part:
                        male_percentage = value
                    elif "female" in part:
                        female_percentage = value
                except ValueError:
                    continue
        
        # Add parsed percentages to graph (for frontend display)
        if male_percentage is not None:
            male_percentage_uri = URIRef(study_uri + "/male_percentage")
            g.add((male_percentage_uri, RDF.type, CMEO_LOCAL.male_percentage, metadata_graph))
            g.add((eligibility_criterion_uri, OntologyNamespaces.RO.value.has_part, male_percentage_uri, metadata_graph))
            g.add((male_percentage_uri, OntologyNamespaces.CMEO.value.has_value, Literal(male_percentage, datatype=XSD.float), metadata_graph))
            
        if female_percentage is not None:
            female_percentage_uri = URIRef(study_uri + "/female_percentage")
            g.add((female_percentage_uri, RDF.type, CMEO_LOCAL.female_percentage, metadata_graph))
            g.add((eligibility_criterion_uri, OntologyNamespaces.RO.value.has_part, female_percentage_uri, metadata_graph))
            g.add((female_percentage_uri, OntologyNamespaces.CMEO.value.has_value, Literal(female_percentage, datatype=XSD.float), metadata_graph))
        
        print(f"Mixed Sex parsing for {row.get('study name', 'unknown')}: '{mixed_sex_value}' → Male: {male_percentage}, Female: {female_percentage}")
    
    # Handle morbidity as characteristic of output population (matches query expectations)
    if pd.notna(row.get("morbidity", "")):
        morbidities = str(row["morbidity"]).lower().split(";") if ";" in str(row["morbidity"]) else [str(row["morbidity"]).lower()]
        for morbidity in morbidities:
            morbidity = morbidity.strip()
            if morbidity and normalize_text(morbidity):
                dynamic_morbidity_uri = URIRef(output_population_uri + "/morbidity/" + normalize_text(morbidity))
                g.add((output_population_uri, OntologyNamespaces.RO.value.has_characteristic, dynamic_morbidity_uri, metadata_graph))
                g.add((dynamic_morbidity_uri, OntologyNamespaces.RO.value.is_characteristic_of, output_population_uri, metadata_graph))
                g.add((dynamic_morbidity_uri, RDF.type, OntologyNamespaces.OBI.value.morbidity, metadata_graph))
                g.add((dynamic_morbidity_uri, RDFS.label, Literal(morbidity, datatype=XSD.string), metadata_graph))
                g.add((dynamic_morbidity_uri, OntologyNamespaces.CMEO.value.has_value, Literal(morbidity, datatype=XSD.string), metadata_graph))
    
    # Handle age distribution as characteristic of output population (matches query expectations)
    if pd.notna(row.get("age distribution", "")):
        age_dist_value = str(row["age distribution"])
        age_quality = URIRef(study_uri + "/age_distribution")
        g.add((age_quality, RDF.type, OntologyNamespaces.OBI.value.age_distribution, metadata_graph))
        g.add((output_population_uri, OntologyNamespaces.RO.value.has_characteristic, age_quality, metadata_graph))
        g.add((age_quality, RDFS.label, Literal("age distribution", datatype=XSD.string), metadata_graph))
        g.add((age_quality, OntologyNamespaces.CMEO.value.has_value, Literal(age_dist_value, datatype=XSD.string), metadata_graph))
        
        # Parse age distribution: "18-39: 25%; 40-64: 50%; 65+: 25%"
        age_groups = {}
        parts = age_dist_value.split(";")
        for part in parts:
            part = part.strip()
            # Match patterns like "18-39: 25%" or "65+: 25%"
            match = re.search(r'([\d\-+]+)\s*:\s*(\d+\.?\d*)\s*%?', part)
            if match:
                age_range = match.group(1).strip()
                percentage = round(float(match.group(2)))
                age_groups[age_range] = percentage
                
                # Add each age group to the graph
                age_group_uri = URIRef(study_uri + f"/age_group_{age_range.replace('+', 'plus').replace('-', '_')}")
                g.add((age_group_uri, RDF.type, CMEO_LOCAL.age_group, metadata_graph))
                g.add((age_quality, OntologyNamespaces.RO.value.has_part, age_group_uri, metadata_graph))
                g.add((age_group_uri, RDFS.label, Literal(age_range, datatype=XSD.string), metadata_graph))
                g.add((age_group_uri, OntologyNamespaces.CMEO.value.has_value, Literal(percentage, datatype=XSD.float), metadata_graph))
        
        if age_groups:
            print(f"Age Distribution parsing for {row.get('study name', 'unknown')}: '{age_dist_value}' → {age_groups}")
    
    # Handle population location with site pointing to output population (matches query expectations)
    if pd.notna(row.get("population location", "")):
        site_uri = URIRef(output_population_uri + "/site")
        g.add((site_uri, RDF.type, OntologyNamespaces.BFO.value.site, metadata_graph))
        g.add((site_uri, OntologyNamespaces.IAO.value.is_about, output_population_uri, metadata_graph))
        g.add((site_uri, OntologyNamespaces.CMEO.value.has_value, Literal(str(row["population location"]), datatype=XSD.string), metadata_graph))
    
    # Handle outcome specifications with nested structure required by SPARQL query
    # Query expects: protocol -> outcome_specification -> primary/secondary_outcome_specification
    # URIs must match CohortVarLinker: /primary_outcome_specification (not /primary_outcome_spec)
    has_primary = pd.notna(row.get("primary outcome specification", ""))
    has_secondary = pd.notna(row.get("secondary outcome specification", ""))
    
    if has_primary or has_secondary:
        # Create the parent outcome_specification entity
        outcome_spec_uri = URIRef(study_uri + "/outcome_specification")
        g.add((outcome_spec_uri, RDF.type, OntologyNamespaces.CMEO.value.outcome_specification, metadata_graph))
        g.add((protocol_uri, OntologyNamespaces.RO.value.has_part, outcome_spec_uri, metadata_graph))
        g.add((outcome_spec_uri, RDFS.label, Literal("outcome specification", datatype=XSD.string), metadata_graph))
        
        # Add primary outcome specification - split by semicolon like CohortVarLinker
        if has_primary:
            primary_values = str(row["primary outcome specification"]).lower().split(';') if pd.notna(row["primary outcome specification"]) else []
            for primary_value in primary_values:
                primary_value = primary_value.strip()
                if primary_value:  # Skip empty values
                    # URI matches CohortVarLinker: /primary_outcome_specification
                    primary_uri = URIRef(study_uri + "/primary_outcome_specification")
                    g.add((primary_uri, RDF.type, OntologyNamespaces.CMEO.value.primary_outcome_specification, metadata_graph))
                    g.add((primary_uri, RDFS.label, Literal("primary outcome specification", datatype=XSD.string), metadata_graph))
                    g.add((outcome_spec_uri, OntologyNamespaces.RO.value.has_part, primary_uri, metadata_graph))
                    g.add((primary_uri, OntologyNamespaces.CMEO.value.has_value, Literal(primary_value, datatype=XSD.string), metadata_graph))
        
        # Add secondary outcome specification - split by semicolon like CohortVarLinker
        if has_secondary:
            secondary_values = str(row["secondary outcome specification"]).lower().split(';') if pd.notna(row["secondary outcome specification"]) else []
            for secondary_value in secondary_values:
                secondary_value = secondary_value.strip()
                if secondary_value:  # Skip empty values
                    # URI matches CohortVarLinker: /secondary_outcome_specification
                    secondary_uri = URIRef(study_uri + "/secondary_outcome_specification")
                    g.add((secondary_uri, RDF.type, OntologyNamespaces.CMEO.value.secondary_outcome_specification, metadata_graph))
                    g.add((secondary_uri, RDFS.label, Literal("secondary outcome specification", datatype=XSD.string), metadata_graph))
                    g.add((outcome_spec_uri, OntologyNamespaces.RO.value.has_part, secondary_uri, metadata_graph))
                    g.add((secondary_uri, OntologyNamespaces.CMEO.value.has_value, Literal(secondary_value, datatype=XSD.string), metadata_graph))
    
    # Handle inclusion criteria - matches CohortVarLinker implementation
    inclusion_criteria_columns = [col for col in row.index if "inclusion criterion" in col.lower()]
    if inclusion_criteria_columns:
        # Create inclusion criterion container
        inclusion_criterion_uri = URIRef(study_uri + "/inclusion_criterion")
        g.add((inclusion_criterion_uri, RDF.type, OntologyNamespaces.OBI.value.inclusion_criterion, metadata_graph))
        g.add((inclusion_criterion_uri, OntologyNamespaces.RO.value.part_of, eligibility_criterion_uri, metadata_graph))
        g.add((eligibility_criterion_uri, OntologyNamespaces.RO.value.has_part, inclusion_criterion_uri, metadata_graph))
        
        for col in inclusion_criteria_columns:
            inclusion_criterion_name = normalize_text(col)
            row_value = str(row[col]).lower().strip() if pd.notna(row[col]) else ""
            if row_value == "not applicable" or row_value == "" or row_value is None:
                continue
            
            # Special handling for age-related inclusion criteria (matches study_kg.py)
            if "age" in inclusion_criterion_name:
                g = add_age_group_inclusion_criterion(g, study_uri, inclusion_criterion_uri, metadata_graph, row[col])
            else:
                # Create dynamic type for this specific inclusion criterion
                dynamic_inclusion_criterion_type = term_iri(inclusion_criterion_name, warn=False)
                
                # Split by semicolon for multiple values
                inc_all_values = row_value.split(";") if row_value else []
                for inclusion_criteria_value in inc_all_values:
                    inclusion_criteria_value = inclusion_criteria_value.strip()
                    if inclusion_criteria_value:
                        col_inclusion_criteria_uri = URIRef(study_uri + "/" + inclusion_criterion_name)
                        g.add((col_inclusion_criteria_uri, RDF.type, dynamic_inclusion_criterion_type, metadata_graph))
                        g.add((col_inclusion_criteria_uri, OntologyNamespaces.RO.value.part_of, inclusion_criterion_uri, metadata_graph))
                        g.add((inclusion_criterion_uri, OntologyNamespaces.RO.value.has_part, col_inclusion_criteria_uri, metadata_graph))
                        g.add((col_inclusion_criteria_uri, RDFS.label, Literal(col, datatype=XSD.string), metadata_graph))
                        g.add((col_inclusion_criteria_uri, OntologyNamespaces.CMEO.value.has_value, Literal(inclusion_criteria_value, datatype=XSD.string), metadata_graph))
    
    # Handle exclusion criteria - matches CohortVarLinker implementation
    exclusion_criteria_columns = [col for col in row.index if "exclusion criterion" in col.lower()]
    if exclusion_criteria_columns:
        # Create exclusion criterion container
        exclusion_criterion_uri = URIRef(study_uri + "/exclusion_criterion")
        g.add((exclusion_criterion_uri, RDF.type, OntologyNamespaces.OBI.value.exclusion_criterion, metadata_graph))
        g.add((exclusion_criterion_uri, OntologyNamespaces.RO.value.part_of, eligibility_criterion_uri, metadata_graph))
        g.add((eligibility_criterion_uri, OntologyNamespaces.RO.value.has_part, exclusion_criterion_uri, metadata_graph))
        
        for col in exclusion_criteria_columns:
            exclusion_criterion_name = normalize_text(col)
            row_value = str(row[col]).lower().strip() if pd.notna(row[col]) else ""
            if row_value == "not applicable" or row_value == "" or row_value is None:
                continue
            
            # Create dynamic type for this specific exclusion criterion
            dynamic_exclusion_criterion_type = term_iri(exclusion_criterion_name, warn=False)
            
            # Split by semicolon for multiple values
            exc_all_values = row_value.split(";") if row_value else []
            for exclusion_criteria_value in exc_all_values:
                exclusion_criteria_value = exclusion_criteria_value.strip()
                if exclusion_criteria_value:
                    col_exclusion_criteria_uri = URIRef(study_uri + "/" + exclusion_criterion_name)
                    g.add((col_exclusion_criteria_uri, RDF.type, dynamic_exclusion_criterion_type, metadata_graph))
                    g.add((col_exclusion_criteria_uri, OntologyNamespaces.RO.value.part_of, exclusion_criterion_uri, metadata_graph))
                    g.add((exclusion_criterion_uri, OntologyNamespaces.RO.value.has_part, col_exclusion_criteria_uri, metadata_graph))
                    g.add((col_exclusion_criteria_uri, RDFS.label, Literal(col, datatype=XSD.string), metadata_graph))
                    g.add((col_exclusion_criteria_uri, OntologyNamespaces.CMEO.value.has_value, Literal(exclusion_criteria_value, datatype=XSD.string), metadata_graph))
    
    return g


def add_age_group_inclusion_criterion(g: Graph, study_uri: URIRef, inclusion_criterion_uri: URIRef, 
                                      metadata_graph: URIRef, inclusion_criteria_value: str) -> Graph:
    """
    Add age group inclusion criterion with min/max age value specifications.
    Matches study_kg.py implementation.
    """
    if pd.isna(inclusion_criteria_value):
        return g
    inclusion_criteria_value = str(inclusion_criteria_value)  # a bare number such as 18 is a cell too
    
    age_group_inclusion_criterion_uri = URIRef(study_uri + "/age_group_inclusion_criterion")
    g.add((age_group_inclusion_criterion_uri, RDF.type, OntologyNamespaces.CMEO.value.age_group_inclusion_criterion, metadata_graph))
    g.add((inclusion_criterion_uri, OntologyNamespaces.RO.value.has_part, age_group_inclusion_criterion_uri, metadata_graph))
    g.add((age_group_inclusion_criterion_uri, OntologyNamespaces.RO.value.part_of, inclusion_criterion_uri, metadata_graph))
    g.add((age_group_inclusion_criterion_uri, RDFS.label, Literal("age group inclusion criterion", datatype=XSD.string), metadata_graph))
    g.add((age_group_inclusion_criterion_uri, OntologyNamespaces.CMEO.value.has_value, Literal(inclusion_criteria_value, datatype=XSD.string), metadata_graph))
    
    # Extract age range using the utility function
    agic_value_ranges = extract_age_range(inclusion_criteria_value)
    if agic_value_ranges:
        min_age, max_age = agic_value_ranges
        
        if min_age is not None:
            min_age = float(min_age)
            min_age_value_specification = URIRef(age_group_inclusion_criterion_uri + "/minimum_age_value_specification")
            g.add((min_age_value_specification, RDF.type, OntologyNamespaces.OBI.value.minimum_age_value_specification, metadata_graph))
            g.add((min_age_value_specification, OntologyNamespaces.CMEO.value.has_value, Literal(min_age, datatype=XSD.float), metadata_graph))
            g.add((age_group_inclusion_criterion_uri, OntologyNamespaces.RO.value.has_part, min_age_value_specification, metadata_graph))
        
        if max_age is not None:
            max_age = float(max_age)
            max_age_value_specification = URIRef(age_group_inclusion_criterion_uri + "/maximum_age_value_specification")
            g.add((max_age_value_specification, RDF.type, OntologyNamespaces.OBI.value.maximum_age_value_specification, metadata_graph))
            g.add((age_group_inclusion_criterion_uri, OntologyNamespaces.RO.value.has_part, max_age_value_specification, metadata_graph))
            g.add((max_age_value_specification, OntologyNamespaces.CMEO.value.has_value, Literal(max_age, datatype=XSD.float), metadata_graph))
    
    return g


def init_triplestore():
    """Initialize triplestore with the OMOP CDM ontology and the iCARE4CVD cohorts metadata."""
    import fcntl
    import time
    
    # Use file-based locking to ensure only one worker initializes the triplestore
    # Ensure data folder exists first
    os.makedirs(settings.data_folder, exist_ok=True)
    lock_file_path = os.path.join(settings.data_folder, "triplestore_init.lock")
    
    try:
        with open(lock_file_path, "w") as lock_file:
            # Try to acquire exclusive lock (non-blocking)
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                print(f"🔒 Worker {os.getpid()} acquired initialization lock")
            except BlockingIOError:
                print(f"⏳ Worker {os.getpid()} waiting for initialization to complete by another worker...")
                # Another worker is initializing: wait until it is done (it holds
                # the lock until the cache is built and saved), then read the
                # cache it wrote. Each waiting worker used to rebuild the whole
                # cache from the Excel and CSV files itself, deleting and
                # rewriting the shared file: with 8 workers that was 8 rebuilds,
                # and each rewrite made every other worker reload on its next
                # request, so the explore page was slow after every restart.
                from src.cohort_cache import initialize_cache_from_source_files, load_cache_from_disk
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                if load_cache_from_disk():
                    print(f"✅ Worker {os.getpid()} cache loaded from disk")
                else:
                    initialize_cache_from_source_files(settings.admins_list[0])
                    print(f"✅ Worker {os.getpid()} cache initialized from source files")
                return
            
            # If we reach here, we have the lock and should proceed with initialization
            print("Clearing cohort cache before initialization...")
            clear_cache()
            
            # Continue with the rest of the initialization logic...
            _perform_triplestore_initialization()
            
    except Exception as e:
        print(f"❌ Error during triplestore initialization: {e}")
        print("⚠️  Falling back to cache initialization from source files (no triplestore)...")
        try:
            from src.cohort_cache import initialize_cache_from_source_files
            admin_email = settings.admins_list[0] if settings.admins_list else None
            initialize_cache_from_source_files(admin_email)
            print("✅ Cache initialized from source files despite triplestore error")
        except Exception as cache_err:
            print(f"❌ Cache fallback also failed: {cache_err}")
            raise
    finally:
        # Clean up lock file
        if os.path.exists(lock_file_path):
            os.remove(lock_file_path)


def _perform_triplestore_initialization():
    """Perform the actual triplestore initialization logic."""
    import time
    
    # Check multiple times if triples exist to ensure we don't have race conditions
    triplestore_initialized = False
    for _ in range(3):
        if run_query("ASK WHERE { GRAPH ?g {?s ?p ?o .} }")["boolean"]:
            print("⏩ Triplestore already contains data. Skipping triplestore initialization.")
            triplestore_initialized = True
            break
        time.sleep(0.5)  # Small delay between checks
    
    # Generate metadata issues report (runs on every startup).
    # Use the synchronous httpx.Client here rather than AsyncClient + asyncio.run(),
    # because init_triplestore() may be invoked from inside a running event loop
    # (e.g. when the ASGI server imports src.main with a loop already started),
    # in which case asyncio.run() raises "cannot be called from a running event
    # loop" and the coroutine is never awaited. Sync httpx works in both cases.
    print("Generating metadata issues report...")
    try:
        import httpx

        with httpx.Client() as client:
            response = client.post(
                "http://localhost:3000/metadata-syntax-issues-report",
                timeout=60.0,
            )

        # Extract summary info from response headers
        filename = response.headers.get('content-disposition', '').split('filename=')[-1].strip('"')
        total_cohorts = response.headers.get('X-Total-Cohorts', 'N/A')
        cohorts_with_errors = response.headers.get('X-Cohorts-With-Errors', 'N/A')
        cohorts_without_dict = response.headers.get('X-Cohorts-Without-Dict', 'N/A')

        print(f"✅ Metadata issues report generated: {filename}")
        print(f"   Total cohorts: {total_cohorts}")
        print(f"   Cohorts with errors: {cohorts_with_errors}")
        print(f"   Cohorts without dictionary: {cohorts_without_dict}")
    except Exception as e:
        print(f"⚠️  Failed to generate metadata issues report: {e}")
    
    # If triplestore is already initialized, initialize cache directly from Excel and return
    if triplestore_initialized:
        from src.cohort_cache import initialize_cache_from_excel
        print("Initializing cache directly from Excel file...")
        admin_email = settings.admins_list[0]
        initialize_cache_from_excel(COHORTS_METADATA_FILEPATH, admin_email)
        print("✅ Cohort cache initialization complete (from Excel).")
        return
    
    # Otherwise, continue with triplestore initialization
    # First, load cohorts metadata to establish basic cohort entities
    print("Loading cohorts metadata file to triplestore...")
    g = cohorts_metadata_file_to_graph(COHORTS_METADATA_FILEPATH)
    
    # Delete existing triples for cohorts metadata before publishing new ones
    # (the studies graph itself; the legacy icare graph for stores that still carry one)
    delete_existing_triples(STUDIES_METADATA_GRAPH)
    delete_existing_triples(URIRef("https://w3id.org/icare4cvd/cohorts"))

    if publish_graph_to_endpoint(g):
        print(f"🪪 Triplestore initialization: added {len(g)} triples for the cohorts metadata.")
    else:
        print("❌ Failed to publish cohort metadata to triplestore.")
        return
    
    # Then, load cohorts data dictionaries to add variables to the established cohorts
    print("Now loading cohort data dictionaries to add variables to the established cohorts...")
    for folder in os.listdir(os.path.join(settings.data_folder, "cohorts")):
        folder_path = os.path.join(settings.data_folder, "cohorts", folder)
        if os.path.isdir(folder_path):
            try:
                #Note (August 2025): we now find the latest version of a data dictionary instead of processing all
                #for file in glob.glob(os.path.join(folder_path, "*_datadictionary.*")):
                latest_dict_file = get_latest_datadictionary(folder_path)
                if latest_dict_file:
                    print(f"Using latest datadictionary file for {folder}: {os.path.basename(latest_dict_file)}, date: {os.path.getmtime(latest_dict_file)}")
                    g = load_cohort_dict_file(latest_dict_file, folder, source="init_triplestore")
                    
                    # Check if graph is empty (indicates processing failure)
                    if len(g) == 0:
                        print(f"❌ Failed to process dictionary for cohort {folder} - graph is empty. Check logs above for details.")
                        continue
                    
                    # Delete existing triples for this cohort before publishing new ones
                    # This ensures we don't have duplicate or conflicting triples
                    delete_existing_triples(get_cohort_uri(folder))
                    # g.serialize(f"{settings.data_folder}/cohort_explorer_triplestore.trig", format="trig")
                    if publish_graph_to_endpoint(g):
                        print(f"💾 Triplestore initialization: added {len(g)} triples for cohort {folder}.")
                        from src.mapping_maintenance import record_graph_published
                        record_graph_published(folder, len(g))
                    else:
                        print(f"❌ Failed to publish graph to triplestore for cohort {folder}")
                else:
                    print(f"No datadictionary file found for cohort {folder}.")
            except HTTPException as http_exc:
                print(f"❌ SKIPPING cohort {folder} - HTTPException: {http_exc.detail}")
                logging.error(f"Failed to process cohort {folder} during init: {http_exc.detail}")
            except Exception as e:
                print(f"❌ SKIPPING cohort {folder} - Unexpected error: {str(e)}")
                logging.error(f"Failed to process cohort {folder} during init: {str(e)}", exc_info=True)
        else:
            print(f"No datadictionary file found for cohort {folder}.")
    
    print("✅ Triplestore initialization complete!")
    
    # Initialize the cache directly from Excel file (bypassing triplestore for cache building)
    # This ensures gender and age distribution data is correctly parsed and cached
    from src.cohort_cache import initialize_cache_from_excel
    print("Initializing cache directly from Excel file...")
    admin_email = settings.admins_list[0]
    initialize_cache_from_excel(COHORTS_METADATA_FILEPATH, admin_email)
    print("✅ Cohort cache initialization complete (from Excel).")