"""
Module for managing a cohort cache to speed up cohort loading by bypassing the triple store.
This provides a parallel structure to the RDF graph for faster data access.
"""
import json
import logging
import glob
import os
from datetime import datetime
import re
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

from src.config import settings
from src.models import Cohort, CohortVariable, VariableCategory
from rdflib import Dataset, URIRef


# "Number of participants" is always an integer, but the spreadsheet writes it
# in several ways: 6450, "6.450" / "6,450" (thousands separators, the dot being
# the European convention), or 6.45 when an English-locale Excel read "6.450"
# as a decimal number and dropped the trailing zero. Free text ("73883 total
# participants; ...") is kept as written.
_GROUPED_INT = re.compile(r"^\d{1,3}(?:[.,\s]\d{3})+$")


def normalize_participants(raw: Any) -> str:
    """The participant count as a plain integer string when the cell holds only
    a number; otherwise the cell text, trimmed ("" for empty / NaN)."""
    if raw is None or (isinstance(raw, float) and raw != raw):
        return ""
    if isinstance(raw, bool):
        return str(raw)
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, float):
        if raw.is_integer():
            return str(int(raw))
        whole, _, frac = repr(raw).partition(".")
        # 6.45 was "6.450": a dot followed by at most three digits was a
        # thousands separator. Longer fractions are not a count; keep them.
        if whole.isdigit() and frac.isdigit() and len(frac) <= 3:
            return str(int(whole + frac.ljust(3, "0")))
        return str(raw)
    text = str(raw).strip()
    if _GROUPED_INT.match(text):
        return re.sub(r"[.,\s]", "", text)
    return text


def _extract_number(text: str) -> Optional[float]:
    """Extract the first number (including decimals) from a string without using regex."""
    num_str = ""
    found_digit = False
    found_decimal = False
    for char in text:
        if char.isdigit():
            num_str += char
            found_digit = True
        elif char == '.' and found_digit and not found_decimal:
            num_str += char
            found_decimal = True
        elif found_digit:
            # Stop when we hit a non-digit after finding digits
            break
    if num_str and num_str != '.':
        try:
            return float(num_str)
        except ValueError:
            return None
    return None


def _parse_age_distribution_part(part: str) -> Optional[tuple]:
    """Parse a single age distribution part like '18-39: 25%' without regex.
    Returns (age_range, percentage) or None."""
    part = part.strip()
    if ':' not in part:
        return None
    
    colon_idx = part.find(':')
    age_range = part[:colon_idx].strip()
    percentage_str = part[colon_idx + 1:].strip().replace('%', '')
    
    percentage = _extract_number(percentage_str)
    if percentage is not None and age_range:
        return (age_range, round(percentage))
    return None

# Global cache for cohorts data.
#
# These three variables live in each uvicorn worker process. The deployment runs
# multiple workers (see Dockerfile), so every worker holds its own copy of the
# cache. To keep them in sync, we use the cohorts_cache.json file's own
# st_mtime_ns as a cross-worker version token: whenever any worker writes the
# file via save_cache_to_disk() the mtime changes, and every other worker will
# notice on its next call to get_cohorts_from_cache() and reload from disk.
_cohorts_cache: Dict[str, Dict[str, Any]] = {}
_cache_initialized = False
# The mtime_ns of the cache file at the moment this worker last read it from
# disk (or last wrote it). None means "we have never synchronised with disk".
_cache_disk_mtime_ns: Optional[int] = None

def get_cache_file_path() -> Path:
    """Get the path to the cache file."""
    cache_dir = Path(settings.data_folder) / "cache"
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / "cohorts_cache.json"

def get_cache_timestamp_file() -> Path:
    """Get the path to the cache timestamp file (marks when service started)."""
    cache_dir = Path(settings.data_folder) / "cache"
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / ".cache_timestamp"

def save_cache_to_disk() -> None:
    """Save the current cache to disk using atomic write with file locking.

    After a successful write, record the new file mtime in
    ``_cache_disk_mtime_ns`` so this worker does not spuriously treat its own
    write as a cross-worker change on the next read.
    """
    global _cache_disk_mtime_ns

    if not _cohorts_cache:
        logging.warning("Attempted to save empty cache to disk")
        return
    
    import fcntl
    import tempfile
    
    try:
        cache_file = get_cache_file_path()
        lock_file_path = cache_file.parent / ".cache_write.lock"
        
        # Acquire lock to prevent concurrent writes
        with open(lock_file_path, 'w') as lock_file:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                
                # Convert Cohort objects to serializable dictionaries
                serializable_cache = {}
                for cohort_id, cohort_data in _cohorts_cache.items():
                    # Convert each cohort to a serializable dictionary
                    serializable_cache[cohort_id] = cohort_to_dict(cohort_data)

                # Use atomic write: write to temp file then rename
                temp_fd, temp_path = tempfile.mkstemp(
                    dir=cache_file.parent,
                    prefix='.cohorts_cache_',
                    suffix='.tmp'
                )
                
                try:
                    with os.fdopen(temp_fd, 'w') as f:
                        json.dump(serializable_cache, f, indent=2)
                    
                    # Atomic rename (overwrites existing file)
                    os.replace(temp_path, cache_file)
                    # Record the new file mtime under the same lock so the
                    # value we remember corresponds exactly to the bytes we
                    # just wrote (no room for a peer to rewrite between
                    # replace() and stat()).
                    try:
                        _cache_disk_mtime_ns = cache_file.stat().st_mtime_ns
                    except Exception as stat_err:
                        logging.warning(
                            f"Could not stat cache file after save to record mtime: {stat_err}"
                        )
                        _cache_disk_mtime_ns = None
                    logging.info(
                        f"Saved cohorts cache to {cache_file} "
                        f"({len(_cohorts_cache)} cohorts, mtime_ns={_cache_disk_mtime_ns})"
                    )
                except Exception as write_error:
                    # Clean up temp file on error
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    raise write_error
                    
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                
    except Exception as e:
        logging.error(f"Error saving cohorts cache to disk: {e}")

def load_cache_from_disk() -> bool:
    """Load the cache from disk if it exists, with file locking to prevent reading partial writes.

    Replaces (not merges into) the in-memory cache so that cohorts deleted on
    disk by another worker are removed here as well. Records the loaded file's
    mtime in ``_cache_disk_mtime_ns`` for subsequent staleness checks.
    """
    global _cohorts_cache, _cache_initialized, _cache_disk_mtime_ns
    
    import fcntl
    
    cache_file = get_cache_file_path()
    if not cache_file.exists():
        logging.info("No cohorts cache file found")
        return False
    
    lock_file_path = cache_file.parent / ".cache_write.lock"
    
    try:
        # Try to acquire read lock (will wait if someone is writing)
        with open(lock_file_path, 'w') as lock_file:
            try:
                # Use shared lock for reading (multiple readers OK, blocks if writer active)
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
                
                with open(cache_file, 'r') as f:
                    serialized_cache = json.load(f)

                # Record the mtime of the file we just read, under the lock,
                # so peers that are about to overwrite it will produce a
                # different mtime and trigger another reload later.
                try:
                    loaded_mtime_ns = cache_file.stat().st_mtime_ns
                except Exception:
                    loaded_mtime_ns = None

                # Replace the in-memory cache entirely to reflect any
                # deletions that happened on disk since the last load.
                new_cache: Dict[str, Any] = {}
                for cohort_id, cohort_data in serialized_cache.items():
                    new_cache[cohort_id] = dict_to_cohort(cohort_data)
                _cohorts_cache = new_cache

                _cache_initialized = True
                _cache_disk_mtime_ns = loaded_mtime_ns
                logging.info(
                    f"Loaded cohorts cache from {cache_file} "
                    f"with {len(_cohorts_cache)} cohorts (mtime_ns={loaded_mtime_ns})"
                )
                return True
                
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                
    except json.JSONDecodeError as json_err:
        logging.error(f"Error loading cohorts cache from disk: Invalid JSON - {json_err}. Cache file may be corrupted, will re-initialize.")
        # Delete corrupted cache file
        try:
            cache_file.unlink()
            logging.info("Deleted corrupted cache file")
        except:
            pass
        return False
    except Exception as e:
        logging.error(f"Error loading cohorts cache from disk: {e}")
        return False


def _reload_if_stale() -> bool:
    """Reload the in-memory cache from disk if another worker has written it.

    Compares the current cohorts_cache.json mtime against the last mtime this
    worker observed. Cheap (single stat syscall) and safe to call on every
    read request.

    Returns True if a reload happened, False otherwise.
    """
    global _cache_disk_mtime_ns

    cache_file = get_cache_file_path()
    try:
        current_mtime_ns = cache_file.stat().st_mtime_ns
    except FileNotFoundError:
        # Cache file is currently missing (e.g. another worker is mid-rebuild
        # between clear_cache() and save_cache_to_disk()). Keep serving what
        # we have in memory; the rebuild will finish shortly and we'll pick
        # up the new mtime on the next request.
        return False
    except Exception as e:
        logging.warning(f"Could not stat cohorts cache file for staleness check: {e}")
        return False

    if _cache_disk_mtime_ns is not None and current_mtime_ns == _cache_disk_mtime_ns:
        return False

    logging.info(
        f"Cohort cache on disk changed (mtime_ns={current_mtime_ns}, "
        f"this worker had {_cache_disk_mtime_ns}); reloading."
    )
    return load_cache_from_disk()

def cohort_to_dict(cohort: Cohort) -> Dict[str, Any]:
    """Convert a Cohort object to a serializable dictionary."""
    cohort_dict = {
        "cohort_id": cohort.cohort_id,
        "cohort_email": cohort.cohort_email,
        "institution": cohort.institution,
        "study_type": cohort.study_type,
        "study_design": cohort.study_design,
        "study_participants": cohort.study_participants,
        "study_duration": cohort.study_duration,
        "study_ongoing": cohort.study_ongoing,
        "study_population": cohort.study_population,
        "study_objective": cohort.study_objective,
        "primary_outcome_spec": cohort.primary_outcome_spec,
        "secondary_outcome_spec": cohort.secondary_outcome_spec,
        "morbidity": cohort.morbidity,
        "study_start": cohort.study_start,
        "study_end": cohort.study_end,
        "male_percentage": cohort.male_percentage,
        "female_percentage": cohort.female_percentage,
        "age_distribution": cohort.age_distribution,
        "administrator": cohort.administrator,
        "administrator_email": cohort.administrator_email,
        "study_contact_person": cohort.study_contact_person,
        "study_contact_person_email": cohort.study_contact_person_email,
        "pi": cohort.pi,
        "pi_email": cohort.pi_email,
        "data_provider": cohort.data_provider,
        "data_provider_email": cohort.data_provider_email,
        "references": cohort.references,
        "population_location": cohort.population_location,
        "language": cohort.language,
        "data_collection_frequency": cohort.data_collection_frequency,
        "interventions": cohort.interventions,
        "anonymisation_technique": cohort.anonymisation_technique,
        "dataset_format": cohort.dataset_format,
        "coding_system": cohort.coding_system,
        "comparator": cohort.comparator,
        "available_data_types": cohort.available_data_types,
        "morbidity_icd10_codes": cohort.morbidity_icd10_codes,
        "morbidity_icd10_terms": cohort.morbidity_icd10_terms,
        "race_ethnicity": cohort.race_ethnicity,
        "enrolled_with_diabetes": cohort.enrolled_with_diabetes,
        "enrolled_with_cvd": cohort.enrolled_with_cvd,
        "part_of_study": cohort.part_of_study,
        "sex_inclusion": cohort.sex_inclusion,
        "health_status_inclusion": cohort.health_status_inclusion,
        "clinically_relevant_exposure_inclusion": cohort.clinically_relevant_exposure_inclusion,
        "age_group_inclusion": cohort.age_group_inclusion,
        "bmi_range_inclusion": cohort.bmi_range_inclusion,
        "ethnicity_inclusion": cohort.ethnicity_inclusion,
        "family_status_inclusion": cohort.family_status_inclusion,
        "hospital_patient_inclusion": cohort.hospital_patient_inclusion,
        "use_of_medication_inclusion": cohort.use_of_medication_inclusion,
        "health_status_exclusion": cohort.health_status_exclusion,
        "bmi_range_exclusion": cohort.bmi_range_exclusion,
        "limited_life_expectancy_exclusion": cohort.limited_life_expectancy_exclusion,
        "need_for_surgery_exclusion": cohort.need_for_surgery_exclusion,
        "surgical_procedure_history_exclusion": cohort.surgical_procedure_history_exclusion,
        "clinically_relevant_exposure_exclusion": cohort.clinically_relevant_exposure_exclusion,
        "can_edit": cohort.can_edit,
        "physical_dictionary_exists": cohort.physical_dictionary_exists,
        "eda_version": cohort.eda_version,
        "has_longitudinal": cohort.has_longitudinal,
        "dictionary_updated_at": cohort.dictionary_updated_at,
        "eda_updated_at": cohort.eda_updated_at,
        "shuffled_sample_generated_at": cohort.shuffled_sample_generated_at,
        "variables": {}
    }
    
    # Convert variables
    for var_id, variable in cohort.variables.items():
        cohort_dict["variables"][var_id] = {
            "var_name": variable.var_name,
            "var_label": variable.var_label,
            "var_type": variable.var_type,
            "count": variable.count,
            "max": variable.max,
            "min": variable.min,
            "units": variable.units,
            "visits": variable.visits,
            "visit_concept_name": variable.visit_concept_name,
            "visit_concept_code": getattr(variable, "visit_concept_code", None),
            "visit_omop_id": getattr(variable, "visit_omop_id", None),
            "formula": variable.formula,
            "definition": variable.definition,
            "concept_id": variable.concept_id,
            "concept_code": variable.concept_code,
            "concept_name": variable.concept_name,
            "omop_id": variable.omop_id,
            "mapped_id": variable.mapped_id,
            "mapped_label": variable.mapped_label,
            "omop_domain": variable.omop_domain,
            "source_name": variable.source_name,
            "source_label": variable.source_label,
            "additional_context": variable.additional_context,
            "unit_concept_name": variable.unit_concept_name,
            "index": variable.index,
            "na": variable.na,
            "categories": []
        }
        
        # Convert categories
        for category in variable.categories:
            cohort_dict["variables"][var_id]["categories"].append({
                "value": category.value,
                "label": category.label,
                "concept_id": category.concept_id,
                "mapped_id": category.mapped_id,
                "mapped_label": category.mapped_label
            })
    
    return cohort_dict

def dict_to_cohort(cohort_dict: Dict[str, Any]) -> Cohort:
    """Convert a dictionary to a Cohort object."""
    # Create the cohort without variables first
    variables_dict = cohort_dict.pop("variables", {})
    # Drop fields that are no longer part of the Cohort dataclass so older
    # cache files on disk still deserialize without TypeError. Currently
    # this only affects the deprecated `cohort_type` field.
    cohort_dict.pop("cohort_type", None)
    cohort = Cohort(**cohort_dict)
    
    # Add variables
    for var_id, var_dict in variables_dict.items():
        categories_list = var_dict.pop("categories", [])
        variable = CohortVariable(**var_dict)
        
        # Add categories
        for cat_dict in categories_list:
            category = VariableCategory(**cat_dict)
            variable.categories.append(category)
        
        cohort.variables[var_id] = variable
    
    return cohort

def detect_eda_status(cohort_id: str) -> tuple[Optional[str], bool]:
    """Inspect the cohort's DCR output folder and report which EDA artefacts exist.

    Looks at ``{data_folder}/dcr_output_{cohort_id}`` for the JSON files written by
    the enclave compute nodes and derives two markers purely from the filenames:

    - eda_version:      "v2" when ``eda_output_v2_{id}.json`` is present, else "v1"
                        when only the legacy ``eda_output_{id}.json`` is present,
                        else None.
    - has_longitudinal: True when ``eda_longitudinal_v1_{id}.json`` is present.
    """
    dcr_dir = os.path.join(settings.data_folder, f"dcr_output_{cohort_id}")
    eda_version: Optional[str] = None
    has_longitudinal = False
    if os.path.isdir(dcr_dir):
        if os.path.exists(os.path.join(dcr_dir, f"eda_output_v2_{cohort_id}.json")):
            eda_version = "v2"
        elif os.path.exists(os.path.join(dcr_dir, f"eda_output_{cohort_id}.json")):
            eda_version = "v1"
        has_longitudinal = os.path.exists(
            os.path.join(dcr_dir, f"eda_longitudinal_v1_{cohort_id}.json")
        )
    return eda_version, has_longitudinal


def _file_date(path: Optional[str]) -> Optional[str]:
    """ISO date of a file's last modification, None when it does not exist."""
    try:
        return datetime.fromtimestamp(os.path.getmtime(path)).date().isoformat() if path else None
    except OSError:
        return None


def detect_file_dates(cohort_id: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Dates (ISO) of the files behind a cohort, from the file system:
    the current data dictionary, the newest EDA output JSON, the shuffled sample."""
    from src.upload import current_datadictionary  # lazy: upload imports this module

    cohort_dir = os.path.join(settings.data_folder, "cohorts", cohort_id)
    dictionary = current_datadictionary(cohort_dir) if os.path.isdir(cohort_dir) else None
    dcr_dir = os.path.join(settings.data_folder, f"dcr_output_{cohort_id}")
    eda_files = glob.glob(os.path.join(dcr_dir, "eda_*.json"))
    newest_eda = max(eda_files, key=os.path.getmtime) if eda_files else None
    shuffled = os.path.join(dcr_dir, "shuffled_sample.csv")
    return (
        _file_date(dictionary),
        _file_date(newest_eda),
        _file_date(shuffled) if os.path.exists(shuffled) else None,
    )


def apply_eda_status(cohort: Cohort) -> None:
    """Set the EDA markers (``eda_version``, ``has_longitudinal``) and the file
    dates (dictionary, EDA output, shuffled sample) on a Cohort from the file system."""
    cohort.eda_version, cohort.has_longitudinal = detect_eda_status(cohort.cohort_id)
    (cohort.dictionary_updated_at, cohort.eda_updated_at,
     cohort.shuffled_sample_generated_at) = detect_file_dates(cohort.cohort_id)


def refresh_cohort_eda_status(cohort_id: str) -> bool:
    """Recompute a single cohort's EDA markers and persist the cache.

    Used by the compute-get-output endpoint after new enclave output has been
    extracted to disk. Returns True if the cohort was found and updated.
    """
    global _cohorts_cache

    if cohort_id not in _cohorts_cache and not _cohorts_cache:
        load_cache_from_disk()
    if cohort_id not in _cohorts_cache:
        logging.warning(
            f"refresh_cohort_eda_status: cohort '{cohort_id}' not in cache; cannot update EDA markers."
        )
        return False
    apply_eda_status(_cohorts_cache[cohort_id])
    save_cache_to_disk()
    logging.info(
        f"Refreshed EDA markers for cohort '{cohort_id}': "
        f"eda_version={_cohorts_cache[cohort_id].eda_version}, "
        f"has_longitudinal={_cohorts_cache[cohort_id].has_longitudinal}, "
        f"eda_updated_at={_cohorts_cache[cohort_id].eda_updated_at}, "
        f"shuffled_sample_generated_at={_cohorts_cache[cohort_id].shuffled_sample_generated_at}"
    )
    return True


def add_cohort_to_cache(cohort: Cohort, save_to_disk: bool = True) -> None:
    """Add or update a cohort in the cache.
    
    Args:
        cohort: The cohort to add
        save_to_disk: If True, saves cache to disk after adding. Set to False during
                     bulk operations to avoid race conditions and improve performance.
    """
    global _cohorts_cache, _cache_initialized
    
    # Derive the EDA output markers from the cohort's DCR output folder every
    # time it is (re)added, so any cache build/refresh reflects the JSON files
    # currently present on disk.
    apply_eda_status(cohort)
    
    _cohorts_cache[cohort.cohort_id] = cohort
    _cache_initialized = True
    
    # Save the updated cache to disk (unless explicitly disabled for bulk operations)
    if save_to_disk:
        save_cache_to_disk()

def remove_cohort_from_cache(cohort_id: str) -> None:
    """Remove a cohort from the cache."""
    global _cohorts_cache, _cache_initialized
    
    if cohort_id in _cohorts_cache:
        del _cohorts_cache[cohort_id]
        _cache_initialized = True
    
    # Save the updated cache to disk
    save_cache_to_disk()


def initialize_cache_from_triplestore(admin_email: str | None = None, force_refresh: bool = False) -> None:
    """Initialize the cache from the triplestore.
    
    This function can be called independently of the triplestore initialization
    to ensure the cache is built even when the triplestore is not empty.
    Uses file-based locking to prevent multiple workers from initializing simultaneously.
    
    Args:
        admin_email: Email to use for retrieving cohorts from the triplestore. 
                     If None, uses first admin from settings.
        force_refresh: If True, forces re-initialization even if cache exists
    """
    global _cohorts_cache, _cache_initialized
    
    # If already initialized and not forcing refresh, skip
    if _cache_initialized and not force_refresh:
        logging.info("Cache already initialized, skipping")
        return
    
    import fcntl
    import time
    from src.config import settings
    
    # Get admin email from settings if not provided
    if admin_email is None:
        admin_email = settings.admins_list[0] if settings.admins_list else ""
    
    lock_file_path = os.path.join(settings.data_folder, ".cache_init.lock")
    timestamp_file = get_cache_timestamp_file()
    
    # Check for and remove stale lock files
    max_lock_age = 600  # 10 minutes in seconds (same as max_wait)
    if os.path.exists(lock_file_path):
        try:
            lock_age = time.time() - os.path.getmtime(lock_file_path)
            if lock_age > max_lock_age:
                logging.warning(f"Found stale lock file (age: {lock_age:.0f}s), removing it...")
                os.remove(lock_file_path)
                logging.info("Stale lock file removed successfully")
        except Exception as e:
            logging.warning(f"Could not check/remove stale lock file: {e}")
    
    # Try to acquire lock with timeout
    lock_file = None
    try:
        lock_file = open(lock_file_path, 'w')
        # Try to acquire exclusive lock
        if force_refresh:
            # For force refresh, wait for the lock (blocking) to ensure we actually refresh
            logging.info("Force refresh requested, waiting for lock if needed...")
            max_wait = 600  # Wait up to 10 minutes for the lock
            start_wait = time.time()
            acquired = False
            
            while time.time() - start_wait < max_wait:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    logging.info("Acquired cache initialization lock for force refresh, starting initialization...")
                    break
                except IOError:
                    # Lock is held by another process, wait a bit
                    time.sleep(1)
            
            if not acquired:
                logging.error(f"Timeout waiting for lock after {max_wait}s - another process may be stuck")
                raise Exception(f"Could not acquire lock for cache refresh after {max_wait} seconds. Another process may be holding the lock.")
        else:
            # For normal initialization, try non-blocking
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                logging.info("Acquired cache initialization lock, starting initialization...")
            except IOError:
                # Another process is initializing, wait for it to finish
                logging.info("Another worker is initializing cache, waiting...")
                max_wait = 600  # Wait up to 10 minutes
                start_wait = time.time()
                while time.time() - start_wait < max_wait:
                    time.sleep(2)
                    if _cache_initialized or is_cache_initialized():
                        logging.info("Cache initialized by another worker")
                        return
                logging.warning("Timeout waiting for cache initialization by another worker")
                return
        
        # Clear the cache before initialization
        clear_cache()
        
        # Import here to avoid circular imports
        from src.utils import retrieve_cohorts_metadata, run_query
        
        # Retrieve cohorts from the triplestore
        cohorts = retrieve_cohorts_metadata(admin_email)
        
        # Supplement with direct query for email fields
        # This is needed because the main SPARQL query uses a complex OBI structure
        # but upload.py stores emails directly on the study entity
        try:
            # email, administratorEmail and administrator are KG-local terms: they
            # have no class in cmeo.owl, so in CohortVarLinker's vocabulary (term_iri)
            # they stay under the KG base https://w3id.org/CMEO/, which is also where
            # upload.cohorts_metadata_file_to_graph writes them. The OBO prefix
            # http://purl.obolibrary.org/obo/CMEO_ is only for ontology classes.
            email_query = """
            PREFIX cmeokg: <https://w3id.org/CMEO/>
            PREFIX dc: <http://purl.org/dc/elements/1.1/>
            SELECT ?cohortId ?email ?administratorEmail ?administrator ?studyContactPerson
            WHERE {
                GRAPH <https://w3id.org/CMEO/graph/studies_metadata> {
                    ?study dc:identifier ?cohortId .
                    OPTIONAL { ?study cmeokg:email ?email . }
                    OPTIONAL { ?study cmeokg:administratorEmail ?administratorEmail . }
                    OPTIONAL { ?study cmeokg:administrator ?administrator . }
                    OPTIONAL { ?study dc:creator ?studyContactPerson . }
                }
            }
            """
            email_results = run_query(email_query)["results"]["bindings"]
            
            # Build maps for each field
            cohort_emails_map = {}  # cohort_id -> list of emails
            cohort_admin_email_map = {}  # cohort_id -> administrator_email
            cohort_admin_map = {}  # cohort_id -> administrator
            cohort_contact_map = {}  # cohort_id -> study_contact_person
            
            for row in email_results:
                cohort_id = row.get("cohortId", {}).get("value", "")
                if not cohort_id:
                    continue
                    
                # Collect all emails (cmeo:email)
                email = row.get("email", {}).get("value", "")
                if email:
                    if cohort_id not in cohort_emails_map:
                        cohort_emails_map[cohort_id] = []
                    email_lower = email.lower()
                    if email_lower not in cohort_emails_map[cohort_id]:
                        cohort_emails_map[cohort_id].append(email_lower)
                
                # Get administrator email (cmeo:administratorEmail)
                admin_email = row.get("administratorEmail", {}).get("value", "")
                if admin_email and cohort_id not in cohort_admin_email_map:
                    cohort_admin_email_map[cohort_id] = admin_email.lower()
                
                # Get administrator name (cmeo:administrator)
                admin = row.get("administrator", {}).get("value", "")
                if admin and cohort_id not in cohort_admin_map:
                    cohort_admin_map[cohort_id] = admin
                
                # Get study contact person (dc:creator)
                contact = row.get("studyContactPerson", {}).get("value", "")
                if contact and cohort_id not in cohort_contact_map:
                    cohort_contact_map[cohort_id] = contact
            
            # Update cohorts with the supplementary data
            updated_count = 0
            for cohort_id in cohorts:
                updated = False
                
                # Update cohort_email (all data owner emails)
                if cohort_id in cohort_emails_map:
                    cohorts[cohort_id].cohort_email = cohort_emails_map[cohort_id]
                    updated = True
                
                # Update administrator_email
                if cohort_id in cohort_admin_email_map:
                    cohorts[cohort_id].administrator_email = cohort_admin_email_map[cohort_id]
                    updated = True
                
                # Update administrator
                if cohort_id in cohort_admin_map:
                    cohorts[cohort_id].administrator = cohort_admin_map[cohort_id]
                    updated = True
                
                # Update study_contact_person
                if cohort_id in cohort_contact_map:
                    cohorts[cohort_id].study_contact_person = cohort_contact_map[cohort_id]
                    updated = True
                
                # Set study_contact_person_email from cohort_email (excluding admin email)
                if cohort_id in cohort_emails_map:
                    admin_email = cohort_admin_email_map.get(cohort_id, "")
                    contact_emails = [e for e in cohort_emails_map[cohort_id] if e != admin_email]
                    if contact_emails:
                        cohorts[cohort_id].study_contact_person_email = contact_emails[0]
                        updated = True
                
                if updated:
                    updated_count += 1
            
            logging.info(f"Supplemented {updated_count} cohorts with email/contact fields from direct graph query")
        except Exception as e:
            logging.warning(f"Failed to fetch supplementary email fields: {e}")
        
        # Add each cohort to the cache (without saving to disk after each one)
        for cohort_id, cohort in cohorts.items():
            add_cohort_to_cache(cohort, save_to_disk=False)
        
        _cache_initialized = True
        
        # Save all cohorts to disk at once (prevents race conditions)
        save_cache_to_disk()
        
        # Write timestamp file to mark this initialization session
        with open(timestamp_file, 'w') as f:
            f.write(str(time.time()))
        
        logging.info(f"Cache initialized with {len(cohorts)} cohorts from triplestore")
        
    except Exception as e:
        logging.error(f"Error initializing cache from triplestore: {e}")
    finally:
        # Release lock and clean up lock file
        if lock_file:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                lock_file.close()
                # Delete the lock file to prevent stale locks and signal completion
                if os.path.exists(lock_file_path):
                    os.remove(lock_file_path)
                    logging.debug("Lock file removed after releasing lock")
            except Exception as e:
                logging.warning(f"Error cleaning up lock file: {e}")


def initialize_cache_from_source_files(user_email: str | None = None) -> None:
    """Build the cache directly from the source files (Excel + per-cohort CSV dictionaries).

    This is the canonical cache-building path: it does NOT involve the triplestore or any
    SPARQL queries. The Excel spreadsheet supplies cohort-level metadata, and each cohort's
    latest *_datadictionary.csv supplies the variables and categories verbatim.
    """
    from src.config import settings as _settings

    excel_path = os.path.join(_settings.data_folder, "iCARE4CVD_Cohorts.xlsx")
    if not os.path.exists(excel_path):
        logging.error(
            f"Cannot initialize cache from source files: Excel metadata file not found at {excel_path}"
        )
        return
    initialize_cache_from_excel(excel_path, user_email)


def sort_cohorts_with_variables_first(cohorts: Dict[str, Cohort]) -> Dict[str, Cohort]:
    """Return a new dict with cohorts reordered so that cohorts that have at
    least one variable come first (alphabetical by cohort_id), followed by
    cohorts with no variables (also alphabetical). Python dicts preserve
    insertion order, which is what the frontend renders.
    """
    with_vars = sorted(
        (cid for cid, c in cohorts.items() if getattr(c, "variables", None)),
        key=lambda cid: cid.lower(),
    )
    without_vars = sorted(
        (cid for cid, c in cohorts.items() if not getattr(c, "variables", None)),
        key=lambda cid: cid.lower(),
    )
    return {cid: cohorts[cid] for cid in (*with_vars, *without_vars)}


def _ensure_cache_loaded() -> None:
    """Fill this worker's in-memory cache if it is empty (from disk, or by
    building it from the source files), and pick up a newer on-disk cache
    written by another worker."""
    global _cohorts_cache, _cache_initialized

    import time

    # Cross-worker invalidation: if any other uvicorn worker has written a
    # newer cohorts_cache.json (e.g. via /upload-cohorts-metadata or
    # /refresh-cache), pick up its changes now. Single stat syscall when the
    # mtime matches, a full reload when it doesn't.
    if _cohorts_cache:
        _reload_if_stale()

    # If cache is empty in this worker's memory
    if not _cohorts_cache:
        cache_file = get_cache_file_path()
        timestamp_file = get_cache_timestamp_file()
        
        # Check if we need to refresh cache (timestamp file doesn't exist = new service start)
        if not timestamp_file.exists():
            # New service start - build a fresh cache directly from the source files.
            # The triplestore is intentionally NOT consulted here so the cached text is
            # identical to what is in the Excel spreadsheet and CSV dictionaries.
            logging.info("New service start detected, initializing fresh cache from source files")
            initialize_cache_from_source_files()
            # Mark that we've done a fresh init for this session
            try:
                timestamp_file.parent.mkdir(parents=True, exist_ok=True)
                with open(timestamp_file, 'w') as f:
                    f.write(str(time.time()))
            except Exception as e:
                logging.warning(f"Could not write cache timestamp file: {e}")
        elif cache_file.exists():
            # Timestamp exists and cache file exists - load from disk (same session)
            logging.info("Loading cache from disk for this worker")
            load_cache_from_disk()
        else:
            # Timestamp exists but no cache file - rebuild from source files
            logging.info("No cache file found, initializing from source files")
            initialize_cache_from_source_files()


def get_cached_cohort_ids() -> List[str]:
    """Ids of every cohort in the catalog: no permission handling and no
    copying of the cohorts. For public features that only need the names,
    such as linking cohort mentions in the front-page announcements."""
    _ensure_cache_loaded()
    return list(_cohorts_cache.keys())


def cohorts_user_can_edit(user_email: str) -> set:
    """Ids of the cohorts a user may edit (an admin: all; else data owner,
    administrator or contact person), by the same rule as
    get_cohorts_from_cache, without copying the cohorts."""
    _ensure_cache_loaded()
    email = (user_email or "").lower()
    if email in settings.admins_list:
        return set(_cohorts_cache.keys())
    out = set()
    for cohort_id, cohort in _cohorts_cache.items():
        if (email in cohort.cohort_email
                or (cohort.administrator_email and email == cohort.administrator_email.lower())
                or (cohort.study_contact_person_email and email == cohort.study_contact_person_email.lower())):
            out.add(cohort_id)
    return out


# The two ICD-10 morbidity columns of the cohorts spreadsheet (lower-cased headers).
ICD10_CODE_COLUMN = "morbidity icd10 code"
ICD10_TERM_COLUMN = "morbidity icd10 term"


def split_semicolon_list(raw: Any) -> List[str]:
    """The values of a ';'-separated cell, trimmed, in order, without empty
    ones; [] for an empty cell or "Not Applicable"."""
    if raw is None or (isinstance(raw, float) and raw != raw):
        return []
    text = str(raw).strip()
    if not text or text.lower() in ("nan", "na", "n/a", "not applicable"):
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


_LEADING_COUNT = re.compile(r"^\s*(\d{1,3}(?:[.,\s]\d{3})+(?!\d)|\d+)")


def parse_participant_count(raw: Any) -> Optional[int]:
    """The leading participant count of a study_participants cell ("1,234",
    "500 patients"), or None. Same rule as parseParticipantCount in the
    frontend's utils.ts."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return round(raw) if raw == raw and raw > 0 else None
    m = _LEADING_COUNT.match(str(raw))
    if not m:
        return None
    n = int(re.sub(r"[.,\s]", "", m.group(1)))
    return n if n > 0 else None


def get_catalog_statistics() -> Dict[str, int]:
    """Front-page statistics over every cohort in the catalog: no permission
    handling and no copying of the cohorts. Computed here from the cache so
    no client ever supplies them."""
    _ensure_cache_loaded()
    cohorts = list(_cohorts_cache.values())
    with_metadata = [c for c in cohorts if c.variables]
    return {
        "totalCohorts": len(cohorts),
        "cohortsWithMetadata": len(with_metadata),
        "cohortsWithVariableProfiling": sum(1 for c in cohorts if c.eda_version in ("v1", "v2")),
        "totalPatients": sum(parse_participant_count(c.study_participants) or 0 for c in cohorts),
        "patientsInCohortsWithMetadata": sum(parse_participant_count(c.study_participants) or 0 for c in with_metadata),
        "totalVariables": sum(len(c.variables) for c in cohorts),
    }


def get_cohorts_from_cache(user_email: str) -> Dict[str, Cohort]:
    """Get all cohorts from the cache, updating the can_edit field based on user email."""
    global _cohorts_cache

    _ensure_cache_loaded()

    # If still empty, return empty dict
    if not _cohorts_cache:
        logging.warning("Cache is empty after initialization attempts")
        return {}
    
    # Create a copy of the cache with updated can_edit fields
    result = {}
    # Normalize user email to lowercase for case-insensitive comparison
    user_email_lower = user_email.lower() if user_email else ""
    
    for cohort_id, cohort in _cohorts_cache.items():
        # Create a copy of the cohort
        cohort_copy = dict_to_cohort(cohort_to_dict(cohort))
        
        # Check permissions - user can edit if they are:
        # 1. Global admin
        # 2. In cohort_email list (data owners)
        # 3. Administrator email
        # 4. Study contact person email
        is_admin = user_email_lower in settings.admins_list
        is_cohort_owner = user_email_lower in cohort_copy.cohort_email
        is_administrator = cohort_copy.administrator_email and user_email_lower == cohort_copy.administrator_email.lower()
        is_contact_person = cohort_copy.study_contact_person_email and user_email_lower == cohort_copy.study_contact_person_email.lower()
        
        cohort_copy.can_edit = is_admin or is_cohort_owner or is_administrator or is_contact_person
        
        # Debug logging if user should have access but doesn't
        should_have_access = user_email_lower in [*settings.admins_list, *cohort_copy.cohort_email] or \
                            (cohort_copy.administrator_email and user_email_lower == cohort_copy.administrator_email.lower()) or \
                            (cohort_copy.study_contact_person_email and user_email_lower == cohort_copy.study_contact_person_email.lower())
        
        if not cohort_copy.can_edit and should_have_access:
            logging.warning(
                f"Permission issue for user {user_email_lower} on cohort {cohort_id}. "
                f"is_admin: {is_admin}, is_cohort_owner: {is_cohort_owner}, "
                f"is_administrator: {is_administrator}, is_contact_person: {is_contact_person}, "
                f"cohort_emails: {cohort_copy.cohort_email}, "
                f"administrator_email: {cohort_copy.administrator_email}, "
                f"study_contact_person_email: {cohort_copy.study_contact_person_email}"
            )
        
        result[cohort_id] = cohort_copy

    # Cohorts with variables first (alphabetical), then cohorts without
    # (alphabetical). Matches the SPARQL path ordering for consistency.
    return sort_cohorts_with_variables_first(result)

def is_cache_initialized() -> bool:
    """Check if the cache has been initialized.
    
    Checks both in-memory flag and disk cache file to handle multi-worker scenarios.
    """
    global _cache_initialized, _cohorts_cache
    
    # Check in-memory first
    if _cache_initialized and _cohorts_cache:
        return True
    
    # Check if cache file exists on disk (for multi-worker scenarios)
    cache_file = get_cache_file_path()
    if cache_file.exists():
        # Try to load from disk if not already loaded
        if not _cohorts_cache:
            load_cache_from_disk()
        return len(_cohorts_cache) > 0
    
    return False

def clear_cache() -> None:
    """Clear the cache."""
    global _cohorts_cache, _cache_initialized, _cache_disk_mtime_ns
    _cohorts_cache = {}
    _cache_initialized = False
    # Forget the mtime we had so the next save or reload is not mistaken for
    # "unchanged" by _reload_if_stale.
    _cache_disk_mtime_ns = None
    
    # Remove the cache file if it exists
    cache_file = get_cache_file_path()
    if cache_file.exists():
        os.remove(cache_file)
        logging.info(f"Removed cohorts cache file {cache_file}")


def _split_pipe(value: str) -> List[str]:
    """Split a pipe-delimited string, preserving original whitespace within each part.
    Returns empty list for empty / 'na' values."""
    if not value:
        return []
    v = value.strip()
    if not v or v.lower() == "na":
        return []
    return v.split("|")


def _get_first_present(row: Dict[str, Any], *col_names: str) -> str:
    """Return the first non-empty value from row for the given column names (case-insensitive).
    Preserves the original text as stored in the row (just strips whitespace)."""
    # Build a lower-case lookup once per row for speed
    lookup = getattr(_get_first_present, "_lookup_cache", None)
    # Simple lookup each call (rows are small); avoid caching across rows
    for name in col_names:
        for key, val in row.items():
            if key.lower() == name.lower():
                s = "" if val is None else str(val).strip()
                if s and s.lower() != "na":
                    return s
                break  # Found the column, but empty — try next col_name
    return ""


def build_cohort_variables_from_csv(cohort_id: str, csv_path: str) -> bool:
    """Populate (or replace) a cached cohort's variables by reading a data-dictionary CSV directly.

    This is the single source of truth for the cache's variable-level data: all text is
    taken verbatim from the CSV (only whitespace is stripped). No SPARQL, no RDF, no
    concatenation/splitting of GROUP_CONCAT strings. Categories are parsed with
    `parse_categorical_string` which supports both ',' and '|' delimiters.

    Args:
        cohort_id: The cohort this CSV belongs to. The cohort must already be in the cache
                   (add it first via initialize_cache_from_excel or add_cohort_to_cache).
        csv_path:  Path to the latest *_datadictionary.csv file.

    Returns:
        True on success, False on failure (errors are logged; the cache is left unchanged).
    """
    global _cohorts_cache

    import pandas as pd

    if cohort_id not in _cohorts_cache:
        logging.warning(
            f"build_cohort_variables_from_csv: cohort '{cohort_id}' is not in the cache yet; "
            f"creating a minimal entry so variables can be attached."
        )
        _cohorts_cache[cohort_id] = Cohort(cohort_id=cohort_id)

    cohort = _cohorts_cache[cohort_id]

    try:
        # Deferred import to avoid circular dependency with upload.py
        from src.upload import normalize_column_name, parse_categorical_string

        df = pd.read_csv(csv_path, na_values=[""], keep_default_na=False)
        df = df.dropna(how="all")
        df = df.fillna("")
        df.columns = [normalize_column_name(c) for c in df.columns]
    except Exception as e:
        logging.error(f"Failed to read CSV for cohort '{cohort_id}' at {csv_path}: {e}", exc_info=True)
        return False

    new_variables: Dict[str, CohortVariable] = {}

    for i, row in df.iterrows():
        try:
            row_d = row.to_dict()
            var_name = str(row_d.get("VARIABLENAME", "")).strip()
            if not var_name:
                continue

            var_label = str(row_d.get("VARIABLELABEL", "")).strip() or var_name
            var_type = str(row_d.get("VARTYPE", "")).strip().upper()

            # Numeric fields — tolerant to empty/non-numeric values
            count_raw = str(row_d.get("COUNT", "")).strip()
            try:
                count_val = int(float(count_raw)) if count_raw and count_raw.lower() != "na" else 0
            except ValueError:
                count_val = 0

            na_raw = str(row_d.get("NA", "")).strip()
            try:
                na_val = int(float(na_raw)) if na_raw and na_raw.lower() != "na" else 0
            except ValueError:
                na_val = 0

            def _opt(*cols: str) -> Optional[str]:
                v = _get_first_present(row_d, *cols)
                return v if v else None

            # Variable-level concept fields: prefer the longer, more specific column names
            # but fall back to the alternate names present in different schemas.
            concept_code = _opt("VARIABLE CONCEPT CODE")
            concept_name = _opt("VARIABLE CONCEPT NAME")
            omop_id = _opt("VARIABLE OMOP ID")

            # Parse categories directly from CSV (preserves exact text)
            categories: List[VariableCategory] = []
            categorical_raw = str(row_d.get("CATEGORICAL", "")).strip()
            if categorical_raw and categorical_raw.lower() != "na":
                try:
                    parsed = parse_categorical_string(categorical_raw)
                except Exception as cat_exc:
                    logging.warning(
                        f"[{cohort_id}] row {i+2} ({var_name}): could not parse CATEGORICAL "
                        f"'{categorical_raw}': {cat_exc}"
                    )
                    parsed = []

                cat_codes = _split_pipe(str(row_d.get("CATEGORICAL VALUE CONCEPT CODE", "")))
                cat_names = _split_pipe(str(row_d.get("CATEGORICAL VALUE CONCEPT NAME", "")))
                cat_omops = _split_pipe(str(row_d.get("CATEGORICAL VALUE OMOP ID", "")))

                for idx, cat in enumerate(parsed):
                    categories.append(
                        VariableCategory(
                            value=cat.get("value", ""),
                            label=cat.get("label", ""),
                            concept_id=cat_codes[idx].strip() if idx < len(cat_codes) else None,
                            mapped_id=cat_omops[idx].strip() if idx < len(cat_omops) else None,
                            mapped_label=cat_names[idx].strip() if idx < len(cat_names) else None,
                        )
                    )

            # Extract optional SOURCENAME and SOURCE LABEL columns for multi-source cohorts
            source_name_val = _opt("SOURCENAME")
            source_label_val = _opt("SOURCE LABEL")

            variable = CohortVariable(
                var_name=var_name,
                var_label=var_label,
                var_type=var_type or "unknown",
                count=count_val,
                max=_opt("MAX"),
                min=_opt("MIN"),
                units=_opt("UNITS"),
                visits=_opt("VISITS"),
                visit_concept_name=_opt("VISIT CONCEPT NAME"),
                visit_concept_code=_opt("VISIT CONCEPT CODE"),
                visit_omop_id=_opt("VISIT OMOP ID"),
                formula=_opt("FORMULA"),
                definition=_opt("DEFINITION"),
                concept_id=concept_code,
                concept_code=concept_code,
                concept_name=concept_name,
                omop_id=omop_id,
                mapped_id=None,
                mapped_label=None,
                omop_domain=_opt("DOMAIN"),
                source_name=source_name_val,
                source_label=source_label_val,
                additional_context=_opt("ADDITIONAL CONTEXT CONCEPT NAME"),
                unit_concept_name=_opt("UNIT CONCEPT NAME"),
                index=None,
                na=na_val,
                categories=categories,
            )
            new_variables[var_name] = variable
        except Exception as row_exc:
            logging.warning(
                f"[{cohort_id}] error processing row {i+2} while building cache variables: {row_exc}"
            )
            continue

    cohort.variables = new_variables
    cohort.physical_dictionary_exists = True
    logging.info(
        f"Loaded {len(new_variables)} variables for cohort '{cohort_id}' directly from CSV "
        f"({os.path.basename(csv_path)})"
    )
    return True


def initialize_cache_from_excel(excel_filepath: str, user_email: str | None = None) -> None:
    """Initialize the cache directly from the Excel metadata file, bypassing the triplestore.
    
    This is the preferred method for building the cache as it avoids SPARQL complexity
    and ensures data consistency between the source file and the cache.
    
    Args:
        excel_filepath: Path to the cohorts metadata Excel file
        user_email: Email to use for setting can_edit permissions
    """
    global _cohorts_cache, _cache_initialized
    
    import pandas as pd
    from src.config import settings
    
    # Get user email from settings if not provided
    if user_email is None:
        user_email = settings.admins_list[0] if settings.admins_list else ""
    
    logging.info(f"Initializing cache directly from Excel file: {excel_filepath}")
    
    try:
        # Read the Excel file
        df = pd.read_excel(excel_filepath, sheet_name="Descriptions")
        df = df.fillna("")
        # Headers: trimmed, inner whitespace collapsed, lower-cased, so "PI Email Address " or a
        # wrapped "Data provider\nemail address" still match the expected names.
        df.columns = [" ".join(str(c).split()).lower() for c in df.columns]
        
        # An upload without these columns is refused (upload.check_cohorts_sheet);
        # a sheet already on disk from before they existed still loads, without them.
        absent = [c for c in (ICD10_CODE_COLUMN, ICD10_TERM_COLUMN) if c not in df.columns]
        if absent:
            logging.error(f"Cohorts spreadsheet {excel_filepath} lacks the column(s) {absent}: "
                          f"no ICD-10 morbidity tags or filter until a sheet with them is uploaded")

        # Clear existing cache
        clear_cache()
        
        # Process each row to create cohort objects
        for _i, row in df.iterrows():
            # Same reading of the name as the upload (src/upload._sheet_study_name):
            # invisible copy-paste leftovers do not make a name.
            cohort_id = re.sub("[\u200b\u200c\u200d\u2060\ufeff]", "", str(row["study name"])).strip()
            if not cohort_id or cohort_id.lower() == "nan":
                continue  # a row without a study name is not a study
            logging.info(f"Processing cohort: {cohort_id}")
            
            # Create a basic Cohort object.
            # Column names here match the iCARE4CVD Cohorts Excel spreadsheet
            # verbatim (lowercased). study_type is the "Study Type" column
            # (e.g. Observational) and study_design is the "Study Design"
            # column (e.g. Cohort study). They were previously conflated into
            # a single overloaded field.
            cohort = Cohort(
                cohort_id=cohort_id,
                cohort_email=[],
                institution=str(row.get("institute", "")).strip() if pd.notna(row.get("institute")) else "",
                study_type=str(row.get("study type", "")).strip() if pd.notna(row.get("study type")) else "",
                study_design=str(row.get("study design", "")).strip() if pd.notna(row.get("study design")) else "",
                study_participants=normalize_participants(row.get("number of participants")),
                study_population=str(row.get("study population", "")).strip() if pd.notna(row.get("study population")) else "",
                study_duration=str(row.get("study duration", "")).strip() if pd.notna(row.get("study duration")) else "",
                study_ongoing=str(row.get("ongoing", "")).strip().lower() if pd.notna(row.get("ongoing")) else "",
                study_objective=str(row.get("study objective", "")).strip() if pd.notna(row.get("study objective")) else "",
                primary_outcome_spec=str(row.get("primary outcome specification", "")).strip() if pd.notna(row.get("primary outcome specification")) else "",
                secondary_outcome_spec=str(row.get("secondary outcome specification", "")).strip() if pd.notna(row.get("secondary outcome specification")) else "",
                morbidity=str(row.get("morbidity", "")).strip() if pd.notna(row.get("morbidity")) else "",
                study_start=str(row.get("start date", "")).strip() if pd.notna(row.get("start date")) else "",
                study_end=str(row.get("end date", "")).strip() if pd.notna(row.get("end date")) else "",
            )
            
            # Parse gender distribution from "Mixed Sex" column
            if pd.notna(row.get("mixed sex", "")):
                mixed_sex_value = str(row["mixed sex"])
                male_percentage = None
                female_percentage = None
                
                parts = mixed_sex_value.split(";") if ";" in mixed_sex_value else mixed_sex_value.split("and") if "and" in mixed_sex_value else [mixed_sex_value]
                
                for part in parts:
                    part = part.strip().lower().replace(",", ".")
                    value = _extract_number(part)
                    if value is not None:
                        if value < 1.0 and value > 0:
                            value = value * 100
                        value = round(value)
                        
                        if "male" in part and "female" not in part:
                            male_percentage = value
                        elif "female" in part:
                            female_percentage = value
                
                cohort.male_percentage = male_percentage
                cohort.female_percentage = female_percentage
            
            # Parse age distribution from "Age Distribution" column
            if pd.notna(row.get("age distribution", "")):
                age_dist_value = str(row["age distribution"])
                age_groups = {}
                parts = age_dist_value.split(";")
                
                for part in parts:
                    result = _parse_age_distribution_part(part)
                    if result:
                        age_range, percentage = result
                        age_groups[age_range] = percentage
                
                cohort.age_distribution = age_groups
            
            # Contact information. Current column names first ("PI", "PI Email
            # Address", "Data provider", "Data provider email address"), the
            # previous ones ("Administrator ...", "Study Contact Person ...") as
            # fallback for older spreadsheets.
            def _cell(*names: str, lower: bool = False) -> Optional[str]:
                for name in names:
                    v = row.get(name)
                    if pd.notna(v) and str(v).strip():
                        v = str(v).strip()
                        return v.lower() if lower else v
                return None
            cohort.pi = _cell("pi", "administrator")
            cohort.pi_email = _cell("pi email address", "administrator email address", lower=True)
            cohort.data_provider = _cell("data provider", "study contact person")
            cohort.data_provider_email = _cell("data provider email address", "study contact person email address", lower=True)
            # Legacy mirrors, kept for older code and the triplestore builders.
            cohort.administrator = cohort.pi
            cohort.administrator_email = cohort.pi_email
            cohort.study_contact_person = cohort.data_provider
            cohort.study_contact_person_email = cohort.data_provider_email
            
            # cohort_email: the union of both email columns (';'-separated cells
            # allowed). Everyone in it has the cohort's edit/upload privileges.
            emails = []
            for cell in (cohort.pi_email, cohort.data_provider_email):
                for email in (cell or "").split(";"):
                    email = email.strip().lower()
                    if email and email not in emails:
                        emails.append(email)
            cohort.cohort_email = emails
            
            # References
            if pd.notna(row.get("references", "")):
                cohort.references = [ref.strip() for ref in str(row["references"]).split(";") if ref.strip()]
            
            # Additional metadata
            cohort.population_location = str(row.get("population location", "")).strip() if pd.notna(row.get("population location")) else None
            cohort.language = str(row.get("language", "")).strip() if pd.notna(row.get("language")) else None
            cohort.data_collection_frequency = str(row.get("frequency of data collection", "")).strip() if pd.notna(row.get("frequency of data collection")) else None
            cohort.interventions = str(row.get("interventions", "")).strip() if pd.notna(row.get("interventions")) else None

            # Additional free-text fields from the spreadsheet. All stored as
            # strings (even when they look numeric, e.g. "enrolled with cvd (%)").
            cohort.anonymisation_technique = str(row.get("anonymisation/pseudonymization technique", "")).strip() if pd.notna(row.get("anonymisation/pseudonymization technique")) else None
            cohort.dataset_format = str(row.get("dataset format", "")).strip() if pd.notna(row.get("dataset format")) else None
            cohort.coding_system = str(row.get("coding system", "")).strip() if pd.notna(row.get("coding system")) else None
            cohort.comparator = str(row.get("comparator", "")).strip() if pd.notna(row.get("comparator")) else None
            # Dec-2026 columns: ICD-10 codes and terms of the study's morbidities.
            cohort.morbidity_icd10_codes = split_semicolon_list(row.get(ICD10_CODE_COLUMN))
            cohort.morbidity_icd10_terms = split_semicolon_list(row.get(ICD10_TERM_COLUMN))
            # Oct-2025 column ("data access" and "data available in dec" are not kept)
            cohort.available_data_types = str(row.get("available data types", "")).strip() if pd.notna(row.get("available data types")) else None
            cohort.race_ethnicity = str(row.get("race/ethnicity", "")).strip() if pd.notna(row.get("race/ethnicity")) else None
            cohort.enrolled_with_diabetes = str(row.get("enrolled with diabetes", "")).strip() if pd.notna(row.get("enrolled with diabetes")) else None
            cohort.enrolled_with_cvd = str(row.get("enrolled with cvd (%)", "")).strip() if pd.notna(row.get("enrolled with cvd (%)")) else None
            cohort.part_of_study = str(row.get("part of study", "")).strip() if pd.notna(row.get("part of study")) else None
            
            # Inclusion / exclusion criteria.
            #
            # Columns follow the pattern "<something> inclusion criterion" /
            # "<something> exclusion criterion" in the spreadsheet. We discover
            # them by substring match and route by keyword into the matching
            # Cohort.*_inclusion / *_exclusion field.
            #
            # Two quirks handled here:
            #   1. "health  status exclusion criterion" has two spaces between
            #      "health" and "status" in the sheet. We collapse any run of
            #      whitespace to a single space before matching so the double
            #      space does not break the keyword lookup.
            #   2. "surgical procedure history" is an exclusion criterion column
            #      but lacks the "exclusion criterion" suffix, so we treat any
            #      column starting with that phrase as the surgical-history
            #      exclusion field.
            inclusion_keyword_to_field = [
                ("clinically relevant exposure", "clinically_relevant_exposure_inclusion"),
                ("use of medication", "use_of_medication_inclusion"),
                ("hospital patient", "hospital_patient_inclusion"),
                ("family status", "family_status_inclusion"),
                ("health status", "health_status_inclusion"),
                ("age group", "age_group_inclusion"),
                ("age", "age_group_inclusion"),
                ("bmi", "bmi_range_inclusion"),
                ("ethnicity", "ethnicity_inclusion"),
                ("sex", "sex_inclusion"),
            ]
            exclusion_keyword_to_field = [
                ("clinically relevant exposure", "clinically_relevant_exposure_exclusion"),
                ("surgical procedure history", "surgical_procedure_history_exclusion"),
                ("limited life expectancy", "limited_life_expectancy_exclusion"),
                ("need for surgery", "need_for_surgery_exclusion"),
                ("health status", "health_status_exclusion"),
                ("bmi", "bmi_range_exclusion"),
            ]

            def _pick_field(col_name_lc: str, mapping):
                for keyword, field in mapping:
                    if keyword in col_name_lc:
                        return field
                return None

            for col in row.index:
                col_lc = re.sub(r"\s+", " ", str(col).lower()).strip()
                raw = row.get(col)
                if not pd.notna(raw):
                    continue
                value = str(raw).strip()
                if not value or value.lower() == "not applicable":
                    continue

                if "inclusion criterion" in col_lc:
                    field = _pick_field(col_lc, inclusion_keyword_to_field)
                elif "exclusion criterion" in col_lc:
                    field = _pick_field(col_lc, exclusion_keyword_to_field)
                elif col_lc.startswith("surgical procedure history"):
                    # "surgical procedure history" column lacks the trailing
                    # "exclusion criterion" in the spreadsheet but is still an
                    # exclusion field.
                    field = "surgical_procedure_history_exclusion"
                else:
                    continue

                if field and hasattr(cohort, field) and not getattr(cohort, field):
                    setattr(cohort, field, value)
            
            # Set can_edit permissions
            user_email_lower = user_email.lower() if user_email else ""
            is_admin = user_email_lower in [email.lower() for email in settings.admins_list]
            is_cohort_owner = user_email_lower in [email.lower() for email in cohort.cohort_email]
            is_administrator = cohort.administrator_email and user_email_lower == cohort.administrator_email.lower()
            is_contact_person = cohort.study_contact_person_email and user_email_lower == cohort.study_contact_person_email.lower()
            cohort.can_edit = is_admin or is_cohort_owner or is_administrator or is_contact_person
            
            # Add to cache
            _cohorts_cache[cohort_id] = cohort
        
        # Now load variables from data dictionary files for each cohort
        logging.info("Loading variables from data dictionary files...")
        cohorts_folder = os.path.join(settings.data_folder, "cohorts")
        if os.path.exists(cohorts_folder):
            for cohort_id in _cohorts_cache.keys():
                cohort_folder = os.path.join(cohorts_folder, cohort_id)
                if os.path.isdir(cohort_folder):
                    try:
                        # Find the latest data dictionary file
                        from src.upload import get_latest_datadictionary
                        latest_dict_file = get_latest_datadictionary(cohort_folder)
                        if latest_dict_file:
                            logging.info(f"Loading variables for {cohort_id} from {os.path.basename(latest_dict_file)}")
                            # Read the CSV directly — no RDF/SPARQL involved.
                            build_cohort_variables_from_csv(cohort_id, latest_dict_file)
                        else:
                            logging.info(f"No data dictionary found for {cohort_id}")
                    except Exception as e:
                        logging.warning(f"Failed to load variables for {cohort_id}: {e}")
        
        # Derive the EDA output markers (eda_version / has_longitudinal) for every
        # cohort from its DCR output folder. This path stores cohorts directly in
        # the cache (not via add_cohort_to_cache), so the markers are applied here.
        for _cohort in _cohorts_cache.values():
            apply_eda_status(_cohort)
        
        # Mark cache as initialized
        _cache_initialized = True
        
        # Save to disk
        save_cache_to_disk()
        
        logging.info(f"Successfully initialized cache from Excel with {len(_cohorts_cache)} cohorts")
        
    except Exception as e:
        logging.error(f"Error initializing cache from Excel: {e}", exc_info=True)
        raise
