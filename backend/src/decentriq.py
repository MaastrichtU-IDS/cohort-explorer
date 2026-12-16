import csv
import re
from copy import deepcopy
from typing import Any
import fcntl
import os, json
import logging # Add logging import
import threading
import zipfile
import tempfile
from importlib.metadata import version, PackageNotFoundError

import decentriq_platform as dq
from decentriq_platform.analytics import (
    AnalyticsDcrBuilder,
    Column,
    FileContent,
    FormatType,
    PreviewComputeNodeDefinition,
    PythonComputeNodeDefinition,
    PythonEnvironmentComputeNodeDefinition,
    ProxyConfiguration,
    RComputeNodeDefinition,
    RawDataNodeDefinition
)
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse

from src.auth import get_current_user
from src.config import settings
from src.analysis_dcr_logging import log_dcr_event, read_events
from src.eda_scripts import c1_data_dict_check, c2_save_to_json, c3_eda_data_profiling, longitudinal_analysis, shuffle_data
from src.analysisDCR_scripts import data_fragment_script, visualization_script, merge_datasets_script, merged_data_fragment_script, merged_data_overview_script, merged_airlock_example_script, merge_overview_node_name, r_packages_script, r_ca_bundle_content, R_PACKAGES_NODE_NAME, R_CRAN_DOMAINS, R_CA_BUNDLE_FILE
from src.mapping import resolve_selected_mapping_files
from src.models import Cohort
from src.utils import retrieve_cohorts_metadata, split_emails
from datetime import datetime

router = APIRouter()

logger = logging.getLogger(__name__)
try:
    logger.info("decentriq-platform version: %s", version("decentriq-platform"))
except PackageNotFoundError:
    logger.warning("decentriq-platform is not installed")

# Custom Python environment for the merge node (see merge_node_name).
# The environment installs the `cohortpool` package directly from GitHub so it is
# available inside the enclave.
MERGE_ENV_NAME = "cohortpool_env"
# ALWAYS pin to an exact commit. Decentriq caches built environments by their
# requirements text, so an unpinned URL keeps serving a stale cohortpool build
# even in newly created DCRs (this bit us: main had the new pool() API but the
# enclave kept installing an old snapshot -> TypeError at the pool() call).
# Bump this SHA deliberately, together with any embedded-script changes the new
# cohortpool version requires; the changed requirements string forces a fresh
# environment build.
COHORTPOOL_COMMIT = "d73c8458f813f3d7e54688a7693e73c687b1ce6a"  # cohortpool main, 7 Sep 2026
# cohortpool is a private repo, so a GitHub Personal Access Token (PAT) with repo
# read scope must be embedded in the pip-installable Git URL for the enclave to
# fetch and install it. The token is loaded from the COHORTPOOL_GITHUB_TOKEN env var.
if settings.cohortpool_github_token:
    COHORTPOOL_GITHUB_URL = (
        f"git+https://{settings.cohortpool_github_token}@github.com/komi786/cohortpool.git"
        f"@{COHORTPOOL_COMMIT}"
    )
else:
    logger.warning(
        "COHORTPOOL_GITHUB_TOKEN is not set; cohortpool install from the private "
        "repo will fail in the enclave."
    )
    COHORTPOOL_GITHUB_URL = f"git+https://github.com/komi786/cohortpool.git@{COHORTPOOL_COMMIT}"
# NOTE (learned the hard way): the enclave puts its SYSTEM site-packages ahead
# of the custom environment on sys.path, so requirements here can only ADD
# packages — they can never override one the base image ships. We tried
# installing numpy>=2 to escape the system numpy 1.x; it installed fine but the
# system copy still won (traceback kept showing /system/.../numpy). For now
# (as of Aug 2026), version-sensitive fixes therefore have to land in
# cohortpool itself (or be shimmed in the merge script, see
# merge_datasets_script); stack pins added here will not take effect while
# that path precedence holds.
# matplotlib is pinned so the merge node draws with a known-modern API
# (the boxplot tick-label keyword was renamed in 3.9). NOTE the path
# precedence caveat below: this can only take effect if the base image does
# not already ship matplotlib.
MERGE_ENV_REQUIREMENTS = f"{COHORTPOOL_GITHUB_URL}\nmatplotlib>=3.9\n"


def merge_node_name(n_cohorts: int, use_shuffled: bool = False) -> str:
    """Name of the merge compute node: it states how many cohorts are pooled
    ("merging-3-cohorts") and, when the shuffled samples are pooled instead of
    the full cohort data, says so ("merging-3-cohorts-shuffled-samples"). Every
    downstream node (fragment, airlock chain, example) is given this name as
    the folder to read under /input/, so nothing else may hardcode it.
    """
    base = f"merging-{n_cohorts}-cohort{'s' if n_cohorts != 1 else ''}"
    return f"{base}-shuffled-samples" if use_shuffled else base


# Fixed airlock percentage for the merged/pooled dataset fragment. Deliberately
# hardcoded (independent of the per-cohort airlock settings); make it a request
# parameter if the need ever comes up.
MERGED_AIRLOCK_PERCENTAGE = 20


def parse_merge_cohorts(cohorts_request: dict[str, Any]) -> list[str] | None:
    """The request's `merge_cohorts` (cohort ids the wizard's checkbox list left
    ticked), or None when the field is absent or not a list, meaning every
    cohort of the DCR."""
    value = cohorts_request.get("merge_cohorts")
    if not isinstance(value, list):
        return None
    return [str(c) for c in value]


def dcr_data_owner_emails(cohort: Cohort) -> list[str]:
    """Who is invited into a DCR as the cohort's data owner: the data
    providers (the spreadsheet's "Data provider email address" column), not
    the PI. The PI keeps every other privilege (editing, uploads) through
    cohort_email. A cohort with no data provider listed falls back to all its
    owner emails, so no room is created without a data owner for a cohort."""
    providers = split_emails(getattr(cohort, "data_provider_email", None))
    return providers or split_emails(cohort.cohort_email, cohort.administrator_email)


def get_cohort_schema(cohort_dict: Cohort) -> list[Column]:
    """Convert cohort variables to Decentriq schema"""
    schema = []
    for variable_id, variable_info in cohort_dict.variables.items():
        prim_type = FormatType.STRING
        if variable_info.var_type == "FLOAT":
            prim_type = FormatType.FLOAT
        if variable_info.var_type == "INT":
            prim_type = FormatType.INTEGER
        # If we want to get na from data dictionary (removed for demo)
        # nullable = bool(variable_info.na != 0)

        schema.append(Column(name=variable_id, format_type=prim_type, is_nullable=True))
    return schema

metadatadict_cols_schema2 = [
    Column(name="VARIABLENAME", format_type=FormatType.STRING, is_nullable=True),
    Column(name="VARIABLELABEL", format_type=FormatType.STRING, is_nullable=True),
    Column(name="VARTYPE" , format_type=FormatType.STRING, is_nullable=True),
    Column(name="UNITS", format_type=FormatType.STRING, is_nullable=True),
    Column(name="CATEGORICAL", format_type=FormatType.STRING, is_nullable=True),
    Column(name="MISSING", format_type=FormatType.STRING, is_nullable=True),
    Column(name="COUNT", format_type=FormatType.INTEGER, is_nullable=True),
    Column(name="NA", format_type=FormatType.INTEGER, is_nullable=True),
    Column(name="MIN", format_type=FormatType.STRING, is_nullable=True),
    Column(name="MAX", format_type=FormatType.STRING, is_nullable=True),
    #Column(name="Definition", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Formula", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Categorical Value Concept Code", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Categorical Value Concept Name", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Categorical Value OMOP ID", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Variable Concept Code", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Variable Concept Name", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Variable OMOP ID", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Additional Context Concept Name", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Additional Context Concept Code", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Additional Context OMOP ID", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Unit Concept Name", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Unit Concept Code", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Unit OMOP ID", format_type=FormatType.INTEGER, is_nullable=True),
    Column(name="Domain", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Visits", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Visit OMOP ID", format_type=FormatType.INTEGER, is_nullable=True),
    Column(name="Visit Concept Name", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Visit Concept Code", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Device", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Sensor", format_type=FormatType.STRING, is_nullable=True),
    Column(name="Wearer Location", format_type=FormatType.STRING, is_nullable=True)
]

metadatadict_cols_schema1 = metadatadict_cols_schema2[0:-3]

def identify_cohort_meta_schema(cohort):
    """
    Helper function to identify the appropriate metadata schema for a cohort
    by reading the first line of the metadata dictionary file and counting columns.
    
    Args:
        cohort: Cohort object with metadata_filepath property
        
    Returns:
        The appropriate metadata dictionary columns schema (schema1 or schema2)
    """
    try:
        metadata_file_path = cohort.metadata_filepath
        if not metadata_file_path or not os.path.exists(metadata_file_path):
            print(f"Warning: Metadata file not found for cohort {cohort.cohort_id}. Using schema1 as default.")
            return metadatadict_cols_schema1
            
        with open(metadata_file_path, "rb") as data:
            header = data.readline().decode('utf-8')
            column_count = len(header.split(","))
            print(f"Metadata file for cohort {cohort.cohort_id} has {column_count} columns")
            
            # If the header has at least as many columns as the second schema, use the second schema
            if column_count >= len(metadatadict_cols_schema2):
                return metadatadict_cols_schema2
            else:
                return metadatadict_cols_schema1
    except FileNotFoundError:
        print(f"Warning: Could not find metadata file for cohort {cohort.cohort_id}. Using schema1 as default.")
        return metadatadict_cols_schema1
    except Exception as e:
        print(f"Error identifying metadata schema for cohort {cohort.cohort_id}: {str(e)}. Using schema1 as default.")
        return metadatadict_cols_schema1

def dictionary_structure_problem(path: str) -> str | None:
    """What the clean-room scripts would stop on in this dictionary file, as the
    lines of their message, or None when they can use it. The same reader and
    check as inside the rooms (dcr_table_loader.load_table, check_dictionary),
    so that a room is not created only to stop on its dictionary."""
    from src.dcr_table_loader import StructureProblem, check_dictionary, load_table

    try:
        dictionary, _info = load_table(path)
        check_dictionary(dictionary)
    except StructureProblem as e:
        return "\n".join("- " + p for p in e.problems)
    return None


def compute_room_dictionary_problems(cohort_ids: list[str]) -> list[str]:
    """For a compute room: per cohort, what its scripts would stop on in the
    dictionary the room is given (the cohort folder's latest one), or that
    there is none to give."""
    from src.upload import get_latest_datadictionary

    problems = []
    for cohort_id in cohort_ids:
        path = get_latest_datadictionary(os.path.join(settings.cohort_folder, cohort_id))
        if not path or not os.path.exists(path):
            problems.append(f"{cohort_id}: there is no data dictionary on the server to give to the room.")
            continue
        problem = dictionary_structure_problem(path)
        if problem:
            problems.append(f"{cohort_id}: its data dictionary ({os.path.basename(path)}) does not have the "
                            f"structure the clean-room scripts expect.\n{problem}")
    return problems


# https://docs.decentriq.com/sdk/python-getting-started
def create_provision_dcr(
    user: Any,
    cohort: Cohort,
    additional_analysts: list[str] = None,
    excluded_data_owners: list[str] = None,
    stratifier_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Initialize a Data Clean Room in Decentriq when a new cohort is uploaded.

    Args:
        additional_analysts: Extra analyst emails. They become data owners of
            all nodes EXCEPT the raw cohort data node (i.e. metadata + compute nodes).
        excluded_data_owners: Data owner emails to exclude from the DCR entirely.
        stratifier_config: Options for the stratified analysis embedded in the
            c3 EDA script: {"excluded_defaults": ["sex"|"age", ...],
            "custom_variables": ["varname", ...]}. Baked into the script at
            provision time.
    """
    # Request emails trimmed and lower-cased (split_emails), like every other
    # address that reaches Decentriq: a case difference must never create a
    # second participant or defeat an exclusion.
    additional_analysts = split_emails(additional_analysts)
    excluded_data_owners = split_emails(excluded_data_owners)
    # The creator must never be excluded from their own DCR.
    creator_email = (user["email"] or "").strip().lower()
    excluded_data_owners = [e for e in excluded_data_owners if e != creator_email]
    import time
    start_time = time.time()
    logging.info(f"[TIMING] Starting DCR provisioning for {cohort.cohort_id}")
    
    # Establish connection to Decentriq
    t0 = time.time()
    client = dq.create_client(settings.decentriq_email, settings.decentriq_token)
    logging.info(f"[TIMING] Client creation took {time.time() - t0:.2f}s")

    # Creation of a Data Clean Room (DCR)
    dcr_title = f"iCARE4CVD DCR provision {cohort.cohort_id}"
    builder = (
        AnalyticsDcrBuilder(client=client)
            .with_name(dcr_title)
            # The service account is the DCR's only manager (owner): it can stop the
            # DCR on a user's behalf. Users take part as data owners / analysts.
            .with_owner(settings.decentriq_email)
            .with_description(f"A data clean room to provision the data for the {cohort.cohort_id} cohort")
    )

    # Create data node for Cohort Data
    data_node_id = cohort.cohort_id.replace(" ", "-")
    #print("\n\nIn create_provision_dcr - columns from get_cohort_schema: ", get_cohort_schema(cohort))
    builder.add_node_definition(
        #TableDataNodeDefinition(name=data_node_id, columns=get_cohort_schema(cohort), is_required=False)
        #https://docs.decentriq.com/sdk/guides/advanced-analytics-dcr/create_dcr
        RawDataNodeDefinition(name=data_node_id, is_required=True)
    )

    metadata_file_to_upload = cohort.metadata_filepath
    if not metadata_file_to_upload or not os.path.exists(metadata_file_to_upload):
        raise FileNotFoundError(f"Physical metadata CSV file for cohort {cohort.cohort_id} not found at expected path: {metadata_file_to_upload or '[No path determined]'}")
    # The room's scripts stop on a dictionary they cannot use; the same check
    # runs here first, so that no room is created only to stop.
    problem = dictionary_structure_problem(metadata_file_to_upload)
    if problem:
        raise HTTPException(status_code=422, detail=(
            f"The data clean room for {cohort.cohort_id} was not created: its data dictionary "
            f"({os.path.basename(metadata_file_to_upload)}) does not have the structure the clean-room "
            f"scripts expect.\n{problem}"))

    # The dictionary is a file node, mounted as uploaded (header included) at
    # /input/<cohort>-metadata and read by column NAME by the scripts (the shared
    # reader, dcr_table_loader). It used to be a table node, whose columns took
    # their names from a fixed schema by POSITION, so a dictionary with its
    # columns in another order was read under the wrong names.
    metadata_node_id = f"{data_node_id}-metadata"
    builder.add_node_definition(
        RawDataNodeDefinition(name=metadata_node_id, is_required=True)
    )

    # Add scripts that perform EDA to get info about the dataset as a PNG image
    t0 = time.time()
    builder.add_node_definition(
        PythonComputeNodeDefinition(name="c1_data_dict_check", script=c1_data_dict_check(cohort.cohort_id), dependencies=[metadata_node_id, data_node_id])
    )
    builder.add_node_definition(
        PythonComputeNodeDefinition(name="c2_save_to_json", script=c2_save_to_json(cohort.cohort_id), dependencies=[metadata_node_id, data_node_id])
    )
    # This one is auto run by the last script c3_eda_data_profiling:
    #builder.add_node_definition(
    #    PythonComputeNodeDefinition(name="c3_map_missing_do_not_run", script=c3_map_missing_do_not_run(cohort.cohort_id), dependencies=[metadata_node_id, data_node_id, "c2_save_to_json"])
    #)
    builder.add_node_definition(
        PythonComputeNodeDefinition(name="c3_eda_data_profiling", script=c3_eda_data_profiling(cohort.cohort_id, stratifier_config), dependencies=["c1_data_dict_check", "c2_save_to_json", metadata_node_id, data_node_id])
    )
    builder.add_node_definition(
        PythonComputeNodeDefinition(name="longitudinal_analysis", script=longitudinal_analysis(cohort.cohort_id), dependencies=["c1_data_dict_check", "c2_save_to_json", metadata_node_id, data_node_id])
    )
    builder.add_node_definition(
        PythonComputeNodeDefinition(name="shuffle_data", script=shuffle_data(cohort.cohort_id), dependencies=[metadata_node_id, data_node_id])
    )
    logging.info(f"[TIMING] Adding 5 EDA script nodes took {time.time() - t0:.2f}s")

    # The formal data owners: the cohort's data providers (see dcr_data_owner_emails).
    formal_owners = set(dcr_data_owner_emails(cohort))

    # Track all participants already added to the builder to avoid duplicates
    added_participants: set[str] = set()

    # Add permissions for data owners
    all_participants = set(formal_owners)
    if settings.dev_mode:
        all_participants = set()
        print(f"Dev mode, only adding {user['email']} as data owner")

    # Remove excluded data owners
    all_participants = {p for p in all_participants if p not in excluded_data_owners}

    for participant in all_participants:
        print(f"Adding {participant} as data owner and analyst")
        builder.add_participant(
            participant,
            data_owner_of=[data_node_id, metadata_node_id],
            # Permission to run scripts:
            analyst_of=["c1_data_dict_check", "c2_save_to_json", "c3_eda_data_profiling", "longitudinal_analysis", "shuffle_data"],
        )
        added_participants.add(participant)

    # The creator is added as an analyst. If they are a formal data owner
    # (and not excluded), they were already added above as a full data owner.
    # If not, they get analyst-only privileges (data owner of metadata only).
    analyst_node_ids = [metadata_node_id]
    creator_is_formal_owner = user["email"] in formal_owners and user["email"] not in excluded_data_owners

    if not creator_is_formal_owner and user["email"] not in excluded_data_owners and user["email"] not in added_participants:
        print(f"Creator {user['email']} is not a formal data owner — adding as analyst only")
        builder.add_participant(
            user["email"],
            data_owner_of=analyst_node_ids,
            analyst_of=["c1_data_dict_check", "c2_save_to_json", "c3_eda_data_profiling", "longitudinal_analysis", "shuffle_data"],
        )
        added_participants.add(user["email"])

    # Add additional analysts as data owners of metadata + compute nodes,
    # but NOT the raw cohort data node.
    for analyst_email in additional_analysts:
        if analyst_email and analyst_email not in excluded_data_owners and analyst_email not in added_participants:
            print(f"Adding {analyst_email} as additional analyst (data owner of metadata only)")
            builder.add_participant(
                analyst_email,
                data_owner_of=analyst_node_ids,
                analyst_of=["c1_data_dict_check", "c2_save_to_json", "c3_eda_data_profiling", "longitudinal_analysis", "shuffle_data"],
            )
            added_participants.add(analyst_email)

    if settings.decentriq_email not in added_participants:
        builder.add_participant(settings.decentriq_email, 
                                analyst_of=["c1_data_dict_check", "c2_save_to_json", "c3_eda_data_profiling", "longitudinal_analysis", "shuffle_data"],
                                data_owner_of=[metadata_node_id])
        added_participants.add(settings.decentriq_email)

    # Build and publish DCR
    t0 = time.time()
    dcr_definition = builder.build()
    logging.info(f"[TIMING] Building DCR definition took {time.time() - t0:.2f}s")

    #for debugging:
    print("NOW INSIDE THE provision function!!!", datetime.now())
    print("User ", user)
    with open(f"dcr_{data_node_id}_representation.json", "w") as f:
        json.dump({ "dataScienceDataRoom": dcr_definition._get_high_level_representation() }, f)
    
    t0 = time.time()
    dcr = client.publish_analytics_dcr(dcr_definition)
    logging.info(f"[TIMING] Publishing DCR to Decentriq took {time.time() - t0:.2f}s")
    dcr_url = f"https://platform.decentriq.com/datarooms/p/{dcr.id}"

    # Now the DCR has been created we can upload the metadata file and run computations
    try:
        t0 = time.time()
        key = dq.Key()  # generate an encryption key with which to encrypt the dataset
        metadata_node = dcr.get_node(metadata_node_id)
        
        # The cohort.metadata_filepath property might raise FileNotFoundError
        # This ensures we attempt to get the path within the try-except block
        metadata_file_to_upload = cohort.metadata_filepath 
        
        # Double check existence, though property should raise if not found by its criteria
        if not metadata_file_to_upload or not os.path.exists(metadata_file_to_upload):
             raise FileNotFoundError(f"Physical metadata CSV file for cohort {cohort.cohort_id} not found at expected path: {metadata_file_to_upload or '[No path determined]'}")

        # Uploaded as stored, header included: the scripts read the columns by name.
        t1 = time.time()
        with open(metadata_file_to_upload, "rb") as data:
            metadata_node.upload_and_publish_dataset(data, key, f"{metadata_node_id}.csv")
        logging.info(f"[TIMING] Uploading and publishing metadata to DCR took {time.time() - t1:.2f}s")
        logging.info(f"[TIMING] Total metadata upload process took {time.time() - t0:.2f}s")

    except FileNotFoundError as e:
        logging.error(f"Decentriq DCR provisioning: Metadata file not found for cohort {cohort.cohort_id}. Detail: {e}")
        raise HTTPException(
            status_code=400, 
            detail=f"Cannot create DCR: The metadata dictionary file for cohort '{cohort.cohort_id}' could not be found on the server. Please upload it first via Step 1."
        )
    except Exception as e: 
        logging.error(f"Decentriq DCR provisioning: Error processing metadata for {cohort.cohort_id}. Detail: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred while preparing metadata for Decentriq for cohort '{cohort.cohort_id}': {str(e)}"
        )

    #print("columns of the metadata node: ", metadata_node.columns)

    #data_node = dcr.get_node(data_node_id)
    #print("columns of the data node: ", data_node.columns)

    #logging the creation of the DCR:
    
    update_provision_log({"DCR_id": dcr.id, "DCR_url": dcr_url,
                        "cohort_id": cohort.cohort_id,
                      "User": user["email"], "Prov Time":str(datetime.now()),
                      "Metadata file path":cohort.metadata_filepath})

    total_time = time.time() - start_time
    logging.info(f"[TIMING] *** TOTAL DCR provisioning for {cohort.cohort_id} took {total_time:.2f}s ***")

    return {
        "message": f"Data Clean Room for {cohort.cohort_id} provisioned at {dcr_url}",
        "identifier": cohort.cohort_id,
        "dcr_url": dcr_url,
        "dcr_title": dcr_title,
        **cohort.dict(),
    }


def pandas_script_filter_cohort_vars(cohort: Cohort, requested_vars: list[str], df_var: str) -> str:
    """Generate pandas script for filtering variables"""
    if len(requested_vars) <= len(cohort.variables):
        filter_columns_script = f"{df_var} = {df_var}[{requested_vars}]\n"
    return filter_columns_script


def pandas_script_merge_cohorts(merged_cohorts: dict[str, list[str]], all_cohorts: dict[str, Cohort]) -> str:
    """Generate pandas script for merging cohorts on variables mapped_id"""
    # TODO: to be fixed, just here as a starter example
    merge_script = ""
    dfs_to_merge = []
    for cohort_id, vars_requested in merged_cohorts.items():
        if cohort_id not in all_cohorts:
            raise ValueError(f"Cohort {cohort_id} does not exist.")
        df_name = f"df_{cohort_id}"
        vars_mapped = [f"'{var}'" for var in vars_requested]
        dfs_to_merge.append(df_name)
        merge_script += f"{df_name} = pd.DataFrame({cohort_id})[{vars_mapped}]\n"
    # Assuming all dataframes have a common column for merging
    merge_script += f"merged_df = pd.concat([{', '.join(dfs_to_merge)}], ignore_index=True)\n"
    return merge_script


def find_patient_id_variable(cohort_id: str) -> str | None:
    """Find the patient ID variable in a cohort using SNOMED code (preferred) or OMOP ID (fallback).

    Searches for:
    1. SNOMED code snomed:184107009 (preferred) - checks concept_code field
    2. OMOP ID 4086934 or 40757164 - checks omop_id field
    3. OMOP concept code omop:4086934 / omop:40757164 (last fallback) - checks concept_code field

    Args:
        cohort_id: The ID of the cohort to search in
        
    Returns:
        The variable name if found, None otherwise
    """
    import time
    start_time = time.time()
    
    # Patient ID identifiers (in order of preference)
    SNOMED_PATIENT_ID = "snomed:184107009"
    OMOP_PATIENT_IDS = ("4086934", "40757164")
    
    try:
        from src.cohort_cache import get_cohorts_from_cache
        from src.config import settings
        
        admin_email = settings.admins_list[0] if settings.admins_list else None
        cached_cohorts = get_cohorts_from_cache(admin_email)
        cache_time = time.time()
        
        if cohort_id not in cached_cohorts:
            elapsed = time.time() - start_time
            logging.warning(f"Cohort {cohort_id} not found in cache (took {elapsed:.3f}s)")
            return None
            
        cohort = cached_cohorts[cohort_id]
        
        if not hasattr(cohort, 'variables') or not cohort.variables:
            elapsed = time.time() - start_time
            logging.info(f"No variables in cohort {cohort_id} (took {elapsed:.3f}s)")
            return None
        
        # Log sample of concept_codes and omop_ids for debugging
        sample_codes = []
        for var_name, variable in list(cohort.variables.items())[:5]:
            code = getattr(variable, 'concept_code', None)
            omop = getattr(variable, 'omop_id', None)
            sample_codes.append(f"{var_name}=(code={code}, omop={omop})")
        logging.info(f"Searching for patient ID in cohort {cohort_id}. Sample codes: {sample_codes}")
        
        # First pass: look for SNOMED code (preferred)
        for var_name, variable in cohort.variables.items():
            concept_code = getattr(variable, 'concept_code', None)
            if concept_code:
                concept_code_str = str(concept_code).strip().lower()
                if SNOMED_PATIENT_ID.lower() in concept_code_str or "184107009" in concept_code_str:
                    elapsed = time.time() - start_time
                    logging.info(f"Found patient ID variable '{var_name}' with SNOMED code {concept_code} in cohort {cohort_id} (took {elapsed:.3f}s)")
                    return var_name
        
        # Second pass: look for OMOP ID (fallback)
        for var_name, variable in cohort.variables.items():
            omop_id = getattr(variable, 'omop_id', None)
            if omop_id:
                omop_id_str = str(omop_id).strip()
                if any(omop_id_str == pid or pid in omop_id_str for pid in OMOP_PATIENT_IDS):
                    elapsed = time.time() - start_time
                    logging.info(f"Found patient ID variable '{var_name}' with OMOP ID {omop_id} in cohort {cohort_id} (took {elapsed:.3f}s)")
                    return var_name

        # Third pass (last fallback): the OMOP patient-id concept written into
        # the concept_code field itself (e.g. "omop:4086934"), for variables
        # mapped to the OMOP concept without a SNOMED code or omop_id.
        for var_name, variable in cohort.variables.items():
            concept_code = getattr(variable, 'concept_code', None)
            if concept_code:
                cc = str(concept_code).strip().lower()
                if cc.endswith('.0'):
                    cc = cc[:-2]
                if any(cc == pid or cc == f"omop:{pid}" for pid in OMOP_PATIENT_IDS):
                    elapsed = time.time() - start_time
                    logging.info(f"Found patient ID variable '{var_name}' with OMOP concept code {concept_code} in cohort {cohort_id} (took {elapsed:.3f}s)")
                    return var_name

        elapsed = time.time() - start_time
        logging.info(f"No patient ID variable found in cohort {cohort_id} (took {elapsed:.3f}s)")
        return None
        
    except Exception as e:
        elapsed = time.time() - start_time
        logging.error(f"Error finding patient ID variable in cohort {cohort_id} (took {elapsed:.3f}s): {e}")
        return None


def find_variable_by_omop_id(cohort_id: str, omop_id: str) -> str | None:
    """Find a variable in a cohort by its OMOP ID using the cache.
    
    Note: For patient ID specifically, prefer using find_patient_id_variable() which
    also checks SNOMED codes.
    
    Args:
        cohort_id: The ID of the cohort to search in
        omop_id: The OMOP ID to search for (e.g., "4086934", the patient ID variable)
        
    Returns:
        The variable name if found, None otherwise
    """
    import time
    start_time = time.time()
    
    try:
        from src.cohort_cache import get_cohorts_from_cache
        from src.config import settings
        
        admin_email = settings.admins_list[0] if settings.admins_list else None
        cached_cohorts = get_cohorts_from_cache(admin_email)
        cache_time = time.time()
        
        if cohort_id not in cached_cohorts:
            elapsed = time.time() - start_time
            logging.warning(f"Cohort {cohort_id} not found in cache (took {elapsed:.3f}s)")
            return None
            
        cohort = cached_cohorts[cohort_id]
        
        if hasattr(cohort, 'variables') and cohort.variables:
            for var_name, variable in cohort.variables.items():
                if hasattr(variable, 'omop_id') and variable.omop_id:
                    var_omop_id = str(variable.omop_id).strip()
                    if var_omop_id == omop_id or omop_id in var_omop_id:
                        elapsed = time.time() - start_time
                        logging.info(f"Found variable '{var_name}' with OMOP ID {var_omop_id} in cohort {cohort_id} (took {elapsed:.3f}s)")
                        return var_name
        
        elapsed = time.time() - start_time
        logging.info(f"No variable with OMOP ID {omop_id} found in cohort {cohort_id} (took {elapsed:.3f}s)")
        return None
        
    except Exception as e:
        elapsed = time.time() - start_time
        logging.error(f"Error finding variable with OMOP ID {omop_id} in cohort {cohort_id} (took {elapsed:.3f}s): {e}")
        return None


def remove_id_column_from_shuffled_csv(csv_file_path: str, cohort_id: str) -> bool:
    """Post-process shuffled CSV file by removing the ID variable column.
    
    Uses find_patient_id_variable to identify the patient ID variable (SNOMED or OMOP code)
    and removes that column from the CSV file. Does NOT use pandas to preserve data types.
    
    Args:
        csv_file_path: Path to the shuffled CSV file
        cohort_id: The cohort ID to look up the ID variable
        
    Returns:
        True if column was removed, False otherwise
    """
    try:
        # Find the ID variable name using SNOMED code (preferred) or OMOP ID (fallback)
        id_variable_name = find_patient_id_variable(cohort_id)
        
        if not id_variable_name:
            logging.info(f"No patient ID variable found for cohort {cohort_id}, CSV not modified")
            return False
        
        if not os.path.exists(csv_file_path):
            logging.warning(f"CSV file not found: {csv_file_path}")
            return False
        
        # Read the CSV file without pandas
        rows = []
        id_column_index = None
        
        with open(csv_file_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)
            
            # Find the ID column index (case-insensitive match)
            id_variable_lower = id_variable_name.lower()
            for idx, col_name in enumerate(header):
                if col_name.lower() == id_variable_lower:
                    id_column_index = idx
                    logging.info(f"Found ID column '{col_name}' at index {idx} in shuffled CSV")
                    break
            
            if id_column_index is None:
                logging.info(f"ID column '{id_variable_name}' not found in CSV header, CSV not modified")
                return False
            
            # Remove the ID column from header
            new_header = [col for idx, col in enumerate(header) if idx != id_column_index]
            rows.append(new_header)
            
            # Read and process all data rows, removing the ID column
            for row in reader:
                new_row = [val for idx, val in enumerate(row) if idx != id_column_index]
                rows.append(new_row)
        
        # Write the modified CSV back to the same file
        with open(csv_file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(rows)
        
        logging.info(f"Successfully removed ID column '{id_variable_name}' from {csv_file_path}")
        return True
        
    except Exception as e:
        logging.error(f"Error removing ID column from shuffled CSV {csv_file_path}: {e}")
        return False


async def get_compute_dcr_definition(
    cohorts_request: dict[str, Any],
    user: Any,
    client: Any,
    include_shuffled_samples: bool | dict[str, bool] = True,
    additional_analysts: list[str] = None,
    airlock_settings: dict[str, int] = None,
    dcr_name: str = None,
    excluded_data_owners: list[str] = None,
    selected_mapping_files: list[dict] = None,
    include_mapping_upload_slot: bool = False,
    research_question: str = None,
    merge_use_shuffled: bool = False,
    nocode_analyses: list[dict] = None,
    include_merge_chain: bool = True,
    include_r_packages_node: bool = False,
    r_packages_proxy_liberal: bool = False,
    merge_cohorts: list[str] | None = None,
) -> Any:
    # Request emails trimmed and lower-cased like everywhere else (split_emails,
    # build_dcr_participants), so a casing difference between the session email
    # and the cohort metadata cannot exclude the creator from their own DCR.
    creator_email = (user["email"] or "").strip().lower()
    additional_analysts = [e for e in split_emails(additional_analysts) if e != creator_email]
    excluded_data_owners = [e for e in split_emails(excluded_data_owners) if e != creator_email]
    # A no-code room contains only its data/dictionary nodes (plus shuffled
    # samples if chosen) and the generated analysis node(s): none of the
    # programmer furniture (starter visualization scripts, the merge/pooling
    # chain with its airlock) that a flexible room gets.
    nocode_room = bool(nocode_analyses)
    # A no-code room on shuffled samples needs no full-data nodes at all (the
    # sample nodes are uploaded by the platform); and no room of this kind needs
    # dictionary nodes: the variables' metadata is baked into the analysis spec.
    nocode_shuffled = nocode_room and all((spec or {}).get("data_source") == "shuffled" for spec in nocode_analyses)
    start_time = datetime.now()
    logging.info(f"Starting DCR definition creation for user {user['email']} at {start_time}")
    
    # users = [user["email"]]
    # TODO: cohorts_request could also be a dict of union of cohorts to merge
    # {"cohorts": {"cohort_id": ["var1", "var2"], "merged_cohort3": {"cohort1": ["weight", "sex"], "cohort2": ["gender", "patient weight"]}}}
    # We automatically merge the cohorts, figuring out which variables are the same thanks to mappings
    metadata_start = datetime.now()
    # Use cache for consistency and performance (same as find_variable_by_omop_id)
    from src.cohort_cache import get_cohorts_from_cache
    from src.config import settings
    admin_email = settings.admins_list[0] if settings.admins_list else None
    all_cohorts = get_cohorts_from_cache(admin_email)
    metadata_time = datetime.now() - metadata_start
    logging.info(f"Retrieved cohorts metadata from cache in {metadata_time.total_seconds():.3f}s")

    # Merge/pool chain opt-out (wizard question "Should the DCR include compute
    # nodes to merge and pool the results?"). A single-cohort DCR is always
    # treated as "no": there is nothing to pool. When the chain is off the
    # mapping-file nodes are omitted too - they exist only to feed the merge.
    # Which of the DCR's cohorts feed the merge (wizard checkbox list under the
    # "yes" answer; every cohort by default). None means all of them; names not
    # in the request are ignored. Fewer than two merge cohorts leave nothing to
    # pool, so the chain is omitted, with a warning when the user asked for it.
    requested_cohort_ids = list(cohorts_request.get("cohorts", {}).keys())
    if merge_cohorts is None:
        merge_cohort_ids = list(requested_cohort_ids)
    else:
        wanted = {str(c) for c in merge_cohorts}
        merge_cohort_ids = [c for c in requested_cohort_ids if c in wanted]
    merge_warnings: list[str] = []
    if len(requested_cohort_ids) < 2:
        include_merge_chain = False
    elif include_merge_chain and len(merge_cohort_ids) < 2 and not nocode_room:
        msg = (f"Merge / pooling chain NOT added: {len(merge_cohort_ids)} cohort(s) selected "
               f"for the merge, at least 2 are needed.")
        logging.warning(msg)
        merge_warnings.append(msg)
        include_merge_chain = False
    if not include_merge_chain:
        selected_mapping_files = []
        include_mapping_upload_slot = False
        merge_use_shuffled = False

    # Pre-compute mapping file info for visualization scripts
    # This needs to be done before the cohort loop so we can pass it to visualization_script
    mapping_files_for_viz = []
    selected_mapping_files = selected_mapping_files or []
    for mapping_file in selected_mapping_files:
        cohorts = mapping_file.get('cohorts', [])
        if len(cohorts) >= 2:
            node_name = f"{'_'.join(cohorts)}_mapping"
        else:
            base_name = mapping_file['filename'].replace('.json', '').replace('.csv', '')
            base_name = base_name.replace(' ', '-').replace('(', '').replace(')', '').replace('+', '_')
            node_name = f"mapping_{base_name}"
        mapping_files_for_viz.append({'node_name': node_name})

    # Get metadata for selected cohorts and variables
    selected_cohorts = {}
    for cohort_id, requested_vars in cohorts_request["cohorts"].items():
        cohort_meta = deepcopy(all_cohorts[cohort_id])
        if isinstance(requested_vars, list):
            # Direct cohort variables list
            # NOTE: this block would filter variables only selected by user.
            # We don't want this anymore.
            # Get all cohort and variables metadata for selected variables
            # for var in all_cohorts[cohort_id].variables:
            #     if var not in requested_vars:
            #         del cohort_meta.variables[var]
            selected_cohorts[cohort_id] = cohort_meta
        # elif isinstance(requested_vars, dict):
        #     # Merge operation, need to be implemented on the frontend
        #     pandas_script += pandas_script_merge_cohorts(requested_vars, all_cohorts)
        #     # TODO: add merged cohorts schema to selected_cohorts
        else:
            raise HTTPException(status_code=400, detail=f"Invalid structure for cohort {cohort_id}")


    # Creation of a Data Clean Room (DCR)
    dcr_start = datetime.now()
    data_nodes = []
    metadata_nodes = []
    # Maps cohort_id -> shuffled sample data node name, for cohorts that actually got
    # a shuffled sample node provisioned. Used by the merge/pool node when the user
    # opts to pool the shuffled samples instead of the full cohort data.
    shuffled_nodes = {}
    dcr_count = len(client.get_data_room_descriptions())
    # Use custom DCR name if provided, otherwise use default naming
    if dcr_name and dcr_name.strip():
        dcr_title = dcr_name.strip()
    else:
        dcr_title = f"iCARE4CVD DCR compute {dcr_count+5}" #to avoid issues with duplicate names
    # Append username to DCR title for clarity
    dcr_title = f"{dcr_title} - created by {user['email']}"
    builder = (
        AnalyticsDcrBuilder(client=client)
        .with_name(dcr_title)
        # The service account is the DCR's only manager (owner): it can stop the
        # DCR on a user's behalf. Users take part as data owners / analysts.
        .with_owner(settings.decentriq_email)
        .with_description(
            build_dcr_description(
                research_question,
                list(cohorts_request.get("cohorts", {}).keys()),
                user["email"],
            )
        )
    )
    logging.info(f"DCR builder initialized for {len(cohorts_request['cohorts'])} cohorts")

    # Build participants dictionary using shared function
    participants = build_dcr_participants(
        cohorts_request,
        user["email"],
        all_cohorts,
        additional_analysts,
        excluded_data_owners
    )
    # Invited analysts get exactly the creator's access: every node the creator
    # is granted as the room's requester is granted to them too. What they do
    # NOT get is anything the creator holds as a cohort owner (ownership of a
    # raw data node), which build_dcr_participants assigns from the cohort
    # metadata alone.
    requesters = [creator_email] + [a for a in additional_analysts if a in participants]
    preview_nodes = []
    # Convert cohort variables to decentriq schema
    for cohort_id, cohort in selected_cohorts.items():
        # Create data node for cohort (using RawDataNodeDefinition instead of TableDataNodeDefinition)
        data_node_id = cohort_id.replace(" ", "-")
        if not nocode_shuffled:
            builder.add_node_definition(
                RawDataNodeDefinition(name=data_node_id, is_required=False)
            )
            data_nodes.append(data_node_id)

        # Add a node for the cohort's metadata dictionary
        metadata_node_id = f"{cohort_id.replace(' ', '-')}_metadata_dictionary"
        
        # Use RawDataNodeDefinition (same as data nodes) so the file is mounted
        # directly at /input/<node_name> rather than as a directory.
        # (Not in no-code rooms: the variables' metadata is baked into the spec.)
        if not nocode_room:
            builder.add_node_definition(
                RawDataNodeDefinition(name=metadata_node_id, is_required=False)
            )
        metadata_nodes.append(metadata_node_id)
        
        # Add the requester and invited analysts as data owners of the metadata dictionary node
        for r_email in requesters:
            participants[r_email]["data_owner_of"].add(metadata_node_id)
        
        # Add service account as data owner of metadata node so it can upload files
        if settings.decentriq_email and settings.decentriq_email in participants:
            participants[settings.decentriq_email]["data_owner_of"].add(metadata_node_id)

        # Add data node for shuffled sample if it exists and is requested
        # include_shuffled_samples can be a boolean (legacy) or a dict of cohort_id -> boolean
        should_include_shuffled = False
        if isinstance(include_shuffled_samples, dict):
            should_include_shuffled = include_shuffled_samples.get(cohort_id, False)
        elif include_shuffled_samples:
            should_include_shuffled = True

        # Track whether a shuffled sample data node was actually created for this cohort.
        # Used later to decide whether to add the "test-visualize-shuffled-sample-of-..." compute node.
        shuffled_node_added = False
        if should_include_shuffled:
            storage_dir = os.path.join(settings.data_folder, f"dcr_output_{cohort_id}")
            shuffled_csv = os.path.join(storage_dir, "shuffled_sample.csv")
            
            if os.path.exists(shuffled_csv):
                shuffled_node_id = f"{cohort_id.replace(' ', '-')}_shuffled_sample"
                logging.info(f"Found shuffled sample for {cohort_id}, adding data node: {shuffled_node_id}")
                
                # Use RawDataNodeDefinition for shuffled samples (no schema needed)
                builder.add_node_definition(
                    RawDataNodeDefinition(name=shuffled_node_id, is_required=False)
                )
                shuffled_node_added = True
                shuffled_nodes[cohort_id] = shuffled_node_id
                
                # Add data owners for shuffled sample node (participants already have base nodes from build_dcr_participants)
                # Add requester and invited analysts as data owners
                for r_email in requesters:
                    participants[r_email]["data_owner_of"].add(shuffled_node_id)
                
                # Add service account as data owner of shuffled sample node so it can upload files
                if settings.decentriq_email and settings.decentriq_email in participants:
                    participants[settings.decentriq_email]["data_owner_of"].add(shuffled_node_id)
                
                # Add existing data owners to shuffled sample
                for email, roles in participants.items():
                    if data_node_id in roles["data_owner_of"]:
                        # If they own the data node, they should also own the shuffled sample
                        roles["data_owner_of"].add(shuffled_node_id)
            else:
                logging.info(f"No shuffled sample found for {cohort_id} at {shuffled_csv}")
        else:
            logging.info(f"Shuffled samples not requested for {cohort_id}, skipping node creation")
        
        # Get variable names from the cohort for documentation in the visualization scripts
        cohort_var_names = list(cohort.variables.keys()) if hasattr(cohort, 'variables') and cohort.variables else None

        # If a shuffled sample data node was provisioned for this cohort, add a
        # dedicated visualization script that defaults to the shuffled sample.
        # This is added FIRST (before airlock and full-dataset scripts) so it appears
        # at the top of the cohort's compute scripts list.
        if shuffled_node_added and not nocode_room:
            shuffled_viz_node_name = f"test-visualize-shuffled-sample-of-{cohort_id}"
            shuffled_viz_dependencies = [shuffled_node_id, metadata_node_id]
            # Note: fragment_node_name is not yet defined here, so we pass None.
            # The shuffled-sample viz script doesn't need airlock info anyway.
            shuffled_viz_script = visualization_script(
                None,  # No airlock dependency for shuffled sample viz
                cohort_id,
                cohort_var_names,
                mapping_files_for_viz,
                include_mapping_upload_slot,
                data_source="shuffled",
            )
            builder.add_node_definition(
                PythonComputeNodeDefinition(
                    name=shuffled_viz_node_name,
                    script=shuffled_viz_script,
                    dependencies=shuffled_viz_dependencies,
                )
            )
            # All participants can run the shuffled-sample visualization
            for p_email in participants:
                participants[p_email]["analyst_of"].add(shuffled_viz_node_name)
            logging.info(f"Added shuffled-sample visualization node: {shuffled_viz_node_name}")

        # Get the airlock percentage for this cohort (default to 0 if not specified)
        # A value of 0 means no airlock is requested for this cohort
        airlock_percentage = 0
        if airlock_settings and cohort_id in airlock_settings:
            airlock_percentage = airlock_settings[cohort_id]
        
        # Only create airlock/fragment nodes if airlock is enabled (percentage > 0)
        fragment_node_name = None
        if airlock_percentage > 0:
            # Add data fragment script for this cohort (Dec 2025)
            # This script excludes the ID column and splits the data based on airlock settings
            id_variable_name = find_patient_id_variable(cohort_id)
            
            # Get the data fragment script from the analysisDCR_scripts module
            fragment_script = data_fragment_script(cohort_id, id_variable_name, airlock_percentage)
            fragment_node_name = f"create-airlock-without-outliers-{cohort_id}"
            
            builder.add_node_definition(
                PythonComputeNodeDefinition(
                    name=fragment_node_name,
                    script=fragment_script,
                    dependencies=[data_node_id, metadata_node_id]
                )
            )
            # Add data owners of this cohort's data node as analysts of the fragmentation script
            # (not the requester or other analysts - only data owners can run the fragmentation)
            for p_email, p_roles in participants.items():
                if data_node_id in p_roles["data_owner_of"]:
                    participants[p_email]["analyst_of"].add(fragment_node_name)
            
            # Add a preview (airlock) node for the data fragment
            preview_node_name = f"preview-airlock-{cohort_id}"
            builder.add_node_definition(
                PreviewComputeNodeDefinition(
                    name=preview_node_name,
                    dependency=f"create-airlock-without-outliers-{cohort_id}",
                    quota_bytes=10000000  # 10 MB quota
                )
            )
            # Add the requester and invited analysts as analysts of the preview node
            for r_email in requesters:
                participants[r_email]["analyst_of"].add(preview_node_name)
            # Track the preview node for additional analysts
            preview_nodes.append(preview_node_name)
            logging.info(f"Created airlock nodes for {cohort_id} with {airlock_percentage}% airlock")
        else:
            logging.info(f"Skipping airlock nodes for {cohort_id} (airlock disabled)")

        # Add a visualization script that reads the FULL cohort dataset (the original
        # unprocessed data). The node name makes the data source explicit.
        # (Not in no-code rooms: it is a starter script for programmers.)
        if not nocode_room:
            visualization_node_name = f"visualize-full-dataset-of-{cohort_id}"

            # Visualization script dependencies depend on whether airlock is enabled
            if fragment_node_name:
                viz_dependencies = [data_node_id, metadata_node_id, fragment_node_name]
            else:
                viz_dependencies = [data_node_id, metadata_node_id]

            viz_script = visualization_script(
                fragment_node_name,
                cohort_id,
                cohort_var_names,
                mapping_files_for_viz,
                include_mapping_upload_slot,
                data_source="full",
            )
            builder.add_node_definition(
                PythonComputeNodeDefinition(
                    name=visualization_node_name,
                    script=viz_script,
                    dependencies=viz_dependencies
                )
            )
            # Add all participants as analysts of the visualization script
            for p_email in participants:
                participants[p_email]["analyst_of"].add(visualization_node_name)


    # Add mapping file nodes if any are selected
    mapping_nodes = []
    selected_mapping_files = selected_mapping_files or []
    
    if selected_mapping_files:
        logging.info(f"Adding {len(selected_mapping_files)} mapping file nodes to DCR")
        for mapping_file in selected_mapping_files:
            # Create node name from cohort IDs: cohortID1_cohortID2_mapping
            cohorts = mapping_file.get('cohorts', [])
            if len(cohorts) >= 2:
                node_name = f"{'_'.join(cohorts)}_mapping"
            else:
                # Fallback to old naming if cohorts not available
                base_name = mapping_file['filename'].replace('.json', '').replace('.csv', '')
                base_name = base_name.replace(' ', '-').replace('(', '').replace(')', '').replace('+', '_')
                node_name = f"mapping_{base_name}"
            
            builder.add_node_definition(
                RawDataNodeDefinition(name=node_name, is_required=False)
            )
            mapping_nodes.append({
                'node_name': node_name,
                'filepath': mapping_file['filepath'],
                'display_name': mapping_file.get('display_name', mapping_file['filename']),
                'cohorts': mapping_file.get('cohorts', [])
            })
            
            # Add requester and invited analysts as data owners
            for r_email in requesters:
                participants[r_email]["data_owner_of"].add(node_name)
            
            # Add service account as data owner so it can upload files
            if settings.decentriq_email and settings.decentriq_email in participants:
                participants[settings.decentriq_email]["data_owner_of"].add(node_name)
            
            # Add all participants (data owners and analysts) as owners of mapping nodes
            for email, roles in participants.items():
                roles["data_owner_of"].add(node_name)
            
            logging.info(f"Added mapping node: {node_name} for file: {mapping_file['filepath']}")
    
    # Add CrossStudyMappings upload slot only if explicitly requested
    if include_mapping_upload_slot:
        logging.info("Adding CrossStudyMappings upload slot (explicitly requested)")
        builder.add_node_definition(
            RawDataNodeDefinition(name="CrossStudyMappings", is_required=False)
        )
        for r_email in requesters:
            participants[r_email]["data_owner_of"].add("CrossStudyMappings")
        
        # Add service account as data owner of CrossStudyMappings so it can upload files
        if settings.decentriq_email and settings.decentriq_email in participants:
            participants[settings.decentriq_email]["data_owner_of"].add("CrossStudyMappings")
        
        # Add all participants (data owners and analysts) as owners of CrossStudyMappings
        for email, roles in participants.items():
            roles["data_owner_of"].add("CrossStudyMappings")
    
    # ---- No-code DCR analysis nodes ---------------------------------------
    # Each spec from the no-code DCR wizard becomes one compute node that runs on the
    # FULL cohort data and writes aggregates only (figures/tables with small-cell
    # suppression). Every participant can run it; the service account is among
    # the participants, so the explorer can fetch results for the wizard's viewer.
    from src.nocode_scripts import nocode_analysis_script, nocode_node_name

    # merge_warnings (defined above): human-readable notes about how the room was
    # assembled (cohorts excluded from the merge, shuffled samples missing, chain
    # omitted). Returned to the caller so the wizard can show them instead of
    # the room silently changing shape.
    nocode_node_names: list[str] = []
    for gi, gspec in enumerate(nocode_analyses or [], start=1):
        gspec = dict(gspec)
        g_cohorts = [c for c in (gspec.get("cohorts") or []) if c in selected_cohorts]
        if not g_cohorts:
            logging.warning(f"No-code DCR analysis {gi}: none of its cohorts are in this DCR; skipped")
            continue
        gspec["cohorts"] = g_cohorts
        # Data source: the full cohort data nodes, or — for code-testing only —
        # the shuffled sample nodes (uploaded by the platform, so the data owners
        # need not provision anything).
        use_shuffled = gspec.get("data_source") == "shuffled"
        if use_shuffled:
            missing = [c for c in g_cohorts if c not in shuffled_nodes]
            if missing:
                msg = (f"No-code DCR analysis {gi}: shuffled samples requested but not available for "
                       f"{', '.join(missing)}; the analysis uses the full cohort data instead.")
                logging.warning(msg)
                merge_warnings.append(msg)
                use_shuffled = False
                gspec["data_source"] = "full"
        gspec["nodes"] = {
            c: {"data": shuffled_nodes[c] if use_shuffled else c.replace(" ", "-"), "dictionary": None}
            for c in g_cohorts
        }
        # The few variables the analysis touches are described in the spec
        # itself (units, value maps, and now the declared missing-value codes
        # read from the dictionary on this server): no dictionary node needed.
        from src.nocode_scripts import bake_variable_metadata
        gspec = bake_variable_metadata(gspec, all_cohorts)
        g_node = nocode_node_name(gi, gspec)
        g_deps = list(dict.fromkeys(n["data"] for n in gspec["nodes"].values()))
        builder.add_node_definition(
            PythonComputeNodeDefinition(name=g_node, script=nocode_analysis_script(gspec), dependencies=g_deps)
        )
        for p_email in participants:
            participants[p_email]["analyst_of"].add(g_node)
        nocode_node_names.append(g_node)
        logging.info(f"Added no-code analysis node '{g_node}' ({gspec.get('analysis', {}).get('kind')}) on {g_cohorts}")

    # Add the merge node (a single node, named after the number of cohorts it
    # pools: merge_node_name). It comes after all per-cohort data/visualization
    # nodes and pools the cohorts selected for the merge using the `cohortpool`
    # package installed from GitHub via a custom Python environment.
    if nocode_room:
        # No merge/pooling chain (and therefore no merged-data airlock) in a
        # no-code room: cross-cohort harmonization happens inside its own node.
        merge_use_shuffled = False
    if merge_use_shuffled and not shuffled_nodes:
        # Contradictory request (the wizard normally prevents it): pooling shuffled
        # samples was asked for, but no cohort has a shuffled sample node. Rather
        # than silently pooling nothing, fall back to the full cohort data and say so.
        msg = ("Merge source 'shuffled samples' was requested but no selected cohort "
               "has a shuffled sample in this DCR; the merge pools the full cohort "
               "data instead.")
        logging.warning(msg)
        merge_warnings.append(msg)
        merge_use_shuffled = False
    studies_info = []
    for cohort_id in ([] if (nocode_room or not include_merge_chain) else [c for c in merge_cohort_ids if c in selected_cohorts]):
        raw_data_node_id = cohort_id.replace(" ", "-")
        metadata_node_id = f"{cohort_id.replace(' ', '-')}_metadata_dictionary"

        if merge_use_shuffled:
            if cohort_id not in shuffled_nodes:
                # No shuffled sample exists, so there is literally no data node to
                # pool for this cohort.
                msg = (f"{cohort_id}: excluded from the merge because it has no "
                       f"shuffled sample (merge source is 'shuffled samples').")
                logging.warning(msg)
                merge_warnings.append(msg)
                continue
            # Pool the shuffled sample. The fragmentation/shuffle step replaces the
            # original ID column with a synthetic "Synthetic_ID" column.
            data_node_id = shuffled_nodes[cohort_id]
            patient_id = "Synthetic_ID"
        else:
            # Pool the raw cohort data node; the patient id is the cohort's original
            # ID variable (discovered via SNOMED/OMOP codes). A cohort WITHOUT a
            # recognisable ID variable is still pooled, with an empty patient_id:
            # resolving the patient key is the merge algorithm's (cohortpool's)
            # responsibility, not ours.
            data_node_id = raw_data_node_id
            patient_id = find_patient_id_variable(cohort_id) or ""
            if not patient_id:
                msg = (f"{cohort_id}: no patient-ID variable found (SNOMED 184107009 / "
                       f"OMOP 4086934 or 40757164 in omop_id or concept code); passed to "
                       f"the merge without a patient ID.")
                logging.warning(msg)
                merge_warnings.append(msg)

        studies_info.append({
            "study_name": cohort_id,
            "data_node": data_node_id,
            "dict_node": metadata_node_id,
            "patient_id": patient_id,
        })

    # Resolve mapping cohort tokens back to the EXACT study names used as keys in the
    # `studies` dict. The mapping `cohorts` come from the mapping filename and are
    # lowercased (see get_available_mapping_files), so we match them case-insensitively
    # against the real cohort ids to guarantee study_a/study_b reference the studies
    # by their exact names.
    # Only mappings between two cohorts that are actually pooled are passed on:
    # cohortpool resolves study_a/study_b against its `studies` dict, and a
    # cohort left out of the merge is not in it.
    merged_study_names = {s["study_name"] for s in studies_info}
    study_name_by_lower = {cid.lower(): cid for cid in merged_study_names}
    merge_mappings_info = []
    for mapping in mapping_nodes:
        cohorts = mapping.get("cohorts", [])
        if len(cohorts) < 2:
            continue
        study_a = study_name_by_lower.get(str(cohorts[0]).lower())
        study_b = study_name_by_lower.get(str(cohorts[1]).lower())
        if not study_a or not study_b:
            logging.warning(
                f"Skipping mapping node '{mapping['node_name']}': could not match "
                f"cohorts {cohorts[:2]} to the merged studies {sorted(merged_study_names)}"
            )
            continue
        merge_mappings_info.append({
            "node_name": mapping["node_name"],
            "study_a": study_a,
            "study_b": study_b,
        })

    # The merged/pooled output contains every cohort's data, so NOBODY may access
    # it directly — not even data owners. The pooled data is only ever consumable
    # through its airlock chain:
    #   merge node (no analysts) -> fragment node (synthetic IDs, percentage
    #   split, outlier capping; also no analysts) -> airlock on the FRAGMENT
    #   (all participants) -> example/check compute node (all participants).
    # Airlock nodes have no "Run" button in the Decentriq UI; the downstream
    # example node is what participants run, and Decentriq then executes the
    # whole upstream chain automatically — no analyst permission needed on the
    # intermediate nodes.
    #
    # The merged airlock is independent of the per-cohort airlocks: the fragment
    # always uses the fixed MERGED_AIRLOCK_PERCENTAGE. The chain just needs at
    # least one poolable study.
    if studies_info:
        # Define the custom Python environment that installs cohortpool from GitHub.
        builder.add_node_definition(
            PythonEnvironmentComputeNodeDefinition(
                name=MERGE_ENV_NAME,
                requirements_txt=MERGE_ENV_REQUIREMENTS,
            )
        )

        # The merge node depends on the chosen per-study data node (full data or
        # shuffled sample), every metadata dictionary node, and every cross-study
        # mapping node so all inputs are mounted under /input. Using the data nodes
        # actually referenced by studies_info ensures the shuffled sample nodes are
        # included when pooling shuffled data.
        #
        # No participant is granted analyst_of on this node or its environment,
        # whether it pools the full cohort data or the shuffled samples: its
        # output holds the pooled dataset and cohortpool's patient-level files,
        # so it runs only as a dependency and the platform hides it. Its files
        # reach participants only through the overview node (merge_overview_node_name),
        # which copies its .pdf report(s) alone (MERGE_EXPORT_EXTENSIONS). The
        # two cases differ only in their inputs and in the node's name, which
        # says when it pools the shuffled samples.
        merge_node = merge_node_name(len(studies_info), merge_use_shuffled)
        study_data_nodes = [s["data_node"] for s in studies_info]
        merged_metadata_nodes = [s["dict_node"] for s in studies_info if s["dict_node"] in metadata_nodes]
        merge_dependencies = list(dict.fromkeys(study_data_nodes + merged_metadata_nodes + [m["node_name"] for m in merge_mappings_info]))
        builder.add_node_definition(
            PythonComputeNodeDefinition(
                name=merge_node,
                script=merge_datasets_script(studies_info, merge_mappings_info, is_shuffled_data=merge_use_shuffled),
                dependencies=merge_dependencies,
                custom_environment=MERGE_ENV_NAME,
                # Surface the container logs in the UI, so a merge failure shows
                # its traceback instead of a bare error code (and a success shows
                # cohortpool's log). The merge script's own stdout prints only
                # aggregates - counts, file names, status tallies - never data
                # rows, so nothing sensitive rides along.
                enable_logs_on_error=True,
                enable_logs_on_success=True,
            )
        )
        logging.info(
            f"Added '{merge_node}' node using custom env '{MERGE_ENV_NAME}' "
            f"with {len(studies_info)} studies and {len(merge_mappings_info)} mapping(s); "
            "no direct analysts — accessible only via its airlock chain"
        )

        merge_airlock_percentage = MERGED_AIRLOCK_PERCENTAGE
        merged_patient_id_cols = sorted(
            {s["patient_id"] for s in studies_info if s.get("patient_id")}
            # For a study passed without a patient_id, cohortpool picks the key
            # itself from a fixed list of column names; whichever it picks is a
            # real identifier column that must not reach the airlock, so list them
            # all for the fragment to drop (matched case-insensitively there).
            | ({"Synthetic_ID", "patient_id", "id"} if any(not s.get("patient_id") for s in studies_info) else set())
        )
        # The fragment node has no analysts (and, being a compute node, no data
        # owners): it only runs as part of the chain, like the merge node itself.
        merge_fragment_node_name = "create-testing-fragment-of-merged-data-noIDs-noOutliers"
        builder.add_node_definition(
            PythonComputeNodeDefinition(
                name=merge_fragment_node_name,
                script=merged_data_fragment_script(merge_node, merged_patient_id_cols, merge_airlock_percentage),
                dependencies=[merge_node]
            )
        )

        merge_preview_node_name = "airlock-for-fragment-of-merged-data"
        builder.add_node_definition(
            PreviewComputeNodeDefinition(
                name=merge_preview_node_name,
                dependency=merge_fragment_node_name,
                quota_bytes=10000000  # 10 MB quota, same as the per-cohort airlocks
            )
        )
        # Appended to preview_nodes so the loop below grants every participant the
        # same analyst access to it as they have to the existing airlocks.
        preview_nodes.append(merge_preview_node_name)

        # Example node at the runnable end of the chain. Airlock nodes cannot be
        # accessed in production mode (only in Development mode), so this node
        # depends on the merge node DIRECTLY and reads the full pooled output —
        # but writes only aggregate characteristics (shape, patients per study,
        # per-column completeness, and for every column the same figures and
        # statistics as the per-cohort visualization nodes) plus cohortpool's
        # harmonization/mapping reports. It also depends on the fragment node so that running it
        # computes the fragment and thereby populates the airlock for
        # Development-mode use. Every participant can run it.
        # Of the merge node's files it exports only the .pdf report(s)
        # (MERGE_EXPORT_EXTENSIONS in analysisDCR_scripts.py), regardless of
        # whether the merge pools the full cohort data or the shuffled samples;
        # the pooled dataset, the patient-level files and every other file type
        # stay inside the enclave.
        merge_check_node_name = merge_overview_node_name(len(studies_info), merge_use_shuffled)
        builder.add_node_definition(
            PythonComputeNodeDefinition(
                name=merge_check_node_name,
                script=merged_data_overview_script(merge_node, merge_preview_node_name, len(studies_info)),
                enable_logs_on_error=True,
                dependencies=[merge_node, merge_fragment_node_name]
            )
        )
        for p_email in participants:
            participants[p_email]["analyst_of"].add(merge_check_node_name)

        # Runnable example node: computes over the FULL merged dataset (all
        # column names with counts + simple per-column charts, aggregates
        # only) and doubles as the template to copy into the Development tab,
        # where the note at INPUT_PATH points at the airlock fragment instead.
        # Depending on the merge node, running it triggers the merge first.
        merge_example_node_name = "example-analysis-for-merged-data-in-airlock"
        builder.add_node_definition(
            PythonComputeNodeDefinition(
                name=merge_example_node_name,
                script=merged_airlock_example_script(merge_preview_node_name, merge_node),
                dependencies=[merge_node]
            )
        )
        for p_email in participants:
            participants[p_email]["analyst_of"].add(merge_example_node_name)

        logging.info(
            f"Added merged-dataset airlock chain: {merge_fragment_node_name} "
            f"({merge_airlock_percentage}% fragment) -> {merge_preview_node_name} "
            f"-> {merge_check_node_name}; example node: {merge_example_node_name}"
        )
    elif nocode_room:
        logging.info("No-code room: merge/pooling chain intentionally not added")
    elif not include_merge_chain:
        # User answered "no" in the wizard (or selected a single cohort, which is
        # treated as "no"). Deliberate, so no warning.
        logging.info("Merge/pooling chain not added: user opted out or single cohort selected")
    else:
        msg = ("Merge / pooling chain NOT added: no poolable studies"
               + (" (none of the selected cohorts has a shuffled sample)" if merge_use_shuffled else "")
               + ".")
        logging.warning(msg)
        merge_warnings.append(msg)

    # Optional R compute node (wizard question on the Merging & Pooling step).
    # It installs a fixed list of R packages at run time - its only outbound
    # access being the package repositories in R_CRAN_DOMAINS
    # (ProxyConfiguration.allow_list, recorded by the platform in
    # accessed_domains.txt of its result) - loads them, and runs a few basic
    # statistics and plots with some of them over every cohort: the full data
    # file when the owner has uploaded it, the cohort's shuffled sample
    # otherwise. So it depends on the data and shuffled-sample nodes directly,
    # never on the merge node (which needs every full dataset), and can be run
    # before all the data is in. Writes aggregates only, like the per-cohort
    # visualization scripts; every participant can run it. Not in no-code
    # rooms, which carry no starter scripts.
    if include_r_packages_node and not nocode_room:
        r_inputs, r_dependencies = [], []
        for cohort_id in selected_cohorts.keys():
            node_id = cohort_id.replace(" ", "-")
            full = node_id if node_id in data_nodes else None
            shuffled = shuffled_nodes.get(cohort_id)
            if not full and not shuffled:
                continue
            r_inputs.append({
                "label": node_id,
                "path": f"/input/{full}" if full else None,
                "fallback": f"/input/{shuffled}" if shuffled else None,
                "source": (f"full data file /input/{full}" if full else "no full data node") +
                          (f", shuffled sample /input/{shuffled} while the full data is not uploaded" if shuffled else ", no shuffled sample in this room"),
            })
            r_dependencies += [n for n in (full, shuffled) if n]
        r_dependencies = list(dict.fromkeys(r_dependencies))
        if r_inputs:
            # Diagnostic mode (wizard checkbox): any domain, so that the
            # result's accessed_domains.txt reveals every host the installs
            # contact; the regular allow-list is then set from it.
            proxy = ProxyConfiguration.liberal() if r_packages_proxy_liberal else ProxyConfiguration.allow_list(R_CRAN_DOMAINS)
            builder.add_node_definition(
                RComputeNodeDefinition(
                    name=R_PACKAGES_NODE_NAME,
                    script=r_packages_script(r_inputs, liberal_proxy=r_packages_proxy_liberal),
                    # Mozilla's CA bundle, mounted at /input/code/cacert.pem: the
                    # image's OpenSSL has no certificate store of its own.
                    additional_files=[FileContent(name=R_CA_BUNDLE_FILE, content=r_ca_bundle_content())],
                    dependencies=r_dependencies,
                    enable_logs_on_error=True,
                    enable_logs_on_success=True,
                    proxy_configuration=proxy,
                )
            )
            for p_email in participants:
                participants[p_email]["analyst_of"].add(R_PACKAGES_NODE_NAME)
            logging.info(
                f"Added R compute node '{R_PACKAGES_NODE_NAME}' (internet access: {'ANY domain - diagnostic' if r_packages_proxy_liberal else ', '.join(R_CRAN_DOMAINS)}) "
                f"reading {[i['path'] or i['fallback'] for i in r_inputs]} (shuffled samples as fallback); every participant may run it"
            )
        else:
            msg = f"R compute node '{R_PACKAGES_NODE_NAME}' NOT added: the room has no data node for it to read."
            logging.warning(msg)
            merge_warnings.append(msg)
    elif include_r_packages_node:
        logging.info("No-code room: R compute node intentionally not added")

    # Grant all participants (data owners and analysts) access to preview fragment nodes
    for p_email in participants.keys():
        for preview_node in preview_nodes:
            participants[p_email]["analyst_of"].add(preview_node)
    
    logging.info(f"Granted all {len(participants)} participants access to {len(preview_nodes)} preview fragment nodes")

    # Log detailed participant permissions before adding to builder
    logging.info("=" * 80)
    logging.info("PARTICIPANT PERMISSIONS SUMMARY")
    logging.info("=" * 80)
    # Permissions may reference nodes that were deliberately not created (no-code
    # rooms skip dictionary nodes, and full-data nodes when pooling shuffled
    # samples). Keep only permissions on nodes that exist, and drop participants
    # who end up with no role at all (except the creator and the service account).
    defined_nodes = {n.name for n in builder.node_definitions}
    for p_email in list(participants.keys()):
        perm = participants[p_email]
        perm["data_owner_of"] = {n for n in perm["data_owner_of"] if n in defined_nodes}
        perm["analyst_of"] = {n for n in perm["analyst_of"] if n in defined_nodes}
        if not perm["data_owner_of"] and not perm["analyst_of"] and p_email not in (creator_email, settings.decentriq_email):
            logging.info(f"Participant {p_email} has no role in this room; not invited")
            del participants[p_email]
    for p_email, p_perm in participants.items():
        logging.info(f"\nParticipant: {p_email}")
        logging.info(f"  Data Owner Of ({len(p_perm['data_owner_of'])} nodes): {sorted(list(p_perm['data_owner_of']))}")
        logging.info(f"  Analyst Of ({len(p_perm['analyst_of'])} nodes): {sorted(list(p_perm['analyst_of']))}")
        builder.add_participant(
            p_email,
            data_owner_of=list(p_perm["data_owner_of"]),
            analyst_of=list(p_perm["analyst_of"]),
        )
    logging.info("=" * 80)

    # Build and publish DCR
    build_start = datetime.now()
    dcr_definition = builder.build()
    build_time = datetime.now() - build_start
    
    total_time = datetime.now() - start_time
    logging.info(f"DCR build completed in {build_time.total_seconds():.3f}s")
    logging.info(f"Total DCR definition creation completed in {total_time.total_seconds():.3f}s for {len(cohorts_request['cohorts'])} cohorts")
    
    return dcr_definition, dcr_title, participants, mapping_nodes, merge_warnings, nocode_node_names


async def create_live_compute_dcr(
    cohorts_request: dict[str, Any],
    user: Any,
    client: Any,
    include_shuffled_samples: bool | dict[str, bool] = True,
    additional_analysts: list[str] = None,
    airlock_settings: dict[str, int] = None,
    dcr_name: str = None,
    excluded_data_owners: list[str] = None,
    selected_mapping_files: list[dict] = None,
    include_mapping_upload_slot: bool = False,
    research_question: str = None,
    merge_use_shuffled: bool = False,
    nocode_analyses: list[dict] = None,
    include_merge_chain: bool = True,
    include_r_packages_node: bool = False,
    r_packages_proxy_liberal: bool = False,
    merge_cohorts: list[str] | None = None,
) -> dict[str, Any]:
    """Create and publish a live compute DCR that is immediately available for use.
    
    This function combines the DCR definition creation from get_compute_dcr_definition
    with the actual room creation and publishing from create_provision_dcr.
    
    Args:
        cohorts_request: Dictionary with cohort IDs and requested variables
        user: User information dictionary with email
        client: Decentriq client instance
        include_shuffled_samples: Whether to include shuffled sample data nodes (bool or dict of cohort_id -> bool)
        additional_analysts: List of email addresses to add as analysts
        excluded_data_owners: List of data owner emails to exclude from the DCR
        selected_mapping_files: List of mapping files to include in the DCR
        include_mapping_upload_slot: Whether to include a CrossStudyMappings upload slot
        
    Returns:
        Dictionary with DCR information including ID, URL, and title
    """
    start_time = datetime.now()
    logging.info(f"Starting live compute DCR creation for user {user['email']} at {start_time}")

    # The room's scripts stop on a dictionary they cannot use, or one that was
    # never uploaded: the same check runs here first, so that no room is created
    # only to stop. (No-code rooms carry no dictionary node.)
    if not nocode_analyses:
        dictionary_problems = compute_room_dictionary_problems(list(cohorts_request.get("cohorts", {}).keys()))
        if dictionary_problems:
            raise HTTPException(status_code=422, detail="The data clean room was not created.\n\n"
                                + "\n\n".join(dictionary_problems))

    # Step 1: Create the DCR definition (reuse existing logic)
    dcr_definition, dcr_title, participants, mapping_nodes, merge_warnings, nocode_node_names = await get_compute_dcr_definition(cohorts_request, user, client, include_shuffled_samples, additional_analysts, airlock_settings, dcr_name, excluded_data_owners, selected_mapping_files, include_mapping_upload_slot, research_question, merge_use_shuffled, nocode_analyses, include_merge_chain, include_r_packages_node, r_packages_proxy_liberal, merge_cohorts)
    
    # Step 2: Publish the DCR to Decentriq with retry logic for race conditions
    import time
    logging.info(f"Publishing live compute DCR: {dcr_title}")
    publish_start = datetime.now()
    
    dcr = None
    max_retries = 4
    retry_delay_seconds = 3  # Start with a 6-second delay
    error_messages = {}
    for attempt in range(max_retries):
        time.sleep(retry_delay_seconds)
        try:
            # Attempt to publish the DCR
            dcr = client.publish_analytics_dcr(dcr_definition)
            # If successful, break the loop
            logging.info(f"DCR published successfully on attempt {attempt + 1}")
            break
        except Exception as e:
            error_messages[attempt+1] = e
            logging.error(f"Error occurred during DCR publication attempt {attempt + 1}: {e}")
            
            retry_delay_seconds *= 1.5
            
    
    # If the loop completes without success, raise a final error
    if dcr is None:
        raise Exception(f"Failed to publish DCR '{dcr_title}' after {max_retries} attempts.\nErrors for each attempt: {error_messages}")
    
    publish_time = datetime.now() - publish_start
    logging.info(f"DCR published successfully in {publish_time.total_seconds():.3f}s")
    
    try:
        dcr_url = f"https://platform.decentriq.com/datarooms/p/{dcr.id}"
        if nocode_analyses:
            # Keep the whole configuration of the no-code room: its analysis
            # nodes (the results viewer may only run those), data source, specs.
            from src.nocode import record_nocode_room
            record_nocode_room(dcr.id, {
                "title": dcr_title,
                "url": dcr_url,
                "created_by": user["email"],
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "cohorts": list(cohorts_request.get("cohorts", {}).keys()),
                "data_source": "shuffled" if all((a or {}).get("data_source") == "shuffled" for a in nocode_analyses) else "full",
                "nodes": nocode_node_names,
                "analyses": nocode_analyses,
                "additional_analysts": additional_analysts,
                "excluded_data_owners": excluded_data_owners,
            })
        
        # Step 3: Upload metadata dictionaries for each cohort
        from src.cohort_cache import get_cohorts_from_cache
        from src.config import settings
        from src.upload import get_latest_datadictionary
        admin_email = settings.admins_list[0] if settings.admins_list else None
        all_cohorts = get_cohorts_from_cache(admin_email)
        
        logging.info(f"Starting metadata upload for {len(cohorts_request['cohorts'])} cohorts")
        logging.info(f"Cohort folder path: {settings.cohort_folder}")
        logging.info(f"Cohorts to process: {list(cohorts_request['cohorts'].keys())}")
        
        upload_start = datetime.now()
        metadata_upload_results = {}
        
        for cohort_id in cohorts_request["cohorts"].keys():
            if nocode_analyses:
                # No-code rooms have no dictionary nodes (metadata is baked into the spec).
                metadata_upload_results[cohort_id] = "not_needed"
                continue
            try:
                cohort = all_cohorts.get(cohort_id)
                if not cohort:
                    logging.warning(f"Cohort {cohort_id} not found in cache, skipping metadata upload")
                    metadata_upload_results[cohort_id] = "cohort_not_found"
                    continue
                
                metadata_node_id = f"{cohort_id.replace(' ', '-')}_metadata_dictionary"
                
                # Get the latest metadata dictionary file using the utility function
                cohort_folder_path = os.path.join(settings.cohort_folder, cohort_id)
                logging.info(f"Looking for metadata dictionary in: {cohort_folder_path}")
                
                # Check if folder exists
                if not os.path.exists(cohort_folder_path):
                    logging.warning(f"Cohort folder does not exist: {cohort_folder_path}")
                    metadata_upload_results[cohort_id] = "folder_not_found"
                    continue
                
                # List files in the folder
                try:
                    files_in_folder = os.listdir(cohort_folder_path)
                    logging.info(f"Files in {cohort_id} folder: {files_in_folder}")
                except Exception as e:
                    logging.error(f"Error listing files in {cohort_folder_path}: {e}")
                
                metadata_file_to_upload = get_latest_datadictionary(cohort_folder_path)
                
                if not metadata_file_to_upload:
                    logging.warning(f"No metadata dictionary file found for cohort {cohort_id} in {cohort_folder_path}")
                    metadata_upload_results[cohort_id] = "file_not_found"
                    continue
                
                logging.info(f"Found metadata file for {cohort_id}: {metadata_file_to_upload}")
                
                if not os.path.exists(metadata_file_to_upload):
                    logging.warning(f"Metadata file does not exist for cohort {cohort_id} at {metadata_file_to_upload}")
                    metadata_upload_results[cohort_id] = "file_not_exists"
                    continue
                
                # Get the metadata node from the DCR
                metadata_node = dcr.get_node(metadata_node_id)
                
                # Generate encryption key
                key = dq.Key()
                
                # Upload and publish the metadata (with header intact, since
                # RawDataNodeDefinition mounts the file as-is and cohortpool needs
                # the header to identify the variable-name column).
                with open(metadata_file_to_upload, "rb") as data:
                    metadata_node.upload_and_publish_dataset(data, key, f"{metadata_node_id}.csv")
                
                logging.info(f"Successfully uploaded metadata for cohort {cohort_id}")
                metadata_upload_results[cohort_id] = "success"
                
            except Exception as e:
                logging.error(f"Failed to upload metadata for cohort {cohort_id}: {e}", exc_info=True)
                metadata_upload_results[cohort_id] = f"error: {str(e)}"
        
        upload_time = datetime.now() - upload_start
        logging.info(f"Metadata upload completed in {upload_time.total_seconds():.3f}s. Results: {metadata_upload_results}")
        
        # Step 4: Upload shuffled sample files if they exist and are requested
        shuffled_upload_start = datetime.now()
        shuffled_upload_results = {}
        
        for cohort_id in cohorts_request["cohorts"].keys():
            # Check if shuffled samples should be included for this cohort
            # include_shuffled_samples can be a boolean (legacy) or a dict of cohort_id -> boolean
            should_include_shuffled = False
            if isinstance(include_shuffled_samples, dict):
                should_include_shuffled = include_shuffled_samples.get(cohort_id, False)
            elif include_shuffled_samples:
                should_include_shuffled = True
            
            if not should_include_shuffled:
                shuffled_upload_results[cohort_id] = "not_requested"
                continue
                
            try:
                storage_dir = os.path.join(settings.data_folder, f"dcr_output_{cohort_id}")
                shuffled_csv = os.path.join(storage_dir, "shuffled_sample.csv")
                
                if not os.path.exists(shuffled_csv):
                    logging.info(f"No shuffled sample file for cohort {cohort_id}, skipping")
                    shuffled_upload_results[cohort_id] = "no_file"
                    continue
                
                shuffled_node_id = f"{cohort_id.replace(' ', '-')}_shuffled_sample"
                
                # Get the shuffled sample node from the DCR
                try:
                    shuffled_node = dcr.get_node(shuffled_node_id)
                except Exception as node_error:
                    logging.warning(f"Shuffled sample node not found for {cohort_id}: {node_error}")
                    shuffled_upload_results[cohort_id] = "node_not_found"
                    continue
                
                # Generate encryption key
                key = dq.Key()
                
                # Upload and publish the shuffled sample
                with open(shuffled_csv, "rb") as shuffled_data:
                    shuffled_node.upload_and_publish_dataset(shuffled_data, key, f"{shuffled_node_id}.csv")
                
                logging.info(f"Successfully uploaded shuffled sample for cohort {cohort_id}")
                shuffled_upload_results[cohort_id] = "success"
                
            except Exception as e:
                logging.error(f"Failed to upload shuffled sample for cohort {cohort_id}: {e}", exc_info=True)
                shuffled_upload_results[cohort_id] = f"error: {str(e)}"
        
        shuffled_upload_time = datetime.now() - shuffled_upload_start
        logging.info(f"Shuffled sample upload completed in {shuffled_upload_time.total_seconds():.3f}s. Results: {shuffled_upload_results}")
        
        # Step 5: Upload mapping files
        mapping_upload_results = {}
        if mapping_nodes:
            logging.info(f"Starting mapping file upload for {len(mapping_nodes)} files")
            mapping_upload_start = datetime.now()
            
            for mapping_info in mapping_nodes:
                node_name = mapping_info['node_name']
                filepath = mapping_info['filepath']
                display_name = mapping_info.get('display_name', node_name)
                
                try:
                    if not os.path.exists(filepath):
                        logging.warning(f"Mapping file not found: {filepath}")
                        mapping_upload_results[node_name] = "file_not_found"
                        continue
                    
                    # Get the mapping node from the DCR
                    try:
                        mapping_node = dcr.get_node(node_name)
                    except Exception as node_error:
                        logging.warning(f"Mapping node not found for {node_name}: {node_error}")
                        mapping_upload_results[node_name] = "node_not_found"
                        continue
                    
                    # Generate encryption key
                    key = dq.Key()
                    
                    # Generate upload filename in format: mapping__cohortID1__to__cohortID2__cohortID3.<ext>
                    # Keep the SOURCE file's extension: the selected mapping files are the
                    # per-pair *_full.csv files, and labelling CSV content ".json" in the
                    # Decentriq UI has misled debugging before. (Inside the enclave the
                    # node mounts extensionless as /input/<node_name>, and cohortpool then
                    # parses it as delimited text — so CSV content is required regardless.)
                    cohorts = mapping_info.get('cohorts', [])
                    source_ext = os.path.splitext(filepath)[1] or ".csv"
                    if len(cohorts) >= 2:
                        # First cohort is source, rest are targets joined with __
                        upload_filename = f"mapping__{cohorts[0]}__to__{'__'.join(cohorts[1:])}{source_ext}"
                    else:
                        # Fallback to original filename if cohorts not available
                        upload_filename = os.path.basename(filepath)
                    
                    # Upload and publish the mapping file
                    with open(filepath, "rb") as mapping_data:
                        mapping_node.upload_and_publish_dataset(mapping_data, key, upload_filename)
                    
                    logging.info(f"Uploaded mapping file as: {upload_filename}")
                    
                    logging.info(f"Successfully uploaded mapping file: {display_name}")
                    mapping_upload_results[node_name] = "success"
                    
                except Exception as e:
                    logging.error(f"Failed to upload mapping file {node_name}: {e}", exc_info=True)
                    mapping_upload_results[node_name] = f"error: {str(e)}"
            
            mapping_upload_time = datetime.now() - mapping_upload_start
            logging.info(f"Mapping file upload completed in {mapping_upload_time.total_seconds():.3f}s. Results: {mapping_upload_results}")
        
        # Step 6: Log the DCR creation
        cohort_ids = list(cohorts_request["cohorts"].keys())
        log_data = {
            "DCR_id": dcr.id,
            "DCR_url": dcr_url,
            "DCR_type": "live_compute",
            "cohort_ids": cohort_ids,
            "user": user["email"],
            "creation_time": str(datetime.now()),
            "num_cohorts": len(cohort_ids)
        }
        
        # Log to compute DCR log file
        compute_dcr_log = "/data/live_compute_dcrs.jsonl"
        try:
            with open(compute_dcr_log, "a") as f:
                f.write(json.dumps(log_data) + "\n")
            logging.info(f"Logged live compute DCR creation to {compute_dcr_log}")
        except Exception as log_error:
            logging.warning(f"Failed to log DCR creation: {log_error}")
        
        total_time = datetime.now() - start_time
        logging.info(f"Live compute DCR creation completed in {total_time.total_seconds():.3f}s")
        
        # Count successful uploads
        successful_metadata_uploads = sum(1 for status in metadata_upload_results.values() if status == "success")
        successful_shuffled_uploads = sum(1 for status in shuffled_upload_results.values() if status == "success")
        successful_mapping_uploads = sum(1 for status in mapping_upload_results.values() if status == "success")
        
        # Convert participants dictionary for JSON serialization
        participants_json = {}
        for email, roles in participants.items():
            participants_json[email] = {
                "data_owner_of": list(roles["data_owner_of"]),
                "analyst_of": list(roles["analyst_of"])
            }
        
        mapping_msg = f" Mapping files uploaded: {successful_mapping_uploads}/{len(mapping_nodes)}." if mapping_nodes else ""
        # No-code rooms have no dictionary nodes, so the metadata count is meaningless there.
        wants_shuffled = any(include_shuffled_samples.values()) if isinstance(include_shuffled_samples, dict) else bool(include_shuffled_samples)
        nocode_message = f"No-code DCR created successfully for {len(cohort_ids)} cohort(s)."
        if wants_shuffled:
            nocode_message += f" Shuffled samples uploaded for {successful_shuffled_uploads}/{len(cohort_ids)} cohorts."
        return {
            "message": nocode_message if nocode_analyses else
                f"Live compute DCR created successfully for {len(cohort_ids)} cohort(s). Metadata uploaded for {successful_metadata_uploads}/{len(cohort_ids)} cohorts. Shuffled samples uploaded for {successful_shuffled_uploads}/{len(cohort_ids)} cohorts.{mapping_msg}",
            "dcr_id": dcr.id,
            "dcr_url": dcr_url,
            "dcr_title": dcr_title,
            "cohort_ids": cohort_ids,
            "num_cohorts": len(cohort_ids),
            "metadata_upload_results": metadata_upload_results,
            "metadata_uploads_successful": successful_metadata_uploads,
            "shuffled_upload_results": shuffled_upload_results,
            "shuffled_uploads_successful": successful_shuffled_uploads,
            "mapping_upload_results": mapping_upload_results,
            "mapping_uploads_successful": successful_mapping_uploads,
            "merge_warnings": merge_warnings,
            "nocode_nodes": nocode_node_names,
            "participants": participants_json
        }
        
    except Exception as e:
        logging.error(f"Failed to publish live compute DCR: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create live compute DCR: {str(e)}"
        )


@router.post(
    "/create-live-compute-dcr",
    name="Create and publish a live compute DCR",
    response_description="DCR information with ID and URL",
)
async def api_create_live_compute_dcr(
    cohorts_request: dict[str, Any],
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Create and publish a live compute Data Clean Room that is immediately available.
    
    This endpoint creates a DCR with the requested cohorts and publishes it to Decentriq,
    making it immediately available for data owners to provision data and analysts to run computations.
    
    Unlike /get-compute-dcr-definition which only returns the configuration,
    this endpoint actually creates the room on the Decentriq platform.
    
    Args:
        cohorts_request: Dictionary with structure:
            {
                "cohorts": {"cohort_id": ["var1", "var2", ...], ...},
                "include_shuffled_samples": true/false (optional, defaults to true)
            }
        user: Current authenticated user
        
    Returns:
        Dictionary with DCR ID, URL, title, and cohort information
    """
    # Establish connection to Decentriq
    client = dq.create_client(settings.decentriq_email, settings.decentriq_token)
    
    # Extract include_shuffled_samples from request, default to True
    include_shuffled_samples = cohorts_request.get("include_shuffled_samples", True)
    
    # Extract additional_analysts from request, default to empty list
    additional_analysts = cohorts_request.get("additional_analysts", [])
    
    # Extract airlock_settings from request, default to empty dict
    airlock_settings = cohorts_request.get("airlock_settings", {})
    
    # Extract dcr_name from request, default to None
    dcr_name = cohorts_request.get("dcr_name", None)

    # Extract research_question from request, used as DCR description
    research_question = cohorts_request.get("research_question", None)

    # Extract excluded_data_owners from request, default to empty list
    excluded_data_owners = cohorts_request.get("excluded_data_owners", [])
    
    # Extract selected_mapping_files from request (names only; paths are rebuilt server-side)
    selected_mapping_files = resolve_selected_mapping_files(cohorts_request.get("selected_mapping_files", []))
    
    # Extract include_mapping_upload_slot from request, default to False
    include_mapping_upload_slot = cohorts_request.get("include_mapping_upload_slot", False)

    # Extract merge_use_shuffled from request, default to False.
    # When True the merge/pool node uses each cohort's shuffled sample instead of the
    # full cohort data.
    merge_use_shuffled = cohorts_request.get("merge_use_shuffled", False)

    # Whether to add the merge/pool compute chain at all (wizard question).
    # Defaults to True; a single-cohort request is forced to False downstream.
    include_merge_chain = bool(cohorts_request.get("include_merge_chain", True))
    # Which cohorts feed the merge (wizard checkbox list). Absent -> all of them.
    merge_cohorts = parse_merge_cohorts(cohorts_request)

    # Whether to add the "load-R-packages" R compute node (wizard question on
    # the Merging & Pooling step). Defaults to False.
    include_r_packages_node = bool(cohorts_request.get("include_r_packages_node", False))
    # Diagnostic: give that node a liberal proxy (any domain) instead of the allow-list.
    r_packages_proxy_liberal = include_r_packages_node and bool(cohorts_request.get("r_packages_proxy_liberal", False))

    # No-code DCR analysis specs from the /nocode-dcr wizard, if any.
    nocode_analyses = cohorts_request.get("nocode_analyses", []) or []

    # Extract session_id from request (frontend-generated UUID correlating wizard events)
    session_id = cohorts_request.get("session_id")

    # Resolve the full participants list (cohort data owners + additional analysts
    # + service account, minus excluded owners) so the activity log captures who
    # the DCR is being created for, not just the requester's inputs.
    try:
        from src.cohort_cache import get_cohorts_from_cache
        resolved_participants = build_dcr_participants(
            cohorts_request,
            user["email"],
            get_cohorts_from_cache(user.get("email")),
            additional_analysts,
            excluded_data_owners,
        )
        participants_for_log = {
            email: {
                "data_owner_of": sorted(list(roles.get("data_owner_of", set()))),
                "analyst_of": sorted(list(roles.get("analyst_of", set()))),
            }
            for email, roles in resolved_participants.items()
        }
    except Exception as exc:
        logging.warning("Failed to resolve participants for logging: %s", exc)
        participants_for_log = None

    publish_started_at = datetime.now()
    log_dcr_event(
        "dcr_publish_started",
        user_email=user.get("email"),
        session_id=session_id,
        dcr_name=dcr_name,
        cohorts=list(cohorts_request.get("cohorts", {}).keys()),
        research_question=research_question,
        additional_analysts=additional_analysts,
        excluded_data_owners=excluded_data_owners,
        airlock_settings=airlock_settings,
        include_shuffled_samples=include_shuffled_samples,
        selected_mapping_files=[m.get("filename") for m in (selected_mapping_files or []) if isinstance(m, dict)],
        include_mapping_upload_slot=include_mapping_upload_slot,
        include_merge_chain=include_merge_chain,
        merge_cohorts=merge_cohorts,
        include_r_packages_node=include_r_packages_node,
        r_packages_proxy_liberal=r_packages_proxy_liberal,
        participants=participants_for_log,
    )

    # Create and publish the live compute DCR
    try:
        result = await create_live_compute_dcr(cohorts_request, user, client, include_shuffled_samples, additional_analysts, airlock_settings, dcr_name, excluded_data_owners, selected_mapping_files, include_mapping_upload_slot, research_question, merge_use_shuffled, nocode_analyses, include_merge_chain, include_r_packages_node, r_packages_proxy_liberal, merge_cohorts)
        duration_ms = int((datetime.now() - publish_started_at).total_seconds() * 1000)
        log_dcr_event(
            "dcr_publish_succeeded",
            user_email=user.get("email"),
            session_id=session_id,
            duration_ms=duration_ms,
            dcr_id=result.get("dcr_id") if isinstance(result, dict) else None,
            dcr_url=result.get("dcr_url") if isinstance(result, dict) else None,
            dcr_title=result.get("dcr_title") if isinstance(result, dict) else None,
            dcr_name=dcr_name,
            cohorts=list(cohorts_request.get("cohorts", {}).keys()),
            research_question=research_question,
            additional_analysts=additional_analysts,
            excluded_data_owners=excluded_data_owners,
            airlock_settings=airlock_settings,
            include_shuffled_samples=include_shuffled_samples,
            participants=participants_for_log,
        )
        return result
    except Exception as e:
        duration_ms = int((datetime.now() - publish_started_at).total_seconds() * 1000)
        if isinstance(e, HTTPException):
            # Already says what is wrong (e.g. a dictionary the room's scripts
            # could not use): logged and passed on as it is.
            log_dcr_event("dcr_publish_failed", user_email=user.get("email"), session_id=session_id,
                          duration_ms=duration_ms, error_type="HTTPException", error_message=str(e.detail),
                          cohorts=list(cohorts_request.get("cohorts", {}).keys()))
            raise
        log_dcr_event(
            "dcr_publish_failed",
            user_email=user.get("email"),
            session_id=session_id,
            duration_ms=duration_ms,
            error_type=type(e).__name__,
            error_message=str(e),
            cohorts=list(cohorts_request.get("cohorts", {}).keys()),
        )
        error_msg = f"Failed to create live compute DCR: {str(e)}"
        logging.error(error_msg)
        logging.error(f"Error type: {type(e).__name__}")
        logging.error(f"Full error details: {repr(e)}")
        raise HTTPException(status_code=500, detail=error_msg)


@router.post(
    "/get-compute-dcr-definition",
    name="Get the Data Clean Room definition for computing as JSON or ZIP with shuffled samples",
    response_description="DCR definition JSON or ZIP file with config and shuffled samples",
)
async def api_get_compute_dcr_definition(
    cohorts_request: dict[str, Any],
    user: Any = Depends(get_current_user),
) -> Any:
    """Create a Data Clean Room for computing with the cohorts requested using Decentriq SDK.
    
    If shuffled sample files exist for any of the selected cohorts, returns a ZIP file containing:
    - dcr_config.json: The DCR configuration
    - {cohort_id}_shuffled_sample.csv: Shuffled sample data for each cohort (if available)
    - {cohort_id}_shuffle_summary.txt: Shuffle summary for each cohort (if available)
    
    If no shuffled samples exist, returns just the JSON configuration.
    
    Args:
        cohorts_request: Dictionary with structure:
            {
                "cohorts": {"cohort_id": ["var1", "var2", ...], ...},
                "include_shuffled_samples": true/false (optional, defaults to true)
            }
    """
    # Establish connection to Decentriq
    client = dq.create_client(settings.decentriq_email, settings.decentriq_token)

    # Extract include_shuffled_samples from request, default to True
    include_shuffled_samples = cohorts_request.get("include_shuffled_samples", True)
    # Extract dcr_name from request, default to None
    dcr_name = cohorts_request.get("dcr_name", None)

    # Extract selected_mapping_files from request (names only; paths are rebuilt server-side)
    selected_mapping_files = resolve_selected_mapping_files(cohorts_request.get("selected_mapping_files", []))

    session_id = cohorts_request.get("session_id")
    log_dcr_event(
        "dcr_preview_requested",
        user_email=user.get("email"),
        session_id=session_id,
        dcr_name=dcr_name,
        cohorts=list(cohorts_request.get("cohorts", {}).keys()),
        include_shuffled_samples=include_shuffled_samples,
    )

    dcr_definition, _dcr_title, _participants, _mapping_nodes, _merge_warnings, _nocode = await get_compute_dcr_definition(cohorts_request, user, client, include_shuffled_samples, dcr_name=dcr_name, include_merge_chain=bool(cohorts_request.get("include_merge_chain", True)), include_r_packages_node=bool(cohorts_request.get("include_r_packages_node", False)), r_packages_proxy_liberal=bool(cohorts_request.get("r_packages_proxy_liberal", False)), merge_cohorts=parse_merge_cohorts(cohorts_request))

    # Generate DCR config JSON
    dcr_config_json = { "dataScienceDataRoom": dcr_definition.high_level }
    
    # Collect all ancillary files to include in ZIP
    shuffled_files = {}  # cohort_id -> {csv: path, summary: path}
    metadata_files = {}  # cohort_id -> path
    mapping_files_to_include = []  # list of {filepath: path, filename: name}
    
    # Get cohort metadata from cache for metadata dictionary paths
    from src.cohort_cache import get_cohorts_from_cache
    all_cohorts = get_cohorts_from_cache(user.get("email"))
    
    for cohort_id in cohorts_request["cohorts"].keys():
        # Check for shuffled samples
        should_include_shuffled = False
        if isinstance(include_shuffled_samples, dict):
            should_include_shuffled = include_shuffled_samples.get(cohort_id, False)
        elif include_shuffled_samples:
            should_include_shuffled = True
        
        if should_include_shuffled:
            storage_dir = os.path.join(settings.data_folder, f"dcr_output_{cohort_id}")
            shuffled_csv = os.path.join(storage_dir, "shuffled_sample.csv")
            shuffled_summary = os.path.join(storage_dir, "shuffle_summary.txt")
            
            cohort_files = {}
            if os.path.exists(shuffled_csv):
                cohort_files["csv"] = shuffled_csv
                logging.info(f"Found shuffled sample CSV for cohort {cohort_id}")
            if os.path.exists(shuffled_summary):
                cohort_files["summary"] = shuffled_summary
                logging.info(f"Found shuffle summary for cohort {cohort_id}")
            
            if cohort_files:
                shuffled_files[cohort_id] = cohort_files
        
        # Check for metadata dictionary
        if cohort_id in all_cohorts:
            try:
                cohort = all_cohorts[cohort_id]
                metadata_path = cohort.metadata_filepath
                if os.path.exists(metadata_path):
                    metadata_files[cohort_id] = metadata_path
                    logging.info(f"Found metadata dictionary for cohort {cohort_id}")
            except (FileNotFoundError, AttributeError) as e:
                logging.info(f"No metadata dictionary found for cohort {cohort_id}: {e}")
    
    # Collect mapping files
    for mapping_file in selected_mapping_files:
        filepath = mapping_file.get('filepath')
        if filepath and os.path.exists(filepath):
            mapping_files_to_include.append({
                'filepath': filepath,
                'filename': os.path.basename(filepath)
            })
            logging.info(f"Found mapping file: {filepath}")
    
    # Always create ZIP with ancillary files organized in subfolders
    logging.info(f"Creating ZIP with DCR config and ancillary files")
    logging.info(f"  - Shuffled samples: {len(shuffled_files)} cohorts")
    logging.info(f"  - Metadata dictionaries: {len(metadata_files)} cohorts")
    logging.info(f"  - Mapping files: {len(mapping_files_to_include)} files")
    
    # Create temp file that won't be auto-deleted (we'll handle cleanup)
    temp_zip = tempfile.NamedTemporaryFile(mode='w+b', suffix='.zip', delete=False)
    temp_zip_path = temp_zip.name
    temp_zip.close()
    
    try:
        with zipfile.ZipFile(temp_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # Add DCR config JSON at root level
            config_json_str = json.dumps(dcr_config_json, indent=2)
            zipf.writestr("dcr_config.json", config_json_str)
            logging.info("Added dcr_config.json to ZIP")
            
            # Add shuffled sample files in shuffled_samples/ subfolder
            for cohort_id, files in shuffled_files.items():
                if "csv" in files:
                    zipf.write(files["csv"], f"shuffled_samples/{cohort_id}_shuffled_sample.csv")
                    logging.info(f"Added shuffled_samples/{cohort_id}_shuffled_sample.csv to ZIP")
                
                if "summary" in files:
                    zipf.write(files["summary"], f"shuffled_samples/{cohort_id}_shuffle_summary.txt")
                    logging.info(f"Added shuffled_samples/{cohort_id}_shuffle_summary.txt to ZIP")
            
            # Add metadata dictionaries in metadata_dictionaries/ subfolder
            for cohort_id, metadata_path in metadata_files.items():
                filename = os.path.basename(metadata_path)
                zipf.write(metadata_path, f"metadata_dictionaries/{filename}")
                logging.info(f"Added metadata_dictionaries/{filename} to ZIP")
            
            # Add mapping files in mapping_files/ subfolder
            for mapping_file in mapping_files_to_include:
                zipf.write(mapping_file['filepath'], f"mapping_files/{mapping_file['filename']}")
                logging.info(f"Added mapping_files/{mapping_file['filename']} to ZIP")
        
        # Return the ZIP file for download
        return FileResponse(
            path=temp_zip_path,
            filename="dcr_config_package.zip",
            media_type="application/zip",
            background=None  # File will be cleaned up by FastAPI after sending
        )
        
    except Exception as e:
        # Clean up temp file on error
        if os.path.exists(temp_zip_path):
            os.remove(temp_zip_path)
        logging.error(f"Error creating ZIP file: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to create ZIP file: {str(e)}")


@router.get("/dcr-log/{dcr_id}", 
            name = "display the log file of the specified DCR")
def get_dcr_log(dcr_id: str,  user: Any = Depends(get_current_user)):
    print("now in get-dcr-log function")
    #id = "d2b060860906f94bce726a6cba3d948e236386359956c47cdc2dc477bbe199ee"
    client = dq.create_client(settings.decentriq_email, settings.decentriq_token)
    dcr = client.retrieve_analytics_dcr(dcr_id)
    log = dcr.retrieve_audit_log()
    events = [x for x in log.split("\n") if x.strip() != ""]
    #print(events)
    events_j = [{"timestamp": datetime.fromtimestamp(int(x.split(",")[0])/1000),
                  "user": x.split(",")[1], 
                  "desc": " - ".join(x.split(",")[2:])} for x in events]
    #return log.replace('\\n', '\n\n\n')
    #formatted_log = pformat(events_j, indent=2, width=80)
    #return formatted_log
    return events_j


@router.get("/dcr-log-main/{dcr_id}", 
            name = "display the main events in the log file of the specified DCR (excludes log fetching events)")
def get_dcr_log_main(dcr_id: str,  user: Any = Depends(get_current_user)):
    all_events = get_dcr_log(dcr_id, user)
    main_events = [e for e in all_events if e['desc'].find("log has been retrieved") == -1]
    return main_events


def _provision_dcr_cohort_id(dcr: Any, required_node: str) -> str:
    """The cohort of an upload (provision) DCR: the name of its first node,
    which create_provision_dcr sets to the cohort ID with spaces as '-'.
    Accepted only when it names a cohort in the catalog, because it becomes
    part of the /data/dcr_output_{cohort_id} path the results are written to.
    Errors never list the DCR's node names."""
    from src.cohort_cache import get_cached_cohort_ids
    cohort_id = dcr.node_definitions[0].name.strip() if dcr.node_definitions else ""
    if cohort_id not in {c.replace(" ", "-") for c in get_cached_cohort_ids()}:
        raise HTTPException(
            status_code=400,
            detail="This DCR's first node is not a cohort in the catalog, so it does not look "
                   "like a data-upload (provision) DCR.")
    if dcr.get_node(required_node) is None:
        raise HTTPException(
            status_code=400,
            detail=f"This DCR has no '{required_node}' compute node, so it does not look "
                   f"like a data-upload (provision) DCR of the current format.")
    return cohort_id


@router.get("/compute-get-output/{dcr_id}", 
            name = "run the scripts for a given DCR and download the output")
def run_computation_get_output(dcr_id: str, background_tasks: BackgroundTasks, user: Any = Depends(get_current_user)):
    """Run the scripts for a given DCR and download the output. Admins only."""
    _require_admin(user)
    #example id = "9e2715f4b32a646d2da3d8952b7fa7ca48537ee6731627417f735d15fa17d4f6"
    client = dq.create_client(settings.decentriq_email, settings.decentriq_token)
    dcr = client.retrieve_analytics_dcr(dcr_id)
    cohort_id = _provision_dcr_cohort_id(dcr, "c3_eda_data_profiling")
    
    #SINCE C3 depends on c1 and c2, they will run automatically in the background!
    #c1_node = dcr.get_node("c1_data_dict_check") 
    #c1_node.run_computation()
    #c2_node = dcr.get_node("c2_save_to_json") 
    c3_node = dcr.get_node("c3_eda_data_profiling")
    result = c3_node.run_computation_and_get_results_as_zip()
    # The longitudinal_analysis node shares c1/c2 dependencies with c3, so those
    # have already run; here we just execute it and collect its own output zip.
    # Provision DCRs created before this node existed simply skip it.
    longitudinal_node = dcr.get_node("longitudinal_analysis")
    longitudinal_result = None
    if longitudinal_node is None:
        logging.warning(f"DCR {dcr_id}: no 'longitudinal_analysis' node (older provision DCR); skipping it")
    else:
        longitudinal_result = longitudinal_node.run_computation_and_get_results_as_zip()
    #timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    storage_dir = f"/data/dcr_output_{cohort_id}"

    data_to_log = {"DCR_id": dcr_id, 
                   "user": settings.decentriq_email,
                   "cohort_id": cohort_id,  "datetime": datetime.now(),
                   "storage_directory": os.path.abspath(storage_dir)}
    print("Compute evet: ", data_to_log)

    compute_events_log = "/data/dcr_computations.csv"
    if not os.path.exists(compute_events_log):
        print(f"Note: The file '{compute_events_log}' does not exist.")
    else:
        # Append to the existing file
        with open(compute_events_log, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=data_to_log.keys())
            writer.writerow(data_to_log)
            

    #print("Full path of storage directory: ", storage_dir.resolve())
    os.makedirs(storage_dir, mode=0o777, exist_ok=True)
    result.extractall(str(storage_dir))
    if longitudinal_result is not None:
        # Both nodes write a data_issues.json. Unpacked into the same folder, the
        # longitudinal one replaced c3's, so it is kept under its own name.
        # (Provision DCRs from 2026-11-26 on write that name themselves.)
        for member in longitudinal_result.namelist():
            if member.endswith("/"):
                continue
            name = os.path.basename(member)
            if name == "data_issues.json":
                name = "data_issues_longitudinal.json"
            with open(os.path.join(storage_dir, name), "wb") as f:
                f.write(longitudinal_result.read(member))

    # c1's comparison of the dictionary's variable names with the data's column
    # names (names only, no values), for the data quality page: variables
    # missing from the data (I1) and columns missing from the dictionary (I2).
    # c1 has already run as a dependency of c3, so this only collects its output.
    try:
        c1_result = dcr.get_node("c1_data_dict_check").run_computation_and_get_results_as_zip()
        wanted = {"in_dictionary_not_in_dataset.csv", "in_dataset_not_in_dictionary.csv"}
        for member in c1_result.namelist():
            name = os.path.basename(member)
            if name in wanted:
                with open(os.path.join(storage_dir, name), "wb") as f:
                    f.write(c1_result.read(member))
    except Exception as e:
        logging.warning(f"DCR {dcr_id}: could not collect the c1 name comparison: {e}")
    os.sync()

    # Update this cohort's EDA markers (eda_version / has_longitudinal) in the
    # cache now that the new output JSON files have been written to disk.
    try:
        from src.cohort_cache import refresh_cohort_eda_status
        refresh_cohort_eda_status(cohort_id)
    except Exception as e:
        logging.warning(f"Could not refresh EDA markers for cohort {cohort_id}: {e}")

    # The cohort graph the cross-study mapping reads carries the EDA statistics
    # (min/max per variable); republish it with the new output, after the response.
    from src.mapping_maintenance import publish_cohort_graph
    background_tasks.add_task(publish_cohort_graph, cohort_id)

    return {"status": "success", "saved_path": str(storage_dir)}


@router.get("/shuffle-get-output/{dcr_id}",
            name = "run the C4 shuffle script for a given DCR and download the output")
def run_shuffle_get_output(dcr_id: str, user: Any = Depends(get_current_user)):
    """Run the C4 shuffle_data script and save output to the same folder as C3 (EDA) output.
    Admins only."""
    _require_admin(user)
    client = dq.create_client(settings.decentriq_email, settings.decentriq_token)
    dcr = client.retrieve_analytics_dcr(dcr_id)
    cohort_id = _provision_dcr_cohort_id(dcr, "shuffle_data")

    # Run the shuffle_data node (C4)
    shuffle_node = dcr.get_node("shuffle_data")
    result = shuffle_node.run_computation_and_get_results_as_zip()
    
    # Save to the same directory as C3 output
    storage_dir = f"/data/dcr_output_{cohort_id}"
    
    data_to_log = {
        "DCR_id": dcr_id,
        "script": "shuffle_data",
        "user": settings.decentriq_email,
        "cohort_id": cohort_id,
        "datetime": datetime.now(),
        "storage_directory": os.path.abspath(storage_dir)
    }
    logging.info(f"Shuffle computation event: {data_to_log}")
    
    # Log to the same CSV file
    compute_events_log = "/data/dcr_computations.csv"
    if os.path.exists(compute_events_log):
        with open(compute_events_log, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=data_to_log.keys())
            writer.writerow(data_to_log)
    else:
        # Create file with header if it doesn't exist
        with open(compute_events_log, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=data_to_log.keys())
            writer.writeheader()
            writer.writerow(data_to_log)
    
    # Extract results to the same folder as C3 output
    os.makedirs(storage_dir, mode=0o777, exist_ok=True)
    result.extractall(str(storage_dir))
    os.sync()

    # The cohort card shows when the shuffled sample was generated (read from
    # the file's date into the cache): refresh it now that the file is written.
    try:
        from src.cohort_cache import refresh_cohort_eda_status
        refresh_cohort_eda_status(cohort_id)
    except Exception as e:
        logging.warning(f"Could not refresh the file dates for cohort {cohort_id}: {e}")

    return {
        "status": "success",
        "saved_path": str(storage_dir),
        "script": "shuffle_data",
        "files": ["shuffled_sample.csv", "shuffle_summary.txt"]
    }


def build_dcr_description(
    research_question: str | None,
    cohort_ids: list[str],
    creator_email: str,
) -> str:
    """Build a uniform DCR description string used for all compute DCRs.

    Decentriq's UI renders DCR descriptions but it is not clear whether it
    treats them as plain text, Markdown, or HTML. To find out, this function
    deliberately emits three different line-break styles between the
    description sections -- a single real newline, a literal backslash-n
    sequence, and an HTML <br> tag. Whichever one actually shows up as a line
    break in the DCR page tells us the correct format to keep; once confirmed,
    the other two variants can be removed.
    """
    rq_text = research_question.strip() if research_question and research_question.strip() else "no research question specified"
    cohorts_text = ", ".join(cohort_ids) if cohort_ids else "none"
    return f"RESEARCH QUESTION: {rq_text}."


def build_dcr_participants(
    cohorts_request: dict[str, Any],
    user_email: str,
    all_cohorts: dict[str, Any],
    additional_analysts: list[str] = None,
    excluded_data_owners: list[str] = None
) -> dict[str, dict[str, set]]:
    """Build the participants dictionary for a DCR.
    
    This function encapsulates the logic for determining who should be a data owner
    and/or analyst in the DCR. It can be called before DCR creation to preview
    participants, or during DCR creation to configure them.
    
    Args:
        cohorts_request: Dictionary with cohort IDs as keys
        user_email: Email of the user creating the DCR
        all_cohorts: Dictionary of all available cohorts with metadata
        additional_analysts: Optional list of additional analyst emails to add
        excluded_data_owners: Optional list of data owner emails to exclude from the DCR
        
    Returns:
        Dictionary mapping email addresses to their roles:
        {
            "email@example.com": {
                "data_owner_of": set([node_ids]),
                "analyst_of": set([node_ids])
            }
        }
    """
    # Request emails trimmed and lower-cased (split_emails), like the data
    # owners below and the session email.
    user_email = (user_email or "").strip().lower()
    additional_analysts = split_emails(additional_analysts)
    excluded_data_owners = split_emails(excluded_data_owners)
    participants = {}
    participants[user_email] = {"data_owner_of": set(), "analyst_of": set()}
    
    # Always add service account as analyst (will get analyst_of roles later)
    if settings.decentriq_email and settings.decentriq_email != user_email:
        participants[settings.decentriq_email] = {"data_owner_of": set(), "analyst_of": set()}
    
    # Process each cohort to determine data owners
    for cohort_id in cohorts_request.get('cohorts', {}).keys():
        if cohort_id not in all_cohorts:
            continue
            
        cohort = all_cohorts[cohort_id]
        data_node_id = cohort_id.replace(" ", "-")
        metadata_node_id = f"{cohort_id.replace(' ', '-')}_metadata_dictionary"
        
        # Add data owners (in non-dev mode)
        if not settings.dev_mode:
            # The cohort's data providers (unless excluded); see dcr_data_owner_emails.
            for owner in dcr_data_owner_emails(cohort):
                if owner in excluded_data_owners:
                    continue
                if owner not in participants:
                    participants[owner] = {"data_owner_of": set(), "analyst_of": set()}
                participants[owner]["data_owner_of"].add(data_node_id)
                participants[owner]["data_owner_of"].add(metadata_node_id)
        else:
            # In dev_mode the requester is added as data owner
            participants[user_email]["data_owner_of"].add(data_node_id)
            participants[user_email]["data_owner_of"].add(metadata_node_id)
    
    # Add additional analysts if provided
    # They get analyst privileges only (not data ownership of cohort data nodes).
    if additional_analysts:
        for analyst_email in additional_analysts:
            if analyst_email and analyst_email != user_email:
                if analyst_email not in participants:
                    participants[analyst_email] = {"data_owner_of": set(), "analyst_of": set()}
    
    return participants


@router.post(
    "/preview-dcr-participants",
    name="Preview DCR participants",
    response_description="Participants that would be configured for the DCR",
)
async def api_preview_dcr_participants(
    cohorts_request: dict[str, Any],
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Preview what participants would be configured for a DCR without creating it.
    
    Accessible to all authenticated users.
    """
    try:
        # Get cohort metadata
        from src.cohort_cache import get_cohorts_from_cache
        all_cohorts = get_cohorts_from_cache(user["email"])
        
        # Build participants using the shared function
        additional_analysts = cohorts_request.get('additional_analysts', [])
        excluded_data_owners = cohorts_request.get('excluded_data_owners', [])
        participants = build_dcr_participants(
            cohorts_request,
            user["email"],
            all_cohorts,
            additional_analysts,
            excluded_data_owners
        )
        
        # Convert sets to lists for JSON serialization
        participants_json = {}
        for email, roles in participants.items():
            participants_json[email] = {
                "data_owner_of": list(roles["data_owner_of"]),
                "analyst_of": list(roles["analyst_of"]),
                "is_current_user": email == user["email"]
            }
        
        return {"participants": participants_json}
        
    except Exception as e:
        logging.error(f"Failed to preview DCR participants: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to preview DCR participants: {str(e)}"
        )


# Set of event names the frontend is allowed to emit via /dcr-wizard-event.
# Anything outside this set is dropped so stray/malformed traffic cannot
# pollute the activity log.
_ALLOWED_FRONTEND_EVENTS = {
    "wizard_opened",
    "wizard_step_advanced",
    "wizard_step_left",
    "wizard_closed",
    "wizard_abandoned",
    "dcr_download_config_clicked",
}


@router.post(
    "/dcr-wizard-event",
    name="Log a DCR wizard UI event",
    response_description="Acknowledgement",
)
async def api_dcr_wizard_event(
    event_request: dict[str, Any],
    user: Any = Depends(get_current_user),
) -> dict[str, str]:
    """Append a frontend-reported wizard event to the activity log.

    Expected payload:
        {
          "event": "<one of _ALLOWED_FRONTEND_EVENTS>",
          "session_id": "<uuid>",
          "step": <int|optional>,
          "step_name": "<str|optional>",
          "time_on_step_seconds": <number|optional>,
          "details": { ...optional extra fields... }
        }

    The endpoint always returns ``{"status": "ok"}``; logging failures are
    swallowed so the frontend's fire-and-forget calls never error out the UI.
    """
    event_name = event_request.get("event")
    if event_name not in _ALLOWED_FRONTEND_EVENTS:
        raise HTTPException(status_code=400, detail=f"Unknown event: {event_name!r}")

    session_id = event_request.get("session_id")
    step = event_request.get("step")
    step_name = event_request.get("step_name")
    time_on_step_seconds = event_request.get("time_on_step_seconds")
    details = event_request.get("details") or {}

    log_dcr_event(
        event_name,
        user_email=user.get("email"),
        session_id=session_id,
        step=step,
        step_name=step_name,
        time_on_step_seconds=time_on_step_seconds,
        **{k: v for k, v in details.items() if k not in {"event", "session_id", "step", "step_name", "time_on_step_seconds"}},
    )
    return {"status": "ok"}


@router.get(
    "/dcr-events",
    name="List DCR activity events",
    response_description="All logged DCR events, newest first",
)
async def api_list_dcr_events(
    limit: int | None = None,
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Return the full DCR activity history (newest first).

    Admin-only. Restricts access to users listed in ``settings.admins_list``.
    """
    user_email = user.get("email") if isinstance(user, dict) else None
    admins = getattr(settings, "admins_list", []) or []
    if not user_email or user_email.strip().lower() not in admins:
        raise HTTPException(status_code=403, detail="Admins only")

    events = read_events(limit=limit)
    return {"events": events, "count": len(events)}


@router.get(
    "/dcr-events/successful",
    name="List successfully created DCRs",
    response_description="Events belonging to sessions that successfully created a DCR, newest first",
)
async def api_list_successful_dcr_events(
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Return only the events from sessions that resulted in a live DCR.

    Available to any authenticated user. Sessions are identified by
    ``session_id``: any session containing a ``dcr_publish_succeeded`` event
    is considered successful and all of its events are returned. Sessions
    that were only previewed / downloaded / abandoned / failed are omitted.
    """
    all_events = read_events()
    successful_sessions: set[str] = {
        evt.get("session_id")
        for evt in all_events
        if evt.get("event") == "dcr_publish_succeeded" and evt.get("session_id")
    }
    filtered = [
        evt for evt in all_events
        if evt.get("session_id") in successful_sessions
    ]
    return {"events": filtered, "count": len(filtered)}


def _require_admin(user: Any) -> None:
    """Raise 403 unless the authenticated user is in ``settings.admins_list``."""
    user_email = user.get("email") if isinstance(user, dict) else None
    admins = getattr(settings, "admins_list", []) or []
    if not user_email or user_email.strip().lower() not in admins:
        raise HTTPException(status_code=403, detail="Admins only")


def _decentriq_history_dir() -> str:
    """Return (and create) the directory used for Decentriq history exports."""
    history_dir = os.path.join(settings.data_folder, "logs")
    os.makedirs(history_dir, exist_ok=True)
    return history_dir


def _dcr_history_path() -> str:
    """Return the path of the DCR history JSONL file."""
    return os.path.join(_decentriq_history_dir(), "decentriq_dcrs_history.jsonl")


# In-memory DCR history state. Populated by ``refresh_dcr_history``
# at startup and lazily on first access if the JSONL already exists on disk.
# ``_dcr_history_mtime_ns`` tracks the JSONL file's mtime at the moment the
# in-memory state was last synced, so each accessor can detect whether another
# worker rewrote the file and trigger a cheap reload.
_dcr_history_lock = threading.RLock()
_dcr_history_records: list[dict[str, Any]] = []
_dcr_history_by_participant: dict[str, list[dict[str, Any]]] = {}
_dcr_history_loaded: bool = False
_dcr_history_mtime_ns: int | None = None


def _extract_participants(dcr: Any) -> list[dict[str, Any]]:
    """Pull detailed participant info from ``dcr.high_level``.

    Returns a list of ``{"email", "roles", "data_owner_of", "analyst_of"}``
    dicts. Returns ``[]`` (and never raises) if the structure is missing /
    different than expected.
    """
    try:
        config = getattr(dcr, "high_level", None)
        if not isinstance(config, dict) or not config:
            return []
        # Top-level key is the DCR version (e.g. "v15"); take the first.
        version_key = next(iter(config))
        participants_data = (
            config.get(version_key, {})
            .get("interactive", {})
            .get("initialConfiguration", {})
            .get("participants", [])
            or []
        )
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for participant in participants_data:
        if not isinstance(participant, dict):
            continue
        email = participant.get("user")
        permissions = participant.get("permissions") or []
        roles: list[str] = []
        data_owner_of: list[str] = []
        analyst_of: list[str] = []
        for perm in permissions:
            if not isinstance(perm, dict):
                continue
            if "manager" in perm:
                roles.append("Owner")
            if "analyst" in perm:
                node_id = (perm.get("analyst") or {}).get("nodeId")
                if node_id:
                    analyst_of.append(node_id)
            if "dataOwner" in perm:
                node_id = (perm.get("dataOwner") or {}).get("nodeId")
                if node_id:
                    data_owner_of.append(node_id)
        out.append({
            "email": email,
            "roles": roles,
            "data_owner_of": data_owner_of,
            "analyst_of": analyst_of,
        })
    return out


def _build_participant_index(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Return a mapping ``email -> [dcr_record, ...]`` covering every email
    referenced in either the DCR's ``owner`` or its ``participants`` list.
    """
    index: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        emails: set[str] = set()
        owner = record.get("owner") or {}
        if isinstance(owner, dict):
            owner_email = owner.get("email")
            if owner_email:
                emails.add(owner_email)
        for p in record.get("participants") or []:
            email = (p or {}).get("email") if isinstance(p, dict) else None
            if email:
                emails.add(email)
        for email in emails:
            index.setdefault(email, []).append(record)
    return index


def _file_mtime_ns(path: str) -> int | None:
    """Return ``st_mtime_ns`` for ``path`` or ``None`` if it can't be read."""
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _set_dcr_history_state(records: list[dict[str, Any]], source_mtime_ns: int | None) -> None:
    """Atomically replace the in-memory DCR history state and record the mtime
    of the JSONL the state was synced from (so future accessors can detect a
    fresher file written by another worker).
    """
    global _dcr_history_records, _dcr_history_by_participant
    global _dcr_history_loaded, _dcr_history_mtime_ns
    index = _build_participant_index(records)
    with _dcr_history_lock:
        _dcr_history_records = records
        _dcr_history_by_participant = index
        _dcr_history_loaded = True
        _dcr_history_mtime_ns = source_mtime_ns


def load_dcr_history_from_disk() -> int:
    """Populate the in-memory DCR history from the JSONL file on disk.

    Used as a lazy fallback so other request handlers don't have to wait for
    the background refresh task to finish before they can query the index.
    Returns the number of records loaded (0 if the file does not exist).
    """
    path = _dcr_history_path()
    if not os.path.isfile(path):
        return 0
    try:
        # Snapshot the mtime *before* reading so a concurrent rewrite mid-read
        # is detected next time (rather than us claiming we have the latest).
        mtime_ns = _file_mtime_ns(path)
        records = _read_dcr_history_file()
    except OSError as exc:
        logging.warning("Failed to read DCR history file %s: %s", path, exc)
        return 0
    _set_dcr_history_state(records, mtime_ns)
    logging.info("Loaded %d DCR records into memory from %s", len(records), path)
    return len(records)


def _reload_if_stale() -> None:
    """Reload the in-memory state if (a) it was never loaded, or (b) the
    JSONL on disk has a newer mtime than what we last synced from. Cheap:
    one ``os.stat`` per call. No-op if the file is missing.
    """
    path = _dcr_history_path()
    disk_mtime = _file_mtime_ns(path)
    if disk_mtime is None:
        return
    with _dcr_history_lock:
        loaded = _dcr_history_loaded
        last_mtime = _dcr_history_mtime_ns
    if not loaded or last_mtime is None or disk_mtime != last_mtime:
        load_dcr_history_from_disk()


def get_all_dcrs() -> list[dict[str, Any]]:
    """Return a snapshot of the full in-memory DCR history list.

    Reloads from disk transparently if another worker has rewritten the JSONL
    (detected via mtime) or the index hasn't been populated yet in this worker.
    """
    _reload_if_stale()
    with _dcr_history_lock:
        return list(_dcr_history_records)


def get_dcrs_for_participant(email: str) -> list[dict[str, Any]]:
    """Return DCR records the given email participates in (owner or participant)."""
    if not email:
        return []
    target = email.strip().lower()
    _reload_if_stale()
    with _dcr_history_lock:
        index = _dcr_history_by_participant
        # Case-insensitive match on email; copy into a list while holding the
        # lock so we don't expose the live dict to the caller.
        return [
            record
            for stored_email, records in index.items()
            if stored_email and stored_email.strip().lower() == target
            for record in records
        ]


# The history file is the single source of truth shared by the API workers: a
# refresh reads it, merges what Decentriq reports now, and rewrites it whole
# (atomically), so every worker picks the result up through the mtime check in
# _reload_if_stale. Only one refresh runs at a time across workers.
_DCR_REFRESH_LOCK_FILE = ".dcr_refresh.lock"
# Detail fetches that failed (e.g. a non-analytics DCR) are retried this often.
_DCR_DETAIL_MAX_ATTEMPTS = 3
_DCR_DETAIL_WORKERS = 8
# Description fields Decentriq may change after publishing; refreshed every time.
_DCR_DESCRIPTION_FIELDS = ("title", "isStopped", "updatedAt", "owner", "kind", "driverAttestationHash")


def _read_dcr_history_file() -> list[dict[str, Any]]:
    """Records from the history file, one per DCR id (a later line wins, so
    duplicates left by earlier versions collapse)."""
    path = _dcr_history_path()
    by_id: dict[str, dict[str, Any]] = {}
    no_id: list[dict[str, Any]] = []
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if record.get("id"):
                by_id[record["id"]] = record
            else:
                no_id.append(record)
    return list(by_id.values()) + no_id


def _write_dcr_history_file(records: list[dict[str, Any]]) -> None:
    path = _dcr_history_path()
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _fetch_dcr_details(client: Any, dcr_id: str) -> dict[str, Any]:
    """Nodes (name, type, first script line), cohorts and participants of a DCR."""
    dcr = client.retrieve_analytics_dcr(dcr_id=dcr_id)
    nodes = []
    for node_def in getattr(dcr, "node_definitions", []) or []:
        node_info = {"name": getattr(node_def, "name", None), "type": type(node_def).__name__}
        if node_info["type"] in ("PreviewComputeNodeDefinition", "PythonComputeNodeDefinition", "RComputeNodeDefinition"):
            script = getattr(node_def, "script", None)
            if script:
                node_info["script"] = str(script).split("\n")[0]
        nodes.append(node_info)
    # Cohort names from the metadata dictionary nodes ("<cohort>_metadata_dictionary", ...).
    cohort_names = set()
    for node in nodes:
        name = node["name"] or ""
        for suffix in ("-metadata", "_metadata", "-metadata_dictionary", "_metadata_dictionary"):
            if name.lower().endswith(suffix) and name[: -len(suffix)]:
                cohort_names.add(name[: -len(suffix)])
                break
    return {"nodes": nodes, "cohorts": sorted(cohort_names), "participants": _extract_participants(dcr)}


def refresh_dcr_history(wait: bool = True, skip_if_newer_than: float | None = None) -> dict[str, Any]:
    """Bring the DCR history up to date with Decentriq.

    One GraphQL call lists every DCR the service account is in. Known DCRs get
    their description fields (title, isStopped, ...) updated; new DCRs - and
    known ones whose details failed to load, up to _DCR_DETAIL_MAX_ATTEMPTS -
    get their nodes and participants fetched. DCRs Decentriq no longer lists
    are kept. The file is then rewritten whole, so every worker reloads it, and
    DCRs found stopped are recorded in deactivated_dcrs.json.

    wait=False returns at once when another worker is refreshing.
    skip_if_newer_than: a time.time() value; when the history file was
    rewritten after it (e.g. by a refresh this call waited for), no new fetch
    is made.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor

    lock_path = os.path.join(_decentriq_history_dir(), _DCR_REFRESH_LOCK_FILE)
    with open(lock_path, "a") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            return {"skipped": "another worker is refreshing"}
        try:
            mtime = os.path.getmtime(_dcr_history_path()) if os.path.isfile(_dcr_history_path()) else None
            if skip_if_newer_than is not None and mtime is not None and mtime >= skip_if_newer_than:
                load_dcr_history_from_disk()
                return {"skipped": "refreshed meanwhile by another request"}

            started = time.monotonic()
            client = dq.create_client(settings.decentriq_email, settings.decentriq_token)
            descriptions = [dict(d) for d in client.get_data_room_descriptions()]
            existing = {r["id"]: r for r in _read_dcr_history_file() if r.get("id")}

            records: list[dict[str, Any]] = []
            to_fetch: list[dict[str, Any]] = []
            for desc in descriptions:
                dcr_id = desc.get("id")
                if not dcr_id:
                    continue
                record = existing.pop(dcr_id, None)
                if record is None:
                    record = {**desc, "nodes": [], "participants": [], "cohorts": []}
                else:
                    record.update({k: desc[k] for k in _DCR_DESCRIPTION_FIELDS if k in desc})
                needs_details = record.get("error") or not (record.get("nodes") or record.get("participants"))
                if needs_details and int(record.get("detail_attempts") or 0) < _DCR_DETAIL_MAX_ATTEMPTS:
                    to_fetch.append(record)
                records.append(record)

            def fetch(record: dict[str, Any]) -> bool:
                try:
                    record.update(_fetch_dcr_details(client, record["id"]))
                    record.pop("error", None)
                    record.pop("detail_attempts", None)
                    return True
                except Exception as exc:
                    # Non-analytics DCRs (e.g. MEDIA) or transient errors.
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    record["detail_attempts"] = int(record.get("detail_attempts") or 0) + 1
                    return False

            with ThreadPoolExecutor(max_workers=_DCR_DETAIL_WORKERS) as pool:
                fetched_ok = sum(pool.map(fetch, to_fetch))

            # DCRs Decentriq no longer lists for the service account stay as they were.
            records.extend(existing.values())
            _write_dcr_history_file(records)
            load_dcr_history_from_disk()

            newly_stopped = 0
            known_stopped = _load_deactivated()
            for record in records:
                if record.get("isStopped") and record.get("id") not in known_stopped:
                    _record_deactivation(record["id"], _dcr_creator(record), "decentriq")
                    newly_stopped += 1

            summary = {
                "dcrs": len(records),
                "listed_by_decentriq": len(descriptions),
                "details_fetched": fetched_ok,
                "details_failed": len(to_fetch) - fetched_ok,
                "newly_stopped": newly_stopped,
                "seconds": round(time.monotonic() - started, 1),
            }
            logging.info("DCR history refreshed: %s", summary)
            return summary
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@router.post(
    "/refresh-all-dcrs-via-decentriq-api",
    name="Refresh the local DCR history JSONL via the Decentriq API",
    response_description="Summary stats and path to the JSONL file",
)
async def api_refresh_all_dcrs_via_decentriq_api(
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Admin-only. Same refresh as the My DCRs button (see refresh_dcr_history)."""
    _require_admin(user)
    # Run the (blocking) SDK calls off the event loop.
    import asyncio
    return await asyncio.to_thread(refresh_dcr_history)


@router.get(
    "/my-dcrs",
    name="List DCRs for the current user",
    response_description="DCR records where the current user is a participant",
)
async def api_my_dcrs(
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Return all DCR records (from the Decentriq API history) where the
    authenticated user appears as owner or participant.
    """
    user_email = user.get("email") if isinstance(user, dict) else None
    if not user_email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    records = _with_deactivation(get_dcrs_for_participant(user_email), user_email)
    return {"dcrs": records, "count": len(records), "email": user_email}


@router.post(
    "/my-dcrs/refresh",
    name="Refresh DCR history and return current user's DCRs",
    response_description="Summary of the refresh plus the user's DCR records",
)
async def api_refresh_my_dcrs(
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Refresh the DCR history from the Decentriq API for every worker, then
    return the records relevant to the authenticated user. When a refresh is
    already running, this waits for it and uses its result instead of starting
    another one.
    """
    user_email = user.get("email") if isinstance(user, dict) else None
    if not user_email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    import asyncio
    import time
    requested_at = time.time()
    summary = await asyncio.to_thread(refresh_dcr_history, True, requested_at)
    records = _with_deactivation(get_dcrs_for_participant(user_email), user_email)
    return {"dcrs": records, "count": len(records), "email": user_email, "refresh_summary": summary}


# ---------------------------------------------------------------------------
# Deactivating (stopping) a DCR. Irreversible: no computation can run in it
# afterwards. Decentriq lets only a DCR's owner - the participant holding the
# 'manager' permission, set by .with_owner() - stop it. That owner is the DCR's
# creator here, and only they are offered the action:
#   - owner is the service account (every DCR the explorer publishes now, and
#     the older ones): the service account's own My DCRs page stops it
#     directly through the API;
#   - owner is a user (DCRs published in between, with .with_owner(<wizard user>);
#     briefly also with the service account as a second manager, which
#     Decentriq accepted at publish time but refused users at access time):
#     neither the service account nor the explorer can stop it, so the user
#     stops it on the Decentriq platform and My DCRs then asks Decentriq (as
#     the service account, which may read the status) whether it is stopped.
# Deactivations are kept in a small JSON file, so every worker shows them at
# once (the DCR history only picks up isStopped on its next refresh).
# ---------------------------------------------------------------------------

_deactivation_lock = threading.Lock()


def _deactivated_path() -> str:
    return os.path.join(_decentriq_history_dir(), "deactivated_dcrs.json")


def _load_deactivated() -> dict[str, Any]:
    try:
        with open(_deactivated_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        logging.warning("Deactivated DCRs file unreadable: %s", exc)
        return {}


def _dcr_managers(record: dict[str, Any]) -> list[str]:
    """Participants holding the DCR's 'manager' permission (shown as the Owner
    role), i.e. whoever .with_owner() named: the only accounts Decentriq lets
    stop the DCR."""
    return [
        (p.get("email") or "").strip().lower()
        for p in record.get("participants") or []
        if "Owner" in (p.get("roles") or []) and p.get("email")
    ]


_TITLE_CREATOR_RE = re.compile(r"created\s+by\s+([^\s<>()\[\]]+@[^\s<>()\[\]]+)\s*$", re.IGNORECASE)

# The app's own records of who created a room, consulted when the platform
# cannot tell (the service account is the only manager since October 2026).
_creator_records_cache: dict[str, Any] = {"mtime": None, "by_id": {}}


def _creators_from_app_records() -> dict[str, str]:
    """{dcr_id: creator email} from the explorer's own logs: the analysis DCR
    event log (dcr_publish_succeeded carries dcr_id and user_email), the
    no-code room records (created_by) and the provision log ("User")."""
    out: dict[str, str] = {}
    try:
        for ev in read_events():
            if ev.get("event") == "dcr_publish_succeeded" and ev.get("dcr_id") and ev.get("user_email"):
                out.setdefault(ev["dcr_id"], str(ev["user_email"]).strip().lower())
    except Exception as exc:
        logging.debug("creator lookup: event log unavailable: %s", exc)
    try:
        from src.nocode import ROOMS_DIR
        if os.path.isdir(ROOMS_DIR):
            for fname in os.listdir(ROOMS_DIR):
                if fname.endswith(".json"):
                    with open(os.path.join(ROOMS_DIR, fname), encoding="utf-8") as fh:
                        info = json.load(fh)
                    if info.get("dcr_id") and info.get("created_by"):
                        out.setdefault(info["dcr_id"], str(info["created_by"]).strip().lower())
    except Exception as exc:
        logging.debug("creator lookup: no-code records unavailable: %s", exc)
    try:
        with open("/data/provisions_log.jsonl") as f:
            for entry in json.load(f):
                if entry.get("DCR_id") and entry.get("User"):
                    out.setdefault(entry["DCR_id"], str(entry["User"]).strip().lower())
    except Exception:
        pass
    return out


def _creator_from_app_records(dcr_id: str) -> str | None:
    """Cached per process; rebuilt when the event log folder changes."""
    try:
        logs_dir = os.path.join(settings.data_folder, "logs")
        marker = max((os.path.getmtime(os.path.join(logs_dir, f)) for f in os.listdir(logs_dir)), default=None) if os.path.isdir(logs_dir) else None
    except Exception:
        marker = None
    if _creator_records_cache["mtime"] != marker or not _creator_records_cache["by_id"]:
        _creator_records_cache["by_id"] = _creators_from_app_records()
        _creator_records_cache["mtime"] = marker
    return _creator_records_cache["by_id"].get(dcr_id)


def _dcr_creator(record: dict[str, Any]) -> str | None:
    """The person who created the DCR in the explorer. In order:
    1. a manager (Owner) that is not the service account - rooms published
       with the user as owner, before the service account became sole manager;
    2. the explorer's own creation records (event log, no-code room files,
       provision log), matched on the DCR id;
    3. the title's "... - created by <email>" suffix, which both room builders append;
    4. the first manager (the service account) for old rooms with none of the above."""
    managers = _dcr_managers(record)
    users = [m for m in managers if not _is_service_account(m)]
    if users:
        return users[0]
    dcr_id = record.get("id") or ""
    if dcr_id:
        from_records = _creator_from_app_records(dcr_id)
        if from_records:
            return from_records
    m = _TITLE_CREATOR_RE.search(record.get("title") or "")
    if m:
        return m.group(1).strip().lower()
    return managers[0] if managers else None


def _is_service_account(email: str | None) -> bool:
    return bool(email) and email == (settings.decentriq_email or "").strip().lower()


def _with_deactivation(records: list[dict[str, Any]], email: str) -> list[dict[str, Any]]:
    """Copies of the user's DCR records with creator / deactivated /
    can_deactivate / deactivate_in_app (the creator is the service account,
    which can stop the DCR itself)."""
    deactivated = _load_deactivated()
    email = (email or "").strip().lower()
    out = []
    for record in records:
        info = deactivated.get(record.get("id") or "")
        stopped = bool(info) or bool(record.get("isStopped"))
        creator = _dcr_creator(record)
        managers = _dcr_managers(record)
        # The explorer can stop a room itself when the service account holds
        # the manager permission; the creator (or the service account) may ask it to.
        service_is_manager = any(_is_service_account(m) for m in managers)
        out.append({
            **record,
            "creator": creator,
            "deactivated": stopped,
            "deactivated_at": (info or {}).get("at"),
            "deactivated_by": (info or {}).get("by"),
            # Records written before "source" existed come from stops made in My DCRs.
            "deactivated_source": ((info or {}).get("source") or "explorer") if info else None,
            "can_deactivate": not stopped and ((creator is not None and creator == email) or (service_is_manager and _is_service_account(email))),
            "deactivate_in_app": service_is_manager,
        })
    return out


def _is_dcr_stopped(dcr_id: str) -> bool:
    client = dq.create_client(settings.decentriq_email, settings.decentriq_token)
    for desc in client.get_data_room_descriptions():
        if desc.get("id") == dcr_id:
            return bool(desc.get("isStopped"))
    raise LookupError("DCR not found on Decentriq for the service account")


@router.post(
    "/my-dcrs/{dcr_id}/check-deactivated",
    name="Ask Decentriq whether a DCR has been deactivated (stopped)",
)
async def api_check_dcr_deactivated(dcr_id: str, user: Any = Depends(get_current_user)) -> dict[str, Any]:
    """Called after the creator has stopped the DCR on the Decentriq platform.
    Any participant may ask; a stop found here is recorded for every worker."""
    user_email = ((user.get("email") if isinstance(user, dict) else "") or "").strip().lower()
    if not user_email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    record = next((r for r in get_dcrs_for_participant(user_email) if r.get("id") == dcr_id), None)
    if record is None:
        raise HTTPException(status_code=404, detail="DCR not found among your Data Clean Rooms")
    import asyncio
    try:
        stopped = await asyncio.to_thread(_is_dcr_stopped, dcr_id)
    except Exception as exc:
        logging.error("Checking the status of DCR %s failed: %s", dcr_id, exc)
        raise HTTPException(status_code=502, detail=f"Could not read the DCR's status from Decentriq: {exc}")
    if not stopped:
        return {"dcr_id": dcr_id, "deactivated": False}
    # Only the creator can stop it; the time is when the explorer found it stopped.
    info = _record_deactivation(dcr_id, _dcr_creator(record), "decentriq")
    logging.info("DCR %s found deactivated (checked by %s)", dcr_id, user_email)
    return {"dcr_id": dcr_id, "deactivated": True, "deactivated_at": info.get("at"),
            "deactivated_by": info.get("by"), "deactivated_source": info.get("source")}


def _record_deactivation(dcr_id: str, by: str | None, source: str) -> dict[str, Any]:
    """Store a deactivation for every worker (keeping an earlier record).
    source "explorer": stopped from My DCRs, so "at" is when it was stopped;
    source "decentriq": stopped on the Decentriq platform, so "at" is only when
    the explorer found it stopped."""
    with _deactivation_lock:
        data = _load_deactivated()
        info = data.get(dcr_id) or {"at": datetime.now().isoformat(timespec="seconds"), "by": by, "source": source}
        data[dcr_id] = info
        tmp = f"{_deactivated_path()}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, _deactivated_path())
    with _dcr_history_lock:
        for r in _dcr_history_records:
            if r.get("id") == dcr_id:
                r["isStopped"] = True
    return info


def _stop_dcr_as_service_account(dcr_id: str) -> None:
    client = dq.create_client(settings.decentriq_email, settings.decentriq_token)
    dcr = client.retrieve_analytics_dcr(dcr_id)
    try:
        dcr.stop()
    except Exception:
        # Already stopped (e.g. on the Decentriq platform) counts as done.
        if not _is_dcr_stopped(dcr_id):
            raise


@router.post(
    "/my-dcrs/{dcr_id}/deactivate",
    name="Deactivate (stop) a DCR owned by the service account - irreversible",
)
async def api_deactivate_dcr(dcr_id: str, user: Any = Depends(get_current_user)) -> dict[str, Any]:
    """Only for DCRs whose owner (manager) is the service account, requested by
    the service account itself; any other DCR is stopped by its owner on the
    Decentriq platform."""
    user_email = ((user.get("email") if isinstance(user, dict) else "") or "").strip().lower()
    if not user_email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    record = next((r for r in get_dcrs_for_participant(user_email) if r.get("id") == dcr_id), None)
    if record is None:
        raise HTTPException(status_code=404, detail="DCR not found among your Data Clean Rooms")
    creator = _dcr_creator(record)
    service_is_manager = any(_is_service_account(m) for m in _dcr_managers(record))
    if not service_is_manager:
        raise HTTPException(status_code=403, detail="This DCR is not managed by the explorer's service account: its owner stops it on the Decentriq platform")
    if creator != user_email and not _is_service_account(user_email):
        raise HTTPException(status_code=403, detail="Only the creator of this DCR (or the service account) can deactivate it from here")
    import asyncio
    try:
        await asyncio.to_thread(_stop_dcr_as_service_account, dcr_id)
    except Exception as exc:
        logging.error("Deactivating DCR %s failed: %s", dcr_id, exc)
        raise HTTPException(status_code=502, detail=f"Decentriq could not deactivate the DCR: {exc}")
    info = _record_deactivation(dcr_id, user_email, "explorer")
    logging.info("DCR %s deactivated by %s", dcr_id, user_email)
    return {"dcr_id": dcr_id, "deactivated": True, "deactivated_at": info.get("at"),
            "deactivated_by": info.get("by"), "deactivated_source": info.get("source")}


@router.get(
    "/my-dcrs/last-modified",
    name="Get last modified timestamp of DCR history",
    response_description="ISO timestamp of when the DCR history JSONL file was last modified",
)
async def api_dcr_history_last_modified(
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Return the last modified timestamp of the DCR history JSONL file."""
    user_email = user.get("email") if isinstance(user, dict) else None
    if not user_email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    
    history_path = _dcr_history_path()
    try:
        mtime_ns = os.path.getmtime(history_path)
        mtime = datetime.fromtimestamp(mtime_ns)
        return {"last_modified": mtime.isoformat()}
    except FileNotFoundError:
        return {"last_modified": None}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to get last modified: {exc}")


@router.post("/check-shuffled-samples")
async def check_shuffled_samples(
    cohorts_request: dict[str, Any],
    user: Any = Depends(get_current_user),
) -> dict[str, Any]:
    """Check which cohorts have shuffled sample files available.
    
    Accessible to all authenticated users.
    """
    try:
        cohorts_with_samples = []
        cohorts_without_samples = []
        
        for cohort_id in cohorts_request.get("cohorts", {}).keys():
            storage_dir = os.path.join(settings.data_folder, f"dcr_output_{cohort_id}")
            shuffled_csv = os.path.join(storage_dir, "shuffled_sample.csv")
            
            if os.path.exists(shuffled_csv):
                cohorts_with_samples.append(cohort_id)
            else:
                cohorts_without_samples.append(cohort_id)
        
        return {
            "cohorts_with_samples": cohorts_with_samples,
            "cohorts_without_samples": cohorts_without_samples
        }
        
    except Exception as e:
        logging.error(f"Failed to check shuffled samples: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to check shuffled samples: {str(e)}"
        )


def update_provision_log(new_dcr):
    try:
        with open("/data/provisions_log.jsonl") as f:
            log = json.load(f)
            log.append(new_dcr)
    except:
        log = [new_dcr]
    with open("/data/provisions_log.jsonl", "w") as f:
        json.dump(log, f)
