import os
import re # Import re for regex matching in metadata_filepath
from dataclasses import asdict, dataclass, field
from typing import Optional

from src.config import settings


@dataclass
class VariableCategory:
    """Metadata about a category (possible values) of a cohort variable"""

    value: str
    label: str
    concept_id: Optional[str] = None
    mapped_id: Optional[str] = None
    mapped_label: Optional[str] = None


@dataclass
class CohortVariable:
    """Metadata about a variable (aka. column) in a cohort"""

    var_name: str
    var_label: str
    var_type: str
    count: int
    max: Optional[str] = None
    min: Optional[str] = None
    units: Optional[str] = None
    visits: Optional[str] = None
    visit_concept_name: Optional[str] = None
    # Standard code / OMOP id of the visit concept (dictionary columns VISIT
    # CONCEPT CODE / VISIT OMOP ID); used by the visit-mapping consistency check.
    visit_concept_code: Optional[str] = None
    visit_omop_id: Optional[str] = None
    formula: Optional[str] = None
    definition: Optional[str] = None
    concept_id: Optional[str] = None
    concept_code: Optional[str] = None
    concept_name: Optional[str] = None
    omop_id: Optional[str] = None
    mapped_id: Optional[str] = None
    mapped_label: Optional[str] = None
    omop_domain: Optional[str] = None
    source_name: Optional[str] = None
    source_label: Optional[str] = None
    additional_context: Optional[str] = None
    unit_concept_name: Optional[str] = None
    index: Optional[int] = None
    na: int = 0
    categories: list[VariableCategory] = field(default_factory=list)


@dataclass
class Cohort:
    """Metadata about a cohort (1 tabular data file)"""

    cohort_id: str
    # study_type = Excel "Study Type" column (e.g. Observational, Interventional)
    # study_design = Excel "Study Design" column (e.g. Cohort study, RCT)
    # These replace the older, overloaded `cohort_type` field. Both are kept as
    # strings so the UI always renders the spreadsheet value verbatim.
    cohort_email: list[str] = field(default_factory=list)
    institution: str = ""
    study_type: Optional[str] = None
    study_design: Optional[str] = None
    study_participants: Optional[str] = None
    study_duration: Optional[str] = None
    study_ongoing: Optional[str] = None
    study_population: Optional[str] = None
    study_objective: Optional[str] = None
    primary_outcome_spec: Optional[str] = None
    secondary_outcome_spec: Optional[str] = None
    morbidity: Optional[str] = None
    study_start: Optional[str] = None
    study_end: Optional[str] = None
    male_percentage: Optional[float] = None
    female_percentage: Optional[float] = None
    age_distribution: dict[str, float] = field(default_factory=dict)  # e.g., {"18-39": 25, "40-64": 50, "65+": 25}
    # Contact information fields
    administrator: Optional[str] = None
    administrator_email: Optional[str] = None
    study_contact_person: Optional[str] = None
    study_contact_person_email: Optional[str] = None
    # The cohorts spreadsheet's current contact columns: "PI" / "PI Email
    # Address" and "Data provider" / "Data provider email address". The legacy
    # fields above mirror them (administrator = PI, study contact person = data
    # provider) so older code and spreadsheets keep working. cohort_email is the
    # union of both email columns: everyone in it may edit/upload for the
    # cohort; only the data providers are invited into DCRs as data owners.
    pi: Optional[str] = None
    pi_email: Optional[str] = None
    data_provider: Optional[str] = None
    data_provider_email: Optional[str] = None
    references: list[str] = field(default_factory=list)
    # Additional metadata fields
    population_location: Optional[str] = None
    language: Optional[str] = None
    data_collection_frequency: Optional[str] = None
    interventions: Optional[str] = None
    # Additional fields captured from the Cohorts spreadsheet. Treated as free
    # text (string) even when they look numeric (e.g. "Enrolled with CVD (%)"),
    # per user preference -- values are rendered verbatim on the cohort page.
    anonymisation_technique: Optional[str] = None
    dataset_format: Optional[str] = None
    coding_system: Optional[str] = None
    comparator: Optional[str] = None
    # Oct-2025 spreadsheet column: extra data types held (e.g. "omics",
    # "imaging"), verbatim. Its "Data access" and "Data available in DEC"
    # columns are deliberately not stored: the explorer tracks DCR profiling
    # itself, in more detail.
    available_data_types: Optional[str] = None
    # Dec-2026 spreadsheet columns "Morbidity ICD10 Code" and "Morbidity ICD10
    # Term": each cell a ';'-separated list, kept in the sheet's order. The
    # terms are the study cards' tags and a filter of the explore page.
    morbidity_icd10_codes: list[str] = field(default_factory=list)
    morbidity_icd10_terms: list[str] = field(default_factory=list)
    race_ethnicity: Optional[str] = None
    enrolled_with_diabetes: Optional[str] = None
    enrolled_with_cvd: Optional[str] = None
    part_of_study: Optional[str] = None
    # Inclusion criteria fields
    sex_inclusion: Optional[str] = None
    health_status_inclusion: Optional[str] = None
    clinically_relevant_exposure_inclusion: Optional[str] = None
    age_group_inclusion: Optional[str] = None
    bmi_range_inclusion: Optional[str] = None
    ethnicity_inclusion: Optional[str] = None
    family_status_inclusion: Optional[str] = None
    hospital_patient_inclusion: Optional[str] = None
    use_of_medication_inclusion: Optional[str] = None
    
    # Exclusion criteria fields
    health_status_exclusion: Optional[str] = None
    bmi_range_exclusion: Optional[str] = None
    limited_life_expectancy_exclusion: Optional[str] = None
    need_for_surgery_exclusion: Optional[str] = None
    surgical_procedure_history_exclusion: Optional[str] = None
    clinically_relevant_exposure_exclusion: Optional[str] = None
    variables: dict[str, CohortVariable] = field(default_factory=dict)
    can_edit: bool = False
    physical_dictionary_exists: bool = False # New field
    # EDA output markers, derived by inspecting the cohort's DCR output folder
    # (data/dcr_output_{cohort_id}) whenever the cache is built/refreshed and
    # after the compute-get-output endpoint runs.
    #   eda_version:      "v2" if eda_output_v2_{id}.json exists, "v1" if only
    #                     the legacy eda_output_{id}.json exists, else None.
    #   has_longitudinal: True if eda_longitudinal_v1_{id}.json exists.
    eda_version: Optional[str] = None
    has_longitudinal: bool = False
    # Dates of the files behind the cohort, read from the file system together
    # with the EDA markers (cohort_cache.apply_eda_status). ISO dates
    # ("2026-11-13"), None when the file does not exist.
    #   dictionary_updated_at:        the current *_datadictionary.csv in data/cohorts/<id>
    #   eda_updated_at:               the newest eda_*.json in data/dcr_output_<id>
    #   shuffled_sample_generated_at: shuffled_sample.csv in data/dcr_output_<id>
    dictionary_updated_at: Optional[str] = None
    eda_updated_at: Optional[str] = None
    shuffled_sample_generated_at: Optional[str] = None

    def dict(self):
        return {k: str(v) for k, v in asdict(self).items()}

    @property
    def folder_path(self) -> str:
        return os.path.join(settings.data_folder, "cohorts", self.cohort_id)

    @property
    def metadata_filepath(self) -> str:
        if not os.path.exists(self.folder_path) or not os.path.isdir(self.folder_path):
            # If folder doesn't exist, no file can be found.
            raise FileNotFoundError(f"Cohort data folder not found for {self.cohort_id} at {self.folder_path}")

        candidate_files = []
        for filename in os.listdir(self.folder_path):
            filepath = os.path.join(self.folder_path, filename)
            if not os.path.isfile(filepath): # Skip directories
                continue

            # Check for the suffix and exclude known non-primary files
            if filename.endswith("_datadictionary.csv") and \
               not "_noHeader" in filename and \
               not re.match(r'.*_\d{8}_\d{6}\.csv$', filename): # Exclude timestamped backups
                candidate_files.append(filepath)
        
        if not candidate_files:
            raise FileNotFoundError(f"No suitable metadata dictionary file found for cohort {self.cohort_id} in {self.folder_path}")
        
        # If multiple candidates, pick the most recently modified one
        if len(candidate_files) > 1:
            # Sort by modification time, most recent first
            candidate_files.sort(key=lambda f: os.path.getmtime(f), reverse=True)
            # Potentially log a warning if multiple candidates are found, as it might indicate a cleanup issue
            # logging.warning(f"Multiple candidate dictionary files found for cohort {self.cohort_id}, selecting most recent: {candidate_files[0]}")
        
        return candidate_files[0]
        # return os.path.join(self.folder_path, f"{self.cohort_id}_datadictionary.csv")
        # return os.path.join(self.folder_path, f"{self.cohort_id}-metadata.csv")
