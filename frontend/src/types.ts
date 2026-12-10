export interface Cohort {
  cohort_id: string;
  cohort_email: string[];
  institution: string;
  // study_type = Excel "Study Type" column (e.g. Observational)
  // study_design = Excel "Study Design" column (e.g. Cohort study)
  study_type: string;
  study_design?: string;
  study_participants: string;
  study_population: string;
  study_duration: string;
  study_ongoing: string;
  study_objective: string;
  primary_outcome_spec: string;
  secondary_outcome_spec: string;
  morbidity: string;
  study_start: string;
  study_end: string;
  male_percentage: number | null;
  female_percentage: number | null;
  age_distribution?: {[key: string]: number};  // e.g., {"18-39": 25, "40-64": 50, "65+": 25}
  // Contact information fields
  // Legacy names (administrator = PI, study contact person = data provider)
  administrator?: string;
  administrator_email?: string;
  study_contact_person?: string;
  study_contact_person_email?: string;
  // Current spreadsheet columns: PI / PI Email Address, Data provider / Data provider email address
  pi?: string;
  pi_email?: string;
  data_provider?: string;
  data_provider_email?: string;
  references?: string[];
  // EDA output markers derived on the backend from the cohort's DCR output
  // folder. eda_version is "v2" when the structured v2 EDA JSON exists, "v1"
  // when only the legacy EDA JSON exists, else null/undefined. has_longitudinal
  // is true when the longitudinal analysis JSON exists.
  eda_version?: 'v1' | 'v2' | null;
  // Dates (ISO, "2026-11-13") of the files behind the cohort, read from the
  // server's file system when the cache is built or refreshed; null when the
  // file does not exist.
  dictionary_updated_at?: string | null;
  eda_updated_at?: string | null;
  shuffled_sample_generated_at?: string | null;
  has_longitudinal?: boolean;
  can_edit?: boolean;

  // Additional metadata fields
  population_location?: string;
  language?: string;
  data_collection_frequency?: string;
  interventions?: string;
  // Additional free-text fields from the Cohorts spreadsheet
  anonymisation_technique?: string;
  dataset_format?: string;
  coding_system?: string;
  available_data_types?: string;
  // ICD-10 codes and terms of the study's morbidities, paired by position.
  morbidity_icd10_codes?: string[];
  morbidity_icd10_terms?: string[];
  comparator?: string;
  race_ethnicity?: string;
  enrolled_with_diabetes?: string;
  enrolled_with_cvd?: string;
  part_of_study?: string;
  // Inclusion criteria fields
  sex_inclusion?: string;
  health_status_inclusion?: string;
  clinically_relevant_exposure_inclusion?: string;
  age_group_inclusion?: string;
  bmi_range_inclusion?: string;
  ethnicity_inclusion?: string;
  family_status_inclusion?: string;
  hospital_patient_inclusion?: string;
  use_of_medication_inclusion?: string;
  
  // Exclusion criteria fields
  health_status_exclusion?: string;
  bmi_range_exclusion?: string;
  limited_life_expectancy_exclusion?: string;
  need_for_surgery_exclusion?: string;
  surgical_procedure_history_exclusion?: string;
  clinically_relevant_exposure_exclusion?: string;
  variables: {[key: string]: Variable};
}

export interface Variable {
  var_name: string;
  var_label: string;
  var_type: string;
  count: number;
  na: number;
  max: string;
  min: string;
  units: string;
  visits: string;
  visit_concept_name: string;
  visit_concept_code?: string | null;
  visit_omop_id?: string | null;
  formula: string;
  definition: string;
  omop_domain: string;
  index: number;
  concept_id: string;
  concept_code?: string;
  concept_name?: string;
  omop_id?: string;
  mapped_id: string | null;
  mapped_label: string | null;
  source_name?: string | null;
  source_label?: string | null;
  additional_context?: string | null;
  unit_concept_name?: string | null;
  categories: Category[];
  [key: string]: any;
}

export interface Category {
  value: string;
  label: string;
  concept_id: string | null;
  mapped_id: string | null;
  mapped_label: string | null;
}

export interface Concept {
  label: string;
  domain: string;
  id: string;
  vocabulary: string;
}

export interface AutocompleteConceptProps {
  onSelect: (suggestion: Concept) => void;
  query?: string;
  value?: string;
  domain?: string;
  index?: string;
  cohortId?: string;
  tooltip?: string;
  canEdit?: boolean;
}
