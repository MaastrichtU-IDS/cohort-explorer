'use client';

import React, {useState, useMemo, useEffect, useCallback} from 'react';
import {useRouter} from 'next/router';
import {useCohorts} from '@/components/CohortsContext';
import FilterByMetadata from '@/components/FilterByMetadata';
import {Cohort} from '@/types';
import VariablesList from '@/components/VariablesList';
import SemanticMatchesModal from '@/components/SemanticMatchesModal';
import SemanticMatchesBadge, {matchedFrameClass} from '@/components/SemanticMatchesBadge';
import {EMPTY_SEMANTIC_MATCH_INDEX, SemanticMatchIndex, semanticMatchKey} from '@/utils/semanticMatches';
import CohortSummaryGraphs from '@/components/CohortSummaryGraphs';
import GenderPieChart from '@/components/GenderPieChart';
import AgeDistributionBar from '@/components/AgeDistributionBar';
import AgeRangeWhisker from '@/components/AgeRangeWhisker';
import {Users} from 'react-feather';
import {parseSearchQuery, searchInObject, highlightSearchTerms} from '@/utils/search';
import {apiUrl} from '@/utils';
import EdaDashboard from '@/components/eda/EdaDashboard';
import VariableGraphModal from '@/components/VariableGraphModal';
import {parseEdaJson} from '@/utils/edaParsing';
import AutocompleteConcept from '@/components/AutocompleteConcept';
import {InfoIcon} from '@/components/Icons';
import {fetchEdaOutput} from '@/utils/variableStats';
import LoginPrompt from '@/components/LoginPrompt';
import {ExploreDataQualityTab} from '@/components/DataQualityIssues';

// "2026-11-13" (ISO date from the cache) -> "13.11.2026" (dd.mm.yyyy); when the
// file does not exist the caller's wording for "missing" is shown instead.
const formatFileDate = (iso?: string | null, missing = 'not available'): string => {
  if (!iso) return missing;
  const [y, m, d] = iso.split('-');
  return y && m && d ? `${d}.${m}.${y}` : iso;
};


// Helper component to render highlighted text
const HighlightedText = ({text, searchTerms, searchMode, noHighlight}: {text: string, searchTerms: string[], searchMode?: 'or' | 'and' | 'exact', noHighlight?: boolean}) => {
  if (noHighlight) {
    return <span>{text}</span>;
  }
  const highlightedHtml = highlightSearchTerms(text, searchTerms, searchMode);
  
  if (highlightedHtml === text) {
    return <span>{text}</span>;
  }
  
  return <span dangerouslySetInnerHTML={{__html: highlightedHtml}} />;
};

// Normalize text for fuzzy matching: split camelCase and replace common separators with spaces
const normalizeText = (text: string): string =>
  text
    .replace(/([a-z])([A-Z])/g, '$1 $2')   // camelCase: aB → a B
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2') // acronym boundary: ABc → A Bc
    .replace(/[_\-.,—]/g, ' ');

// Helper function to check if text matches search terms (reusable)
const matchesSearchTerms = (text: string | string[] | null | undefined, searchTerms: string[], searchMode: 'or' | 'and' | 'exact'): boolean => {
  // A list field (the ICD-10 morbidity terms) is searched as its values joined.
  if (Array.isArray(text)) text = text.join('; ');
  if (!text || searchTerms.length === 0) return false;
  const textNorm = normalizeText(String(text).toLowerCase());
  
  if (searchMode === 'exact') {
    return textNorm.includes(normalizeText(searchTerms.join(' ').toLowerCase()));
  } else if (searchMode === 'and') {
    return searchTerms.every(term => textNorm.includes(normalizeText(term.toLowerCase())));
  } else { // 'or' mode
    return searchTerms.some(term => textNorm.includes(normalizeText(term.toLowerCase())));
  }
};

// Table-based search results component — one row per cohort, columns show matched elements
const SearchResultsTable = React.memo(({cohortsData, searchTerms, searchMode, searchScope, onCohortClick, statsVarsByCohort}: {
  cohortsData: Record<string, Cohort>,
  searchTerms: string[],
  searchMode: 'or' | 'and' | 'exact',
  searchScope: 'cohorts' | 'variables' | 'all',
  onCohortClick: (cohortId: string) => void,
  // cohortId -> lowercased names of variables with summary statistics; those
  // get a 📊 chip that opens the graph modal directly.
  statsVarsByCohort?: Record<string, Set<string>>
}) => {
  const [graphModal, setGraphModal] = useState<{cohortId: string; varName: string} | null>(null);
  const varHasStats = (cohortId: string, varName: string) =>
    !!statsVarsByCohort?.[cohortId]?.has(String(varName || '').toLowerCase().trim());
  const results = useMemo(() => {
    if (searchTerms.length === 0) return [] as {cohortId: string; matchedSections: string[]; matchedVariables: string[]}[];

    const fieldToSection: Record<string, string> = {
      'cohort_id': 'Cohort Name',
      'institution': 'Institution',
      'study_type': 'Study Type',
      'study_design': 'Study Design',
      'study_objective': 'Study Objective',
      'morbidity': 'Morbidity',
      'morbidity_icd10_terms': 'Morbidity (ICD-10)',
      'study_participants': 'Study Participants',
      'study_population': 'Study Population',
      'population_location': 'Population Location',
      'primary_outcome_spec': 'Primary Outcome Specification',
      'secondary_outcome_spec': 'Secondary Outcome Specification',
      'interventions': 'Interventions',
      'comparator': 'Comparator',
      'race_ethnicity': 'Race/Ethnicity',
      'part_of_study': 'Part of Study',
    };
    const searchableCohortFields = Object.keys(fieldToSection);
    const searchableVarFields = ['var_name', 'var_label', 'concept_name', 'mapped_label', 'omop_domain', 'concept_code', 'omop_id'];
    const searchableCatFields = ['value', 'label', 'mapped_label'];

    const cohortResults: {cohortId: string; matchedSections: string[]; matchedVariables: string[]}[] = [];

    Object.entries(cohortsData).forEach(([cohortId, cohortData]) => {
      const cohortWithId = { ...cohortData, cohort_id: cohortId };
      const matchedSections: string[] = [];
      const matchedVariables: string[] = [];

      if (searchScope === 'cohorts' || searchScope === 'all') {
        searchableCohortFields.forEach(field => {
          if (matchesSearchTerms((cohortWithId as any)[field], searchTerms, searchMode)) {
            matchedSections.push(fieldToSection[field]);
          }
        });
      }

      if (searchScope === 'variables' || searchScope === 'all') {
        Object.entries(cohortData.variables || {}).forEach(([varName, varData]: any) => {
          const variableWithName = { ...varData, var_name: varName };
          const varMatches = searchableVarFields.some(field =>
            matchesSearchTerms(variableWithName[field], searchTerms, searchMode)
          );
          const catMatches = !varMatches && varData.categories?.some((cat: any) =>
            searchableCatFields.some(field => matchesSearchTerms(cat[field], searchTerms, searchMode))
          );
          if (varMatches || catMatches) {
            matchedVariables.push(varName);
          }
        });
      }

      if (matchedSections.length > 0 || matchedVariables.length > 0) {
        cohortResults.push({ cohortId, matchedSections, matchedVariables });
      }
    });

    return cohortResults;
  }, [cohortsData, searchTerms, searchMode, searchScope]);

  if (results.length === 0) {
    return (
      <div className="text-gray-500 py-2">
        No matches found for &quot;{searchTerms.join(' ')}&quot;.
      </div>
    );
  }

  const totalMetadataMatches = results.reduce((sum, r) => sum + r.matchedSections.length, 0);
  const totalVariableMatches = results.reduce((sum, r) => sum + r.matchedVariables.length, 0);

  return (
    <div>
      <div className="text-sm text-gray-600 dark:text-gray-400 mb-2">
        Found <strong className="text-primary">{results.length}</strong> cohort{results.length !== 1 ? 's' : ''} with matches
        {totalMetadataMatches > 0 && <> · <strong className="text-primary">{totalMetadataMatches}</strong> metadata section{totalMetadataMatches !== 1 ? 's' : ''}</>}
        {totalVariableMatches > 0 && <> · <strong className="text-primary">{totalVariableMatches}</strong> variable{totalVariableMatches !== 1 ? 's' : ''}</>}
        {results.some(r => r.matchedVariables.some(v => varHasStats(r.cohortId, v))) && (
          <span className="ml-2 text-xs text-teal-700 dark:text-teal-400">
            · 📊 = summary statistics available (click the variable to view)
          </span>
        )}
      </div>
      {/* Tall enough for ~15-20 result rows before scrolling kicks in (capped
          to the viewport on small screens). */}
      <div className="overflow-x-auto max-h-[min(48rem,70vh)] overflow-y-auto border border-base-300 rounded-lg">
        <table className="table table-zebra table-sm">
          <thead className="sticky top-0 z-10">
            <tr>
              <th>Cohort</th>
              {searchScope !== 'variables' && <th>Matched Metadata</th>}
              {searchScope !== 'cohorts' && <th>Matched Variables</th>}
              <th className="text-right">Total</th>
            </tr>
          </thead>
          <tbody>
            {results.map(({cohortId, matchedSections, matchedVariables}) => (
              <tr
                key={cohortId}
                className="hover cursor-pointer transition-colors"
                onClick={() => onCohortClick(cohortId)}
                title={`Click to search within ${cohortId}`}
              >
                <td className="font-semibold whitespace-nowrap">
                  <HighlightedText text={cohortId} searchTerms={searchTerms} searchMode={searchMode} noHighlight />
                </td>
                {searchScope !== 'variables' && (
                  <td>
                    {matchedSections.length > 0 ? (
                      <div className="flex flex-wrap gap-1">
                        {matchedSections.map((section, idx) => (
                          <span key={idx} className="badge badge-sm badge-ghost">
                            {section}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="text-gray-400">—</span>
                    )}
                  </td>
                )}
                {searchScope !== 'cohorts' && (
                <td>
                  {matchedVariables.length > 0 ? (
                    <div className="flex flex-wrap gap-1 max-w-md">
                      {matchedVariables.slice(0, 5).map((varName, idx) =>
                        varHasStats(cohortId, varName) ? (
                          <span
                            key={idx}
                            className="badge badge-sm badge-outline border-teal-400 text-teal-700 dark:text-teal-400 cursor-pointer hover:bg-teal-50 dark:hover:bg-teal-900/30"
                            title="Summary statistics available — click to view"
                            onClick={e => {
                              e.stopPropagation();
                              setGraphModal({cohortId, varName});
                            }}
                          >
                            <HighlightedText text={varName} searchTerms={searchTerms} searchMode={searchMode} noHighlight />
                            <span className="ml-1 text-base leading-none">📊</span>
                            <span className="ml-1 text-[10px] font-medium">summary statistics</span>
                          </span>
                        ) : (
                          <span key={idx} className="badge badge-sm badge-outline">
                            <HighlightedText text={varName} searchTerms={searchTerms} searchMode={searchMode} noHighlight />
                          </span>
                        )
                      )}
                      {matchedVariables.length > 5 && (
                        <span className="badge badge-sm badge-ghost">
                          +{matchedVariables.length - 5} more
                        </span>
                      )}
                    </div>
                  ) : (
                    <span className="text-gray-400">—</span>
                  )}
                </td>
                )}
                <td className="text-right font-semibold text-primary whitespace-nowrap">
                  {matchedSections.length + matchedVariables.length}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="text-xs text-gray-500 mt-1">
        Click any row to open that cohort and search within it
      </div>
      {graphModal && (() => {
        const varData: any = (cohortsData[graphModal.cohortId]?.variables as any)?.[graphModal.varName] || {};
        return (
          <VariableGraphModal
            isOpen={true}
            cohortId={graphModal.cohortId}
            variableName={graphModal.varName}
            variableLabel={varData.var_label}
            omopId={varData.omop_id}
            conceptCode={varData.concept_code}
            onClose={() => setGraphModal(null)}
          />
        );
      })()}
    </div>
  );
});

SearchResultsTable.displayName = 'SearchResultsTable';

// Component to show equivalent variable names based on shared concept_codes
const EquivalentVariableNames = React.memo(({cohortsData, searchTerms, searchMode, searchScope}: {
  cohortsData: Record<string, Cohort>,
  searchTerms: string[],
  searchMode: 'or' | 'and' | 'exact',
  searchScope: 'cohorts' | 'variables' | 'all'
}) => {
  const [expanded, setExpanded] = useState(false);

  const equivalentNames = useMemo(() => {
    if (searchTerms.length === 0) return null;
    // Only relevant when searching variables or all
    if (searchScope === 'cohorts') return null;

    // Step 1: Find variables whose var_name/concept_name matches the query.
    // Track matched var_names by (cohortId, varName) and by their concept_code / omop_id.
    const matchedConceptCodes = new Map<string, Set<string>>(); // concept_code -> set of matched var_names
    const matchedOmopIds = new Map<string, Set<string>>(); // omop_id -> set of matched var_names
    const uncodedByCohort = new Map<string, string[]>(); // cohortId -> list of matched var names with NO concept_code AND NO omop_id

    Object.entries(cohortsData).forEach(([cohortId, cohortData]) => {
      Object.entries(cohortData.variables || {}).forEach(([varName, varData]) => {
        const nameMatches = matchesSearchTerms(varName, searchTerms, 'and') || matchesSearchTerms(varData.concept_name, searchTerms, 'and');
        if (!nameMatches) return;

        const rawCode = varData.concept_code ? varData.concept_code.trim() : '';
        const rawOmop = varData.omop_id ? String(varData.omop_id).trim() : '';

        if (rawCode) {
          const code = rawCode.toUpperCase();
          if (!matchedConceptCodes.has(code)) matchedConceptCodes.set(code, new Set());
          matchedConceptCodes.get(code)!.add(varName);
        }
        if (rawOmop) {
          if (!matchedOmopIds.has(rawOmop)) matchedOmopIds.set(rawOmop, new Set());
          matchedOmopIds.get(rawOmop)!.add(varName);
        }
        if (!rawCode && !rawOmop) {
          if (!uncodedByCohort.has(cohortId)) uncodedByCohort.set(cohortId, []);
          uncodedByCohort.get(cohortId)!.push(varName);
        }
      });
    });

    if (matchedConceptCodes.size === 0 && matchedOmopIds.size === 0 && uncodedByCohort.size === 0) return null;

    // Helper: build cohort entries for a given key, by scanning all cohorts for variables sharing that key.
    // keyType: 'concept_code' matches by varData.concept_code (uppercased/trimmed).
    //          'omop_id' matches by varData.omop_id (trimmed, case-sensitive string compare).
    const buildEntries = (
      keyType: 'concept_code' | 'omop_id',
      key: string,
      matchedVarNames: Set<string>,
    ) => {
      let conceptName: string | null = null;
      const cohortEntries: {cohortId: string; names: string[]; isMatched: boolean}[] = [];

      Object.entries(cohortsData).forEach(([cohortId, cohortData]) => {
        const namesInCohort: string[] = [];
        Object.entries(cohortData.variables || {}).forEach(([varName, varData]) => {
          const matches = keyType === 'concept_code'
            ? (varData.concept_code && varData.concept_code.trim().toUpperCase() === key)
            : (varData.omop_id && String(varData.omop_id).trim() === key);
          if (matches) {
            namesInCohort.push(varName);
            if (!conceptName && varData.concept_name) conceptName = varData.concept_name;
          }
        });
        if (namesInCohort.length > 0) {
          const hasMatchedName = namesInCohort.some(n => matchedVarNames.has(n));
          cohortEntries.push({ cohortId, names: namesInCohort.sort(), isMatched: hasMatchedName });
        }
      });

      // Sort: cohorts with non-matched (equivalent) names first, matched cohorts last
      cohortEntries.sort((a, b) => {
        if (a.isMatched === b.isMatched) return a.cohortId.localeCompare(b.cohortId);
        return a.isMatched ? 1 : -1;
      });

      return { conceptName, cohortEntries };
    };

    // Step 2a: Build concept_code groups
    const conceptGroups: {code: string; conceptName: string | null; namesByCohort: {cohortId: string; names: string[]; isMatched: boolean}[]}[] = [];
    matchedConceptCodes.forEach((matchedVarNames, conceptCode) => {
      const { conceptName, cohortEntries } = buildEntries('concept_code', conceptCode, matchedVarNames);
      if (cohortEntries.length > 0) {
        conceptGroups.push({ code: conceptCode, conceptName, namesByCohort: cohortEntries });
      }
    });
    conceptGroups.sort((a, b) => {
      const countA = a.namesByCohort.reduce((sum, e) => sum + e.names.length, 0);
      const countB = b.namesByCohort.reduce((sum, e) => sum + e.names.length, 0);
      return countB - countA;
    });

    // Step 2b: Build omop_id groups
    const omopGroups: {code: string; conceptName: string | null; namesByCohort: {cohortId: string; names: string[]; isMatched: boolean}[]}[] = [];
    matchedOmopIds.forEach((matchedVarNames, omopId) => {
      const { conceptName, cohortEntries } = buildEntries('omop_id', omopId, matchedVarNames);
      if (cohortEntries.length > 0) {
        omopGroups.push({ code: omopId, conceptName, namesByCohort: cohortEntries });
      }
    });
    omopGroups.sort((a, b) => {
      const countA = a.namesByCohort.reduce((sum, e) => sum + e.names.length, 0);
      const countB = b.namesByCohort.reduce((sum, e) => sum + e.names.length, 0);
      return countB - countA;
    });

    // Build uncoded list sorted by cohort id
    const uncoded = Array.from(uncodedByCohort.entries())
      .map(([cohortId, names]) => ({ cohortId, names: names.slice().sort() }))
      .sort((a, b) => a.cohortId.localeCompare(b.cohortId));

    if (conceptGroups.length === 0 && omopGroups.length === 0 && uncoded.length === 0) return null;
    return { conceptGroups, omopGroups, uncoded };
  }, [cohortsData, searchTerms, searchMode, searchScope]);

  if (!equivalentNames) return null;

  const { conceptGroups, omopGroups, uncoded } = equivalentNames;

  return (
    <div className="mt-2">
      <button
        onClick={() => setExpanded(!expanded)}
        className="btn btn-sm btn-outline btn-info"
      >
        {expanded ? '▾ Hide' : '▸ Show'} equivalent variable names
      </button>
      {expanded && (
        <div className="mt-2 space-y-4">
          {conceptGroups.length > 0 && (
            <div className="space-y-2">
              <div className="text-sm font-semibold text-gray-600 dark:text-gray-400 uppercase tracking-wide">
                Grouped by standard code
              </div>
              {conceptGroups.map(({code, conceptName, namesByCohort}) => (
                <div key={`cc-${code}`} className="p-2 bg-base-100 rounded-lg border border-base-300 text-base">
                  <div className="font-semibold text-gray-700 dark:text-gray-300 mb-1">
                    Standard code: <span className="text-primary">{code}</span>
                    {conceptName && <span className="ml-1 text-gray-500">({conceptName})</span>}
                  </div>
                  <div className="space-y-1">
                    {namesByCohort.map(({cohortId, names}) => (
                      <div key={cohortId}>
                        <span className="font-medium">{cohortId}:</span>{' '}
                        {names.join(', ')}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
          {omopGroups.length > 0 && (
            <div className="space-y-2">
              <div className="text-sm font-semibold text-gray-600 dark:text-gray-400 uppercase tracking-wide">
                Grouped by OMOP ID
              </div>
              {omopGroups.map(({code, conceptName, namesByCohort}) => (
                <div key={`omop-${code}`} className="p-2 bg-sky-50 dark:bg-sky-900/20 rounded-lg border border-sky-200 dark:border-sky-800 text-base">
                  <div className="font-semibold text-sky-800 dark:text-sky-300 mb-1">
                    OMOP ID: <span className="text-primary">{code}</span>
                    {conceptName && <span className="ml-1 text-gray-500">({conceptName})</span>}
                  </div>
                  <div className="space-y-1 text-sky-900 dark:text-sky-200">
                    {namesByCohort.map(({cohortId, names}) => (
                      <div key={cohortId}>
                        <span className="font-medium">{cohortId}:</span>{' '}
                        {names.join(', ')}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
          {uncoded.length > 0 && (
            <div className="p-2 bg-amber-50 dark:bg-amber-900/20 rounded-lg border border-amber-200 dark:border-amber-800 text-base">
              <div className="font-semibold text-amber-700 dark:text-amber-300 mb-1">
                No standard concept code
                <span className="ml-1 text-amber-600 dark:text-amber-400 font-normal italic">
                  (these matched variables have neither a concept_code nor an omop_id assigned)
                </span>
              </div>
              <div className="space-y-1 text-amber-800 dark:text-amber-200">
                {uncoded.map(({cohortId, names}) => (
                  <div key={cohortId}>
                    <span className="font-medium">{cohortId}:</span>{' '}
                    {names.join(', ')}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
});

EquivalentVariableNames.displayName = 'EquivalentVariableNames';

// Helper function to format participants value for display in tags
const formatParticipantsForTag = (value: string | number | null | undefined): string => {
  if (!value) return '';
  
  // Convert to string if it's a number
  const strValue = String(value);
  
  // If it contains spaces, return only the first token
  if (strValue.includes(' ')) {
    return strValue.split(' ')[0];
  }
  
  return strValue;
};

// Per-cohort search results component
const CohortSearchResults = ({ cohortId, cohortData, searchTerms, searchMode }: {
  cohortId: string;
  cohortData: Cohort;
  searchTerms: string[];
  searchMode: 'or' | 'and' | 'exact';
}) => {
  const {cohortsData, updateCohortData, semanticMatchIndex} = useCohorts();
  const [openedModal, setOpenedModal] = useState('');
  const [openedGraphModal, setOpenedGraphModal] = useState<string | null>(null);
  // Semantic matches in other cohorts: same frame, badge and modal as the
  // variable cards of the Variables List tab.
  const matchIndex: SemanticMatchIndex = semanticMatchIndex || EMPTY_SEMANTIC_MATCH_INDEX;
  const [openedMatchesModal, setOpenedMatchesModal] = useState<string | null>(null);
  const handleCloseMatchesModal = useCallback(() => setOpenedMatchesModal(null), []);
  // Names (lowercased) of this cohort's variables that have summary statistics
  // on record: those names render in teal with a clickable stats chip; null
  // while loading (renders plain until known).
  const [statsVars, setStatsVars] = useState<Set<string> | null>(null);
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const res = await fetchEdaOutput(cohortId);
        if (!res.ok) {
          if (alive) setStatsVars(new Set());
          return;
        }
        const data = parseEdaJson(await res.json());
        if (alive) setStatsVars(new Set((data?.variables || []).map(v => v.name.toLowerCase().trim())));
      } catch {
        if (alive) setStatsVars(new Set());
      }
    })();
    return () => {
      alive = false;
    };
  }, [cohortId]);
  const hasStats = (name: string) => !!statsVars?.has(String(name || '').toLowerCase().trim());

  // When concept is selected, insert the triples into the database
  const handleConceptSelect = (varId: any, concept: any, categoryId: any = null) => {
    const updatedCohortData = {...cohortsData[cohortId]};
    const formData = new FormData();
    formData.append('cohort_id', cohortId);
    formData.append('var_id', varId);
    formData.append('predicate', 'icare:mappedId');
    formData.append('value', concept.id);
    formData.append('label', concept.label);
    if (categoryId !== null) {
      formData.append('category_id', categoryId);
      updatedCohortData.variables[varId]['categories'][categoryId]['mapped_id'] = concept.id;
      updatedCohortData.variables[varId]['categories'][categoryId]['mapped_label'] = concept.label;
    } else {
      updatedCohortData.variables[varId]['mapped_id'] = concept.id;
      updatedCohortData.variables[varId]['mapped_label'] = concept.label;
    }
    updateCohortData(cohortId, updatedCohortData);
    fetch(`${apiUrl}/insert-triples`, {
      method: 'POST',
      body: formData,
      credentials: 'include'
    }).then(response => response.json()).then(() => {});
  };

  if (searchTerms.length === 0) return null;

  const metadataFields: { field: string; label: string }[] = [
    { field: 'cohort_id', label: 'Cohort Name' },
    { field: 'institution', label: 'Institution' },
    { field: 'study_type', label: 'Study Type' },
    { field: 'study_design', label: 'Study Design' },
    { field: 'study_objective', label: 'Study Objective' },
    { field: 'morbidity', label: 'Morbidity' },
    { field: 'morbidity_icd10_terms', label: 'Morbidity (ICD-10)' },
    { field: 'study_participants', label: 'Study Participants' },
    { field: 'study_population', label: 'Study Population' },
    { field: 'population_location', label: 'Population Location' },
    { field: 'primary_outcome_spec', label: 'Primary Outcome Specification' },
    { field: 'secondary_outcome_spec', label: 'Secondary Outcome Specification' },
    { field: 'interventions', label: 'Interventions' },
    { field: 'comparator', label: 'Comparator' },
    { field: 'race_ethnicity', label: 'Race/Ethnicity' },
    { field: 'part_of_study', label: 'Part of Study' },
  ];

  const cohortWithId = { ...cohortData, cohort_id: cohortId };

  const matchedMetadata = metadataFields.filter(({ field }) =>
    matchesSearchTerms((cohortWithId as any)[field], searchTerms, searchMode)
  );

  const searchableVarFields = ['var_name', 'var_label', 'concept_name', 'mapped_label', 'omop_domain', 'concept_code', 'omop_id'];
  const searchableCatFields = ['value', 'label', 'mapped_label'];

  const matchedVariables = Object.entries(cohortData.variables || {})
    .filter(([varName, varData]: [string, any]) => {
      const variableWithName = { ...varData, var_name: varName };
      for (const field of searchableVarFields) {
        if (matchesSearchTerms(variableWithName[field], searchTerms, searchMode)) return true;
      }
      if (varData.categories) {
        for (const category of varData.categories) {
          for (const field of searchableCatFields) {
            if (matchesSearchTerms(category[field], searchTerms, searchMode)) return true;
          }
        }
      }
      return false;
    })
    .map(([varName, varData]: [string, any]) => ({ ...varData, var_name: varName }));

  const hasResults = matchedMetadata.length > 0 || matchedVariables.length > 0;

  if (!hasResults) {
    return (
      <div className="p-4 text-center text-gray-500">
        No matches found in this cohort for &quot;{searchTerms.join(' ')}&quot;.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="p-2 bg-base-200 rounded-lg text-sm">
        <span className="text-gray-600 dark:text-gray-400">🔍 </span>
        Found <strong className="text-primary">{matchedMetadata.length}</strong> metadata section{matchedMetadata.length !== 1 ? 's' : ''} and{' '}
        <strong className="text-primary">{matchedVariables.length}</strong> variable{matchedVariables.length !== 1 ? 's' : ''}
        {statsVars && matchedVariables.some((v: any) => hasStats(v.var_name)) && (
          <span className="ml-2 text-xs text-teal-700 dark:text-teal-400">
            · <span className="font-semibold">teal</span> variable names have summary statistics — click the name or 📊 to view
          </span>
        )}
      </div>

      {matchedMetadata.length > 0 && (
        <div className="space-y-2">
          <h3 className="font-bold text-lg">Matching Metadata</h3>
          {matchedMetadata.map(({ field, label }) => (
            <div key={field} className="p-3 bg-base-200 rounded-lg">
              <h4 className="font-semibold mb-1">{label}:</h4>
              <p>
                <HighlightedText text={String((cohortWithId as any)[field] || '')} searchTerms={searchTerms} searchMode={searchMode} />
              </p>
            </div>
          ))}
        </div>
      )}

      {matchedVariables.length > 0 && (
        <div className="space-y-2">
          <h3 className="font-bold text-lg">Matching Variables</h3>
          {matchedVariables.map((variable: any) => {
            const shared = matchIndex.byVariable.get(semanticMatchKey(cohortId, variable.var_name));
            return (
            <div
              key={variable.var_name}
              className={`card card-compact card-bordered bg-base-100 shadow-xl ${shared ? matchedFrameClass(shared.cohortIds.length) : ''}`}
            >
              <div className="card-body">
                <div className="flex justify-between">
                  <div className="flex flex-wrap items-center space-x-3">
                    <h2
                      className={`font-bold text-lg ${
                        hasStats(variable.var_name)
                          ? 'text-teal-700 dark:text-teal-400 cursor-pointer hover:underline decoration-dotted underline-offset-4'
                          : ''
                      }`}
                      title={hasStats(variable.var_name) ? 'Summary statistics available — click to view' : undefined}
                      onClick={hasStats(variable.var_name) ? () => setOpenedGraphModal(variable.var_name) : undefined}
                    >
                      <HighlightedText text={variable.var_name} searchTerms={searchTerms} searchMode={searchMode} />
                    </h2>
                    <span className="badge badge-ghost">{variable.var_type}</span>
                    {variable.units && <span className="badge badge-ghost">{variable.units}</span>}
                    {variable.categories.length > 0 && (
                      <span className="badge badge-ghost">🏷️ {variable.categories.length} categories</span>
                    )}
                    {variable.omop_domain && <span className="badge badge-default">{variable.omop_domain}</span>}
                    {variable.formula && <span className="badge badge-outline">🧪 {variable.formula}</span>}
                    {variable.concept_code && <span className="badge" style={{ backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' }}>{variable.concept_code}</span>}
                    {variable.omop_id && <span className="badge" style={{ backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' }}>OMOP ID: {variable.omop_id}</span>}
                    <AutocompleteConcept
                      query={variable.var_label}
                      value={variable.mapped_id || ''}
                      domain={variable.omop_domain}
                      index={`${cohortId}_${variable.var_name}_search`}
                      tooltip={variable.mapped_label || variable.mapped_id || ''}
                      onSelect={(concept: any) => handleConceptSelect(variable.var_name, concept)}
                      canEdit={cohortsData[cohortId]?.can_edit}
                    />
                    <button
                      className="btn-sm hover:bg-base-300 rounded-lg"
                      onClick={() => {
                        setOpenedModal(variable.var_name);
                        setTimeout(() => {
                          (document.getElementById(`source_modal_search_${cohortId}_${variable.var_name}`) as HTMLDialogElement)?.showModal();
                        }, 0);
                      }}
                    >
                      <InfoIcon />
                    </button>
                    {hasStats(variable.var_name) && (
                      <button
                        className="btn-sm rounded-lg bg-teal-50 border border-teal-200 hover:bg-teal-100 dark:bg-teal-900/30 dark:border-teal-700 inline-flex items-center gap-1.5 px-2"
                        title="Summary statistics available — click to view"
                        onClick={() => {
                          setOpenedGraphModal(variable.var_name);
                        }}
                      >
                        <span className="text-xl leading-none">📊</span>
                        <span className="text-xs font-medium text-teal-800 dark:text-teal-300">summary statistics</span>
                      </button>
                    )}
                  </div>
                </div>
                <p>
                  <HighlightedText text={variable.var_label || ''} searchTerms={searchTerms} searchMode={searchMode} />
                </p>
                {(variable.concept_name || variable.mapped_label || variable.visit_concept_name || variable.unit_concept_name) && (
                  <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm text-gray-600 dark:text-gray-400 mt-1">
                    {variable.concept_name && (
                      <span className="flex-shrink-0">
                        <span className="font-semibold">Concept:</span>{' '}
                        <HighlightedText text={variable.concept_name} searchTerms={searchTerms} searchMode={searchMode} />
                      </span>
                    )}
                    {variable.mapped_label && (
                      <span className="flex-shrink-0">
                        <span className="font-semibold">Mapped:</span>{' '}
                        <HighlightedText text={variable.mapped_label} searchTerms={searchTerms} searchMode={searchMode} />
                      </span>
                    )}
                    {variable.visit_concept_name && (
                      <span className="flex-shrink-0">
                        <span className="font-semibold">Visit:</span>{' '}
                        {variable.visit_concept_name}
                      </span>
                    )}
                    {variable.unit_concept_name && (
                      <span className="flex-shrink-0">
                        <span className="font-semibold">Unit:</span>{' '}
                        {variable.unit_concept_name}
                      </span>
                    )}
                  </div>
                )}
                {variable.categories.length > 0 && (
                  <div className="mt-2 space-y-1">
                    {variable.categories.map((cat: any, idx: number) => {
                      const catMatches = searchableCatFields.some(f => matchesSearchTerms(cat[f], searchTerms, searchMode));
                      return (
                        <div key={idx} className={`text-sm text-gray-600 dark:text-gray-400 ${catMatches ? '' : 'opacity-60'}`}>
                          <span className="badge badge-sm badge-ghost mr-2">
                            <HighlightedText text={cat.value || ''} searchTerms={searchTerms} searchMode={searchMode} />
                          </span>
                          <HighlightedText text={cat.label || ''} searchTerms={searchTerms} searchMode={searchMode} />
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Semantic matches in other cohorts: the badge that opens the list */}
                {shared && <SemanticMatchesBadge shared={shared} onClick={() => setOpenedMatchesModal(variable.var_name)} />}

                {/* Source info modal */}
                {openedModal === variable.var_name && (
                  <dialog id={`source_modal_search_${cohortId}_${variable.var_name}`} className="modal">
                    <div className="modal-box space-y-2 max-w-none w-fit">
                      <div className="flex justify-between items-start items-center">
                        <div>
                          <h5 className="font-bold text-lg">{variable.var_name}</h5>
                        </div>
                        <div className="ml-8">
                          <AutocompleteConcept
                            query={variable.var_label}
                            value={variable.mapped_id || ''}
                            domain={variable.omop_domain}
                            index={`${cohortId}_${variable.var_name}_search_inside`}
                            tooltip={variable.mapped_label || variable.mapped_id || ''}
                            onSelect={(concept: any) => handleConceptSelect(variable.var_name, concept)}
                            canEdit={cohortsData[cohortId]?.can_edit}
                          />
                        </div>
                      </div>
                      <p className="py-2 lg:mr-32">{variable.var_label}</p>
                      <p>
                        Type: {variable.categorical ? 'Categorical ' : ''}
                        {variable.var_type}
                      </p>
                      {variable.units && (
                        <p>
                          Unit: <span className="badge badge-ghost mx-2">{variable.units}</span>
                        </p>
                      )}
                      {(variable.min || variable.max) && (
                        <p>
                          Min: {variable.min} {variable.units} | Max: {variable.max} {variable.units}
                        </p>
                      )}
                      {variable.categories.length > 0 && (
                        <table className="table w-full">
                          <thead>
                            <tr>
                              <th>Category value</th>
                              <th>Meaning</th>
                              <th>Map to concept</th>
                            </tr>
                          </thead>
                          <tbody>
                            {variable.categories.map((option: any, index: number) => (
                              <tr key={index}>
                                <td>
                                  <HighlightedText text={option.value || ''} searchTerms={searchTerms} searchMode={searchMode} />
                                </td>
                                <td>
                                  <HighlightedText text={option.label || ''} searchTerms={searchTerms} searchMode={searchMode} />
                                </td>
                                <td>
                                  <AutocompleteConcept
                                    query={option.label}
                                    index={`${cohortId}_${variable.var_name}_search_category_${index}`}
                                    value={option.mapped_id || option.concept_id}
                                    tooltip={option.mapped_label || option.mapped_id || option.concept_id}
                                    onSelect={concept => handleConceptSelect(variable.var_name, concept, index)}
                                    canEdit={cohortsData[cohortId]?.can_edit}
                                  />
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )}
                      {variable.formula && (
                        <p>
                          Formula: <code className="p-1 bg-base-300 rounded-md">{variable.formula}</code>
                        </p>
                      )}
                      {variable.definition && <p>Definition: {variable.definition}</p>}
                      {variable.visit_concept_name && <p>Visit concept name: {variable.visit_concept_name}</p>}
                      {variable.additional_context && <p>Additional context: {variable.additional_context}</p>}
                      {variable.unit_concept_name && <p>Unit concept name: {variable.unit_concept_name}</p>}
                      {variable.visits && <p>Visit: {variable.visits}</p>}
                      {variable.frequency && <p>Frequency: {variable.frequency}</p>}
                      {variable.duration && <p>Duration: {variable.duration}</p>}
                      {variable.omop_domain && (
                        <p>
                          OMOP Domain: <span className="badge badge-ghost">{variable.omop_domain}</span>
                        </p>
                      )}
                    </div>
                    <form method="dialog" className="modal-backdrop">
                      <button>close</button>
                    </form>
                  </dialog>
                )}
              </div>
            </div>
            );
          })}
        </div>
      )}

      {/* Semantic matches modal — rendered outside the card loop */}
      {openedMatchesModal && (() => {
        const variable = matchedVariables.find((v: any) => v.var_name === openedMatchesModal);
        const shared = variable ? matchIndex.byVariable.get(semanticMatchKey(cohortId, variable.var_name)) : undefined;
        if (!variable || !shared) return null;
        return <SemanticMatchesModal cohortId={cohortId} variable={variable} semanticMatches={shared} onClose={handleCloseMatchesModal} />;
      })()}

      {/* Graph modal — rendered outside the card loop */}
      {openedGraphModal && (() => {
        const variable = matchedVariables.find((v: any) => v.var_name === openedGraphModal);
        if (!variable) return null;
        return (
          <VariableGraphModal
            isOpen={true}
            cohortId={cohortId}
            variableName={variable.var_name}
            variableLabel={variable.var_label}
            omopId={variable.omop_id}
            conceptCode={variable.concept_code}
            onClose={() => setOpenedGraphModal(null)}
          />
        );
      })()}
    </div>
  );
};

export default function CohortsList() {
  const router = useRouter();
  const {cohortsData, userEmail, loadingMetrics, isLoading, fetchCohortsData, dataCleanRoom, setDataCleanRoom} = useCohorts();
  const [searchQuery, setSearchQuery] = useState('');
  
  // Check if we should use SPARQL mode based on query parameter
  const useSparqlMode = router.query.mode === 'sparql';
  const [selectedStudyTypes, setSelectedStudyTypes] = useState(new Set());
  const [selectedInstitutes, setSelectedInstitutes] = useState(new Set());
  // ICD-10 morbidity terms ticked in the sidebar: a study passes when it has any of them.
  const [selectedIcd10Terms, setSelectedIcd10Terms] = useState(new Set());
  // State to track which cohorts are expanded
  const [expandedCohorts, setExpandedCohorts] = useState<{[key: string]: boolean}>({});
  // State for per-cohort search queries
  const [cohortSearchQueries, setCohortSearchQueries] = useState<{[key: string]: string}>({});
  // State to track which cohorts have collapsed metadata
  const [collapsedMetadata, setCollapsedMetadata] = useState<{[key: string]: boolean}>({});
  // State to track active sub-tab for each cohort ('metadata' | 'graphs' | 'list' | 'eda')
  // 'search' = the per-cohort search results ("Search Matches"), available
  // while that cohort's search box holds a query.
  const [activeSubTab, setActiveSubTab] = useState<{[key: string]: 'metadata' | 'graphs' | 'list' | 'eda' | 'search' | 'quality'}>({});
  // Cohorts whose data quality tab this user may open: shared by an admin on the
  // Data Quality Dashboard, and the user is a platform admin or one of the
  // cohort's owners. The backend decides; nobody else gets the button.
  const [qualityCohorts, setQualityCohorts] = useState<Set<string>>(new Set());
  useEffect(() => {
    fetch(`${apiUrl}/api/cohort-data-quality/access`, {credentials: 'include'})
      .then(r => (r.ok ? r.json() : {cohorts: []}))
      .then(d => setQualityCohorts(new Set(d.cohorts || [])))
      .catch(() => setQualityCohorts(new Set()));
  }, []);
  // State to track which cohorts have EDA data available
  const [edaAvailability, setEdaAvailability] = useState<{[key: string]: boolean}>({});
  // cohortId -> variables (lowercased) with summary statistics: marks matched
  // variables in the cross-cohort search results table with a 📊 chip. One
  // small names-only fetch for the whole page.
  const [statsVarsByCohort, setStatsVarsByCohort] = useState<Record<string, Set<string>>>({});
  useEffect(() => {
    let alive = true;
    fetch('/api/eda-variable-names')
      .then(res => (res.ok ? res.json() : {}))
      .then((data: Record<string, string[]>) => {
        if (!alive) return;
        const sets: Record<string, Set<string>> = {};
        Object.entries(data || {}).forEach(([cid, names]) => {
          sets[cid] = new Set((names || []).map(n => String(n).toLowerCase().trim()));
        });
        setStatsVarsByCohort(sets);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);
  // State to track shimmer effect for each cohort
  const [shimmerActive, setShimmerActive] = useState<{[key: string]: boolean}>({});
  // Search configuration states
  const [searchScope, setSearchScope] = useState<'cohorts' | 'variables' | 'all'>('all');
  const [searchMode, setSearchMode] = useState<'or' | 'and' | 'exact'>('and');
  
  // Shared filter state for each cohort (synced between charts and sidebar)
  const [cohortFilters, setCohortFilters] = useState<{[cohortId: string]: {
    selectedOMOPDomains: Set<string>;
    selectedDataTypes: Set<string>;
    selectedCategoryTypes: Set<string>;
    selectedVisitTypes: Set<string>;
  }}>({});
  // State to track showOnlyOutcomes per cohort
  const [showOnlyOutcomes, setShowOnlyOutcomes] = useState<{[cohortId: string]: boolean}>({});
  // State to track variable counts per cohort
  const [variableCounts, setVariableCounts] = useState<{[cohortId: string]: {filtered: number, total: number}}>({});
  // selectedMorbidities state removed

  // Debounced search for better performance
  const [searchInput, setSearchInput] = useState('');
  // State to show back-to-top button when scrolled past search box
  const [showBackToTop, setShowBackToTop] = useState(false);

  // Scroll listener — show back-to-top when user scrolls past the search box
  useEffect(() => {
    const handleScroll = () => {
      const searchBox = document.getElementById('search-box');
      if (searchBox) {
        const rect = searchBox.getBoundingClientRect();
        setShowBackToTop(rect.bottom < 0);
      }
    };
    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  // Debounce the search query update
  useEffect(() => {
    const timeoutId = setTimeout(() => {
      setSearchQuery(searchInput);
    }, 300); // 300ms debounce
    
    return () => clearTimeout(timeoutId);
  }, [searchInput]);
  
  const handleSearchChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    setSearchInput(event.target.value);
  };

  // Helper function to get filters for a cohort (initialize if doesn't exist)
  const getFiltersForCohort = (cohortId: string) => {
    if (!cohortFilters[cohortId]) {
      return {
        selectedOMOPDomains: new Set<string>(),
        selectedDataTypes: new Set<string>(),
        selectedCategoryTypes: new Set<string>(),
        selectedVisitTypes: new Set<string>(),
      };
    }
    return cohortFilters[cohortId];
  };

  // Helper function to toggle showOnlyOutcomes for a cohort
  const toggleShowOnlyOutcomes = useCallback((cohortId: string) => {
    setShowOnlyOutcomes(prev => ({
      ...prev,
      [cohortId]: !prev[cohortId]
    }));
  }, []);

  // Helper function to update variable counts for a cohort
  const updateVariableCounts = useCallback((cohortId: string, filtered: number, total: number) => {
    setVariableCounts(prev => {
      // Only update if values actually changed
      if (prev[cohortId]?.filtered === filtered && prev[cohortId]?.total === total) {
        return prev;
      }
      return {
        ...prev,
        [cohortId]: { filtered, total }
      };
    });
  }, []);

  // Helper function to update filters for a specific cohort
  const updateCohortFilters = (cohortId: string, filterType: 'selectedOMOPDomains' | 'selectedDataTypes' | 'selectedCategoryTypes' | 'selectedVisitTypes', value: Set<string>) => {
    setCohortFilters(prev => ({
      ...prev,
      [cohortId]: {
        ...getFiltersForCohort(cohortId),
        [filterType]: value
      }
    }));
  };

  // Helper function to reset all filters for a cohort
  const resetCohortFilters = (cohortId: string) => {
    setCohortFilters(prev => ({
      ...prev,
      [cohortId]: {
        selectedOMOPDomains: new Set<string>(),
        selectedDataTypes: new Set<string>(),
        selectedCategoryTypes: new Set<string>(),
        selectedVisitTypes: new Set<string>(),
      }
    }));
    // Also reset showOnlyOutcomes for this cohort
    setShowOnlyOutcomes(prev => ({
      ...prev,
      [cohortId]: false
    }));
  };

  // Helper functions to handle chart clicks (toggle values in Sets)
  const handleDomainClick = (cohortId: string, domain: string | null) => {
    const currentFilters = getFiltersForCohort(cohortId);
    const newDomains = new Set(currentFilters.selectedOMOPDomains);
    
    if (domain) {
      if (newDomains.has(domain)) {
        newDomains.delete(domain);
      } else {
        newDomains.add(domain);
      }
    }
    
    updateCohortFilters(cohortId, 'selectedOMOPDomains', newDomains);
  };

  const handleTypeClick = (cohortId: string, type: string | null) => {
    const currentFilters = getFiltersForCohort(cohortId);
    const newTypes = new Set(currentFilters.selectedDataTypes);
    
    if (type) {
      if (newTypes.has(type)) {
        newTypes.delete(type);
      } else {
        newTypes.add(type);
      }
    }
    
    updateCohortFilters(cohortId, 'selectedDataTypes', newTypes);
  };

  const handleCategoryClick = (cohortId: string, category: string | null) => {
    const currentFilters = getFiltersForCohort(cohortId);
    const newCategories = new Set(currentFilters.selectedCategoryTypes);
    
    if (category) {
      if (newCategories.has(category)) {
        newCategories.delete(category);
      } else {
        newCategories.add(category);
      }
    }
    
    updateCohortFilters(cohortId, 'selectedCategoryTypes', newCategories);
  };

  const handleVisitTypeClick = (cohortId: string, visitType: string | null) => {
    const currentFilters = getFiltersForCohort(cohortId);
    const newVisitTypes = new Set(currentFilters.selectedVisitTypes);
    
    if (visitType) {
      if (newVisitTypes.has(visitType)) {
        newVisitTypes.delete(visitType);
      } else {
        newVisitTypes.add(visitType);
      }
    }
    
    updateCohortFilters(cohortId, 'selectedVisitTypes', newVisitTypes);
  };

  // Function to toggle the expanded state for a cohort
  const toggleCohortExpanded = (cohortId: string) => {
    const isCurrentlyExpanded = expandedCohorts[cohortId];
    
    setExpandedCohorts((prev: Record<string, boolean>) => ({
      ...prev,
      [cohortId]: !prev[cohortId]
    }));
    
    // When opening a cohort, set default sub-tab to 'metadata' and trigger shimmer
    if (!isCurrentlyExpanded) {
      setActiveSubTab(prev => ({
        ...prev,
        [cohortId]: 'metadata'
      }));

      // While the page is in search mode, every cohort opens on its search
      // results for the current terms (the view shows "no matches" when the
      // cohort has none), not on the traditional view.
      if (searchInput.trim()) {
        setCohortSearchQueries(prev => (prev[cohortId] ? prev : {...prev, [cohortId]: searchInput}));
      }
      
      // Activate shimmer effect
      setShimmerActive(prev => ({
        ...prev,
        [cohortId]: true
      }));
      
      // Deactivate shimmer after 1.5 seconds
      setTimeout(() => {
        setShimmerActive(prev => ({
          ...prev,
          [cohortId]: false
        }));
      }, 1500);
    } else {
      // When closing a cohort, reset its filters
      resetCohortFilters(cohortId);
    }
  };

  // Handle clicking a cohort in the search results table — expand it and activate per-cohort search
  // Deep link: /cohorts?cohort=<id> opens that cohort's section and scrolls to
  // it (used by the cohort-name links inside the front-page announcements).
  // An optional &tab=metadata|graphs|list|eda selects the sub-tab (the
  // semantic matches modal links straight to a cohort's variables list).
  useEffect(() => {
    const target = router.query.cohort;
    if (typeof target !== 'string' || !target) return;
    if (!cohortsData || !(cohortsData as any)[target]) return;
    const tabParam = router.query.tab;
    const tab = (['metadata', 'graphs', 'list', 'eda'] as const).find(t => t === tabParam);
    setExpandedCohorts(prev => ({...prev, [target]: true}));
    setActiveSubTab(prev => ({...prev, [target]: tab || prev[target] || 'metadata'}));
    setShimmerActive(prev => ({...prev, [target]: true}));
    setTimeout(() => setShimmerActive(prev => ({...prev, [target]: false})), 1500);
    setTimeout(() => {
      document.getElementById(`cohort-card-${target}`)?.scrollIntoView({behavior: 'smooth', block: 'start'});
    }, 400);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [router.query.cohort, router.query.tab, cohortsData]);

  const handleSearchResultClick = (cohortId: string) => {
    // Expand the cohort if not already expanded
    if (!expandedCohorts[cohortId]) {
      setExpandedCohorts(prev => ({ ...prev, [cohortId]: true }));
      setShimmerActive(prev => ({ ...prev, [cohortId]: true }));
      setTimeout(() => {
        setShimmerActive(prev => ({ ...prev, [cohortId]: false }));
      }, 1500);
    }
    // Set the per-cohort search query to the same terms as the main search,
    // and show its results
    setCohortSearchQueries(prev => ({
      ...prev,
      [cohortId]: searchInput
    }));
    setActiveSubTab(prev => ({ ...prev, [cohortId]: 'search' }));
    // Scroll to the cohort after a short delay to allow expansion
    setTimeout(() => {
      const el = document.getElementById(`cohort-card-${cohortId}`);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }, 300);
  };

  // Function to toggle metadata collapse for a cohort
  const toggleMetadataCollapsed = (cohortId: string) => {
    setCollapsedMetadata((prev: Record<string, boolean>) => ({
      ...prev,
      [cohortId]: !prev[cohortId]
    }));
  };

  // Check for analysis folder and EDA data availability when cohorts data changes
  useEffect(() => {
    let isMounted = true;
    const abortController = new AbortController();
    
    const checkAvailability = async () => {
      const edaAvail: Record<string, boolean> = {};
      
      // Only proceed if we have cohorts data
      if (!cohortsData || Object.keys(cohortsData).length === 0) return;
      
      // Check each cohort for analysis folder and EDA availability
      for (const cohortId of Object.keys(cohortsData)) {
        if (!isMounted) break;
        
        try {
          const edaRes = await fetchEdaOutput(cohortId, { signal: abortController.signal, method: 'HEAD' }).catch(() => null);
          edaAvail[cohortId] = edaRes ? edaRes.ok : false;
        } catch (error: any) {
          if (error.name === 'AbortError') break;
          edaAvail[cohortId] = false;
        }
      }
      
      if (isMounted) {
        setEdaAvailability(edaAvail);
      }
    };
    
    checkAvailability();
    
    return () => {
      isMounted = false;
      abortController.abort();
    };
  }, [cohortsData]);

  // Parse search query into terms - simple space-separated approach
  const searchTerms = useMemo(() => {
    if (!searchQuery) return [];
    // Simple split on spaces, trim, and filter out empty strings
    return searchQuery
      .split(' ')
      .map(term => term.trim())
      .filter(term => term.length > 0);
  }, [searchQuery]);

  // Filter cohorts based on metadata filters and search
  // - When searchScope='cohorts': filter by cohort metadata only
  // - When searchScope='variables': filter by variable matches only
  // - When searchScope='all': filter by either cohort metadata OR variable matches
  const filteredCohorts = useMemo(() => {
    const searchableCohortFields = [
      'cohort_id', 'institution', 'study_type', 'study_design', 'study_objective', 'morbidity', 'morbidity_icd10_terms',
      'study_participants', 'study_population', 'administrator', 'population_location',
      'primary_outcome_spec', 'secondary_outcome_spec',
      'interventions', 'comparator', 'race_ethnicity', 'part_of_study'
    ];
    const searchableVarFields = ['var_name', 'var_label', 'concept_name', 'mapped_label', 'omop_domain', 'concept_code', 'omop_id'];
    const searchableCatFields = ['value', 'label', 'mapped_label'];
    
    // Helper to check if cohort metadata matches
    const cohortMetadataMatches = (key: string, value: Cohort) => {
      const cohortWithId = { ...value, cohort_id: key };
      return searchableCohortFields.some(field => 
        matchesSearchTerms((cohortWithId as any)[field], searchTerms, searchMode)
      );
    };
    
    // Helper to check if any variable matches
    const variableMatches = (value: Cohort) => {
      return Object.entries(value.variables || {}).some(([varName, varData]: any) => {
        const variableWithName = { ...varData, var_name: varName };
        
        const varMatches = searchableVarFields.some(field => 
          matchesSearchTerms(variableWithName[field], searchTerms, searchMode)
        );
        
        if (varMatches) return true;
        return varData.categories?.some((cat: any) =>
          searchableCatFields.some(field => matchesSearchTerms(cat[field], searchTerms, searchMode))
        );
      });
    };
    
    return Object.entries(cohortsData as Record<string, Cohort>)
      .filter(([key, value]) => {
        // Apply metadata filters (study type, institution)
        // The sidebar filter is labelled "Filter by study design" so it
        // matches against study_design (Excel "Study Design" column), not
        // study_type ("Study Type" column).
        if (selectedStudyTypes.size > 0 && !selectedStudyTypes.has((value as any).study_design)) return false;
        if (selectedInstitutes.size > 0 && !selectedInstitutes.has(value.institution)) return false;
        if (selectedIcd10Terms.size > 0
            && !(value.morbidity_icd10_terms || []).some(term => selectedIcd10Terms.has(term))) return false;
        
        // No search terms - show all cohorts
        if (searchTerms.length === 0) return true;
        
        if (searchScope === 'cohorts') {
          return cohortMetadataMatches(key, value);
        } else if (searchScope === 'variables') {
          return variableMatches(value);
        } else {
          // 'all' scope - match if either cohort metadata OR variables match
          return cohortMetadataMatches(key, value) || variableMatches(value);
        }
      })
      .map(([, cohortData]) => cohortData);
  }, [selectedStudyTypes, selectedInstitutes, selectedIcd10Terms, cohortsData, searchScope, searchTerms, searchMode]);
  // NOTE: Filters work on ALL variables in the cohort, not just the search-matched ones.

  // Function to toggle between cache and SPARQL modes
  const toggleDataSource = () => {
    const newMode = useSparqlMode ? undefined : 'sparql';
    // Trigger loading state by refreshing the page with new mode
    // This will cause CohortsContext to refetch data
    window.location.href = newMode ? `${router.pathname}?mode=${newMode}` : router.pathname;
  };

  return (
    <>

      <main className="flex w-full p-4 bg-base-200 h-full min-h-screen space-x-4">
      <aside className="flex-shrink-0 w-64 flex flex-col">
        <div className="text-center mb-2">
          {filteredCohorts.length == Object.keys(cohortsData).length ? (
            <span className="badge badge-outline">{Object.keys(cohortsData).length} cohorts</span>
          ) : (
            <span className="badge badge-outline">
              {filteredCohorts.length}/{Object.keys(cohortsData).length} cohorts
            </span>
          )}
        </div>
        
        {/* Filter by cohorts type removed */}
        <FilterByMetadata
          label="Filter by study design"
          metadata_id="study_design"
          options={Array.from(new Set(Object.values(cohortsData).map((cohort: any) => cohort.study_design).filter((v: any) => v)))}
          searchResults={filteredCohorts}
          selectedValues={selectedStudyTypes}
          onFiltersChange={(optionsSelected: any) => setSelectedStudyTypes(optionsSelected)}
        />
        {/* ICD-10 morbidity terms of the cohorts spreadsheet; shown once any study has some. */}
        {(() => {
          const terms = Array.from(new Set(
            Object.values(cohortsData).flatMap((cohort: any) => cohort.morbidity_icd10_terms || [])
          )).sort((a: any, b: any) => String(a).localeCompare(String(b)));
          return terms.length > 0 ? (
            <FilterByMetadata
              label="Filter by morbidity (ICD-10)"
              metadata_id="morbidity_icd10_terms"
              options={terms}
              searchResults={filteredCohorts}
              selectedValues={selectedIcd10Terms}
              onFiltersChange={(optionsSelected: any) => setSelectedIcd10Terms(optionsSelected)}
            />
          ) : null;
        })()}
        <FilterByMetadata
          label="Filter by providers"
          metadata_id="institution"
          options={Array.from(new Set(Object.values(cohortsData).map((cohort: any) => cohort.institution)))}
          searchResults={filteredCohorts}
          selectedValues={selectedInstitutes}
          onFiltersChange={(optionsSelected: any) => setSelectedInstitutes(optionsSelected)}
        />
        {/* TODO: add by ongoing? */}
        
        {/* Data source indicator and toggle - hidden for now */}
        <div className="mt-6 pt-4 border-t border-base-300 hidden">
          <div className="text-sm font-medium mb-3 text-center">Data Source</div>
          <div className="flex flex-col items-center gap-3">
            <span className={`badge badge-sm ${useSparqlMode ? 'badge-warning' : 'badge-success'}`}>
              {useSparqlMode ? 'SPARQL (Up-to-date)' : 'Cache'}
            </span>
            
            {/* Loading metrics display */}
            {isLoading ? (
              <div className="text-sm text-gray-600 flex items-center gap-2">
                <span className="loading loading-spinner loading-sm"></span>
                Loading...
              </div>
            ) : loadingMetrics.loadTime !== null ? (
              <div className="text-xs text-gray-600 text-center space-y-1">
                <div className="font-medium">
                  Loaded in {Math.ceil(loadingMetrics.loadTime / 1000)}s
                </div>
                <div>
                  {loadingMetrics.cohortCount} cohorts • {loadingMetrics.variableCount} variables
                </div>
                {useSparqlMode ? (
                  loadingMetrics.sparqlRows && (
                    <div>
                      {loadingMetrics.sparqlRows.toLocaleString()} SPARQL rows
                    </div>
                  )
                ) : (
                  <div>
                    {(loadingMetrics.cohortCount + loadingMetrics.variableCount + loadingMetrics.categoryCount).toLocaleString()} cache objects
                  </div>
                )}
              </div>
            ) : null}
            
            {/* Buttons row */}
            <div className="flex gap-2 justify-center">
              <button 
                onClick={toggleDataSource}
                className="btn btn-xs btn-outline btn-neutral"
                disabled={isLoading}
              >
                Switch to {useSparqlMode ? 'Cache' : 'SPARQL'}
              </button>
            </div>
          </div>
        </div>

        {/* Feedback Form Button */}
        <div className="mt-10">
          <a
            href="https://docs.google.com/forms/d/e/1FAIpQLSd7EmQJgfNJJej8cuKN_eOv5ROYcjVVE-aM_sruNW6P0wySOQ/viewform?hl=en%2Fedit&hl=en"
            target="_blank"
            rel="noopener noreferrer"
            className="btn h-auto min-h-0 py-3 px-2 w-full whitespace-normal"
            style={{ backgroundColor: '#dbeafe', color: '#1e3a8a', borderColor: '#bfdbfe' }}
          >
            <span className="flex flex-col items-center text-center">
              <span className="text-sm font-medium">Feedback Form</span>
              <span className="text-xs opacity-70">(links to a Google form)</span>
            </span>
          </a>
        </div>
      </aside>

      <div className="w-full">
        <div id="search-box" className="mb-8 p-4 border border-base-300 rounded-lg bg-base-100 w-fit">
          <input
            type="text"
            placeholder={searchScope === 'all' ? "Search cohorts and variables..." : searchScope === 'cohorts' ? "Search cohort metadata..." : "Search variable information..."}
            className="input input-bordered w-full max-w-2xl"
            value={searchInput}
            onChange={handleSearchChange}
          />
          
          {/* Search Configuration Toggles */}
          <div className="flex flex-wrap gap-4 mt-3">
            {/* Search Scope Toggle */}
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-wide">Search in:</span>
              <div className="join">
                <button
                  className={`btn btn-sm join-item ${searchScope === 'cohorts' ? '' : 'btn-ghost'}`}
                  style={searchScope === 'cohorts' ? { backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' } : {}}
                  onClick={() => setSearchScope('cohorts')}
                  title="Search only in cohort metadata (name, institution, study objective, etc.)"
                >
                  {searchScope === 'cohorts' && '●'} Cohorts Metadata
                </button>
                <button
                  className={`btn btn-sm join-item ${searchScope === 'variables' ? '' : 'btn-ghost'}`}
                  style={searchScope === 'variables' ? { backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' } : {}}
                  onClick={() => setSearchScope('variables')}
                  title="Search only in variable information (name, label, OMOP domain, etc.)"
                >
                  {searchScope === 'variables' && '●'} Variables Information
                </button>
                <button
                  className={`btn btn-sm join-item ${searchScope === 'all' ? '' : 'btn-ghost'}`}
                  style={searchScope === 'all' ? { backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' } : {}}
                  onClick={() => setSearchScope('all')}
                  title="Search in both cohort metadata and variable information"
                >
                  {searchScope === 'all' && '●'} All
                </button>
              </div>
            </div>
            
            {/* Search Mode Toggle */}
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-wide">Mode:</span>
              <div className="join">
                <button
                  className={`btn btn-sm join-item ${searchMode === 'or' ? '' : 'btn-ghost'}`}
                  style={searchMode === 'or' ? { backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' } : {}}
                  onClick={() => setSearchMode('or')}
                  title="Search for any of the words (relaxed search)"
                >
                  {searchMode === 'or' && '●'} OR Search
                </button>
                <button
                  className={`btn btn-sm join-item ${searchMode === 'and' ? '' : 'btn-ghost'}`}
                  style={searchMode === 'and' ? { backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' } : {}}
                  onClick={() => setSearchMode('and')}
                  title="Search for all of the words (must contain all terms)"
                >
                  {searchMode === 'and' && '●'} AND Search
                </button>
                <button
                  className={`btn btn-sm join-item ${searchMode === 'exact' ? '' : 'btn-ghost'}`}
                  style={searchMode === 'exact' ? { backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' } : {}}
                  onClick={() => setSearchMode('exact')}
                  title="Search for the exact phrase"
                >
                  {searchMode === 'exact' && '●'} Exact Phrase
                </button>
              </div>
            </div>
          </div>
          
          {/* Search Results Display */}
          {searchInput.trim() && (
            <div className="mt-2 p-2 bg-base-200 rounded-lg text-base relative">
              <div className="flex items-start gap-3">
                <span className="text-gray-600 dark:text-gray-400 mt-0.5">🔍</span>
                <div className="flex-1 min-w-0">
                  <SearchResultsTable
                    cohortsData={cohortsData as Record<string, Cohort>}
                    searchTerms={searchTerms}
                    searchMode={searchMode}
                    searchScope={searchScope}
                    onCohortClick={handleSearchResultClick}
                    statsVarsByCohort={statsVarsByCohort}
                  />
                  <EquivalentVariableNames
                    cohortsData={cohortsData as Record<string, Cohort>}
                    searchTerms={searchTerms}
                    searchMode={searchMode}
                    searchScope={searchScope}
                  />
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Fixed clear search button — always visible */}
        {searchInput.trim() && (
          <button
            onClick={() => {
              setSearchInput('');
              setSearchQuery('');
              setExpandedCohorts({});
              setActiveSubTab({});
              setCohortSearchQueries({});
            }}
            className="fixed bottom-6 right-6 z-[9999] btn btn-error btn-lg shadow-lg text-base"
            title="Clear search and collapse all cohorts"
          >
            ✕ Clear Search
          </button>
        )}

        {/* Fixed back-to-top button — appears when scrolled past search box */}
        {showBackToTop && (
          <button
            onClick={() => {
              setExpandedCohorts({});
              setActiveSubTab({});
              setCohortSearchQueries({});
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }}
            className={`fixed right-6 z-[9999] btn btn-sm btn-outline btn-neutral shadow-lg ${searchInput.trim() ? 'bottom-20' : 'bottom-6'}`}
            title="Back to top and collapse all cohorts"
          >
            ↑ Back to Top
          </button>
        )}

        <div className="space-y-2">
          {userEmail !== null && Object.keys(cohortsData).length === 0 && (
            <div className="flex flex-col items-center opacity-70 text-slate-500 mt-[20%]">
              <span className="loading loading-spinner loading-lg mb-4"></span>
              <p>Loading cohorts...</p>
            </div>
          )}
          {userEmail === null && (
            <LoginPrompt />
          )}
          {filteredCohorts.map((cohortData: Cohort) => (
            <div
              key={cohortData.cohort_id}
              id={`cohort-card-${cohortData.cohort_id}`}
              className={`collapse card card-compact bg-base-100 shadow-xl ${!(Object.keys(cohortData.variables).length > 0) ? 'opacity-50' : ''}`}
            >
              <input 
                type="checkbox" 
                checked={expandedCohorts[cohortData.cohort_id] || false}
                onChange={() => toggleCohortExpanded(cohortData.cohort_id)}
                className="collapse-checkbox"
              />
              <div 
                className="collapse-title"
                onClick={() => toggleCohortExpanded(cohortData.cohort_id)}
              >
                <div className="flex flex-wrap items-center gap-2">
                  <HighlightedText text={cohortData.cohort_id} searchTerms={searchTerms} searchMode={searchMode} />
                  <span className="badge badge-outline mx-2">{cohortData.institution}</span>
                  {cohortData.study_type && <span className="badge badge-ghost mx-1">{cohortData.study_type}</span>}
                  {cohortData.study_design && cohortData.study_design !== cohortData.study_type && <span className="badge badge-ghost mx-1">{cohortData.study_design}</span>}
                  {/*
                    Participants badge. The "Number of Participants" column
                    sometimes holds a full sentence (e.g. "1234 patients with
                    type 2 diabetes"); for the compact badge we only want the
                    leading token, which in practice is the count. Placed
                    immediately before the gender/age mini-graphs so the
                    three demographic summaries sit together on the left.
                    Icon is react-feather's Users (3 silhouettes) instead of
                    an emoji to avoid font-dependent rendering -- the 👪
                    glyph fell back to a missing-char box on some systems.
                  */}
                  {cohortData.study_participants && cohortData.study_participants.trim() !== '' && cohortData.study_participants.trim() !== '0' && (
                    <span className="badge badge-ghost mx-1 inline-flex items-center gap-1">
                      <Users size={12} strokeWidth={2.25} />
                      {cohortData.study_participants.trim().split(/\s+/)[0]}
                    </span>
                  )}
                  {/* Sex distribution moved to More Details section */}
                  {cohortData.study_duration && (
                    <span className="badge badge-default mx-1">⏱️ {cohortData.study_duration}</span>
                  )}
                  {/* Completed/Ongoing tags removed; status still available in More Details */}
                  {/*
                    Gender + age demographic glyphs grouped into one hover
                    region. The combined tooltip shows whichever of the two
                    fields are available (parsed gender percentages and the
                    raw "age group inclusion criterion" spreadsheet string),
                    so users get both demographic summaries at once without
                    having to aim precisely at one glyph or the other.
                  */}
                  {(() => {
                    const genderKnown = cohortData.male_percentage !== null && cohortData.female_percentage !== null;
                    const ageRaw = (cohortData as any).age_group_inclusion as string | undefined;
                    const ageKnown = !!ageRaw && ageRaw.trim() !== '' && ageRaw.trim().toLowerCase() !== 'not applicable';
                    if (!genderKnown && !ageKnown && (!cohortData.age_distribution || Object.keys(cohortData.age_distribution).length === 0)) {
                      return null;
                    }
                    const tooltipLines: string[] = [];
                    if (genderKnown) {
                      tooltipLines.push(`Gender: Male ${cohortData.male_percentage}%, Female ${cohortData.female_percentage}%`);
                    } else {
                      tooltipLines.push('Gender: not reported');
                    }
                    if (ageKnown) {
                      tooltipLines.push(`Age range: ${(ageRaw as string).trim()}`);
                    } else {
                      tooltipLines.push('Age range: not reported');
                    }
                    return (
                      // `relative z-10` lifts this wrapper above the
                      // absolutely-positioned DaisyUI `collapse-checkbox`
                      // (sibling of collapse-title). Without it the checkbox
                      // is the topmost hover target and swallows the title
                      // tooltip; raising the wrapper restores hover while
                      // clicks still bubble up to collapse-title's onClick
                      // so expand/collapse continues to work.
                      <div className="inline-flex items-center gap-1 relative z-10" title={tooltipLines.join('\n')}>
                        <GenderPieChart
                          malePercentage={cohortData.male_percentage}
                          femalePercentage={cohortData.female_percentage}
                          size={24}
                        />
                        <AgeRangeWhisker ageRangeRaw={ageRaw} />
                        <AgeDistributionBar
                          ageDistribution={cohortData.age_distribution}
                        />
                      </div>
                    );
                  })()}
                  {/* EDA output version marker (derived on the backend from the DCR output folder).
                      Same badge style for v1 and v2; only the version in the wording changes. */}
                  {cohortData.eda_version && (
                    <span className="badge mx-1" style={{ backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' }}>
                      {cohortData.eda_version === 'v1' ? 'variable profiling v1' : `variable profiling & analyses ${cohortData.eda_version}`}
                    </span>
                  )}
                  {/* The cohort has a shuffled sample on file (its date is in the cache). */}
                  {cohortData.shuffled_sample_generated_at && (
                    <span className="badge mx-1" style={{ backgroundColor: '#dbeafe', color: '#1e3a8a', border: '1px solid #bfdbfe' }}
                          title={`Generated ${formatFileDate(cohortData.shuffled_sample_generated_at, '')}`}>
                      shuffled sample available
                    </span>
                  )}
                  {/* ICD-10 morbidity terms, one tag each; the code shows on hover. */}
                  {(cohortData.morbidity_icd10_terms || []).map((term, i) => {
                    const codes = cohortData.morbidity_icd10_codes || [];
                    const paired = codes.length === (cohortData.morbidity_icd10_terms || []).length;
                    return (
                      <span key={`icd10-${i}`} className="badge mx-1"
                            style={{ backgroundColor: '#fef3c7', color: '#92400e', border: '1px solid #fde68a' }}
                            title={paired ? `ICD-10 ${codes[i]}` : 'ICD-10 morbidity'}>
                        {term}
                      </span>
                    );
                  })}
                  {/* Removed start date - end date tag as it's shown in the More Details section */}
                  {/* Removed contact email tags as they're shown in the More Details section */}
                </div>
                
              </div>
              <div className="collapse-content">
                {/* Sub-tab buttons - shown when cohort is expanded */}
                {expandedCohorts[cohortData.cohort_id] && (
                  <>
                    <div className="flex justify-center gap-3 mb-6">
                      <button 
                        onClick={(e: React.MouseEvent) => {
                          e.stopPropagation();
                          setActiveSubTab(prev => ({...prev, [cohortData.cohort_id]: 'metadata'}));
                          // Reset filters when switching to metadata tab
                          resetCohortFilters(cohortData.cohort_id);
                        }} 
                        className={`btn btn-lg rounded-full ${
                          activeSubTab[cohortData.cohort_id] === 'metadata' || !activeSubTab[cohortData.cohort_id]
                            ? 'bg-black text-white hover:bg-gray-800' 
                            : 'btn-outline btn-neutral text-black hover:bg-gray-100'
                        } ${shimmerActive[cohortData.cohort_id] ? 'shimmer-effect' : ''}`}
                        style={{ minWidth: '200px' }}
                      >
                        Study Metadata
                      </button>
                      <button 
                        onClick={(e: React.MouseEvent) => {
                          e.stopPropagation();
                          setActiveSubTab(prev => ({...prev, [cohortData.cohort_id]: 'graphs'}));
                        }} 
                        className={`btn btn-lg rounded-full ${
                          activeSubTab[cohortData.cohort_id] === 'graphs'
                            ? 'bg-black text-white hover:bg-gray-800' 
                            : 'btn-outline btn-neutral text-black hover:bg-gray-100'
                        } ${shimmerActive[cohortData.cohort_id] ? 'shimmer-effect' : ''}`}
                        style={{ minWidth: '200px' }}
                      >
                        Variables Graphs + List
                      </button>
                      <button 
                        onClick={(e: React.MouseEvent) => {
                          e.stopPropagation();
                          setActiveSubTab(prev => ({...prev, [cohortData.cohort_id]: 'list'}));
                        }} 
                        className={`btn btn-lg rounded-full ${
                          activeSubTab[cohortData.cohort_id] === 'list'
                            ? 'bg-black text-white hover:bg-gray-800' 
                            : 'btn-outline btn-neutral text-black hover:bg-gray-100'
                        } ${shimmerActive[cohortData.cohort_id] ? 'shimmer-effect' : ''}`}
                        style={{ minWidth: '200px' }}
                      >
                        Variables List
                      </button>
                      {qualityCohorts.has(cohortData.cohort_id) && (
                        <button
                          onClick={(e: React.MouseEvent) => {
                            e.stopPropagation();
                            setActiveSubTab(prev => ({...prev, [cohortData.cohort_id]: 'quality'}));
                          }}
                          className={`btn btn-lg rounded-full flex-col gap-0 leading-tight ${
                            activeSubTab[cohortData.cohort_id] === 'quality'
                              ? 'bg-red-100 border-2 border-red-400 text-red-900 hover:bg-red-200 hover:border-red-400'
                              : 'btn-outline border-2 border-red-300 text-red-900 hover:bg-red-50 hover:border-red-400 hover:text-red-900'
                          }`}
                          style={{ minWidth: '200px' }}
                          title="Only the platform admins and this cohort's owners can see this"
                        >
                          <span>Data Quality Issues</span>
                          <span className="text-[10px] font-normal opacity-70">admins &amp; cohort owners only</span>
                        </button>
                      )}
                      {edaAvailability[cohortData.cohort_id] && ['Aachen-HF', 'LUPS', 'PNH-N1', 'TIME-CHF'].includes(cohortData.cohort_id) && (
                        <button 
                          onClick={(e: React.MouseEvent) => {
                            e.stopPropagation();
                            setActiveSubTab(prev => ({...prev, [cohortData.cohort_id]: 'eda'}));
                          }} 
                          className={`btn btn-lg rounded-full ${
                            activeSubTab[cohortData.cohort_id] === 'eda'
                              ? 'bg-black text-white hover:bg-gray-800' 
                              : 'btn-outline btn-neutral text-black hover:bg-gray-100'
                          } ${shimmerActive[cohortData.cohort_id] ? 'shimmer-effect' : ''}`}
                          style={{ minWidth: '200px' }}
                        >
                          Analyses & Insights <span className="text-xs font-normal opacity-70">(beta)</span>
                        </button>
                      )}
                      {/* Search Matches: the results of this cohort's search box,
                          present while it holds a query. The other sub-tabs stay
                          usable meanwhile - the search is kept, not cleared. */}
                      {(cohortSearchQueries[cohortData.cohort_id] || '').trim() && (
                        <button
                          onClick={(e: React.MouseEvent) => {
                            e.stopPropagation();
                            setActiveSubTab(prev => ({...prev, [cohortData.cohort_id]: 'search'}));
                          }}
                          className={`btn btn-lg rounded-full ${
                            activeSubTab[cohortData.cohort_id] === 'search'
                              ? 'bg-amber-400 border-amber-400 text-black hover:bg-amber-500 hover:border-amber-500'
                              : 'btn-outline border-amber-400 text-amber-900 hover:bg-amber-100 hover:border-amber-400 hover:text-amber-900'
                          }`}
                          style={{ minWidth: '200px' }}
                        >
                          🔍 Search Matches
                        </button>
                      )}
                    </div>
                    
                    {/* Action buttons - below the sub-tabs */}
                    <div className="flex justify-center gap-2 mb-4">
                      {Object.keys(cohortData.variables).length > 0 && (
                        dataCleanRoom.cohorts[cohortData.cohort_id] &&
                        dataCleanRoom.cohorts[cohortData.cohort_id].length === Object.keys(cohortData.variables).length ? (
                          <button
                            onClick={(e: React.MouseEvent) => {
                              e.stopPropagation();
                              // Remove all variables from DCR
                              const updatedDcr = {...dataCleanRoom};
                              delete updatedDcr.cohorts[cohortData.cohort_id];
                              setDataCleanRoom(updatedDcr);
                              sessionStorage.setItem('dataCleanRoom', JSON.stringify(updatedDcr));
                            }}
                            className="btn btn-sm bg-gray-200 hover:bg-gray-300 text-gray-700 rounded-full px-6"
                          >
                            Remove from DCR
                          </button>
                        ) : (
                          <button
                            onClick={(e: React.MouseEvent) => {
                              e.stopPropagation();
                              // Add all variables to DCR
                              const updatedDcr = {...dataCleanRoom};
                              updatedDcr.cohorts[cohortData.cohort_id] = Object.keys(cohortData.variables);
                              setDataCleanRoom(updatedDcr);
                              sessionStorage.setItem('dataCleanRoom', JSON.stringify(updatedDcr));
                              
                              // Scroll to top and highlight DCR button
                              setTimeout(() => {
                                window.scrollTo({ top: 0, behavior: 'smooth' });
                                setTimeout(() => {
                                  const dcrButton = document.getElementById('dcr-button');
                                  if (dcrButton) {
                                    dcrButton.classList.add('dcr-highlight-effect');
                                    setTimeout(() => {
                                      dcrButton.classList.remove('dcr-highlight-effect');
                                    }, 2000);
                                  }
                                  // Close the cohort tab
                                  toggleCohortExpanded(cohortData.cohort_id);
                                }, 500);
                              }, 500);
                            }}
                            className="btn btn-sm btn-outline btn-neutral rounded-full px-6"
                          >
                            Add to DCR
                          </button>
                        )
                      )}
                      <button
                        onClick={(e: React.MouseEvent) => {
                          e.stopPropagation();
                          window.open(`${apiUrl}/cohort-spreadsheet/${cohortData.cohort_id}`, '_blank');
                        }}
                        className="btn btn-sm btn-outline btn-neutral rounded-full px-6"
                      >
                        Download Metadata
                      </button>
                      <button 
                        onClick={(e: React.MouseEvent) => {
                          e.stopPropagation();
                          toggleCohortExpanded(cohortData.cohort_id);
                        }} 
                        className="btn btn-sm btn-outline btn-neutral rounded-full px-6"
                      >
                        ✕ Close
                      </button>
                    </div>

                    {/* Per-cohort search bar */}
                    <div className="flex justify-center mb-4">
                      <div className="flex items-center gap-2 w-full max-w-xl">
                        <input
                          type="text"
                          placeholder={`Search within ${cohortData.cohort_id}...`}
                          className="input input-bordered input-sm w-full"
                          value={cohortSearchQueries[cohortData.cohort_id] || ''}
                          onChange={(e) => {
                            e.stopPropagation();
                            const value = e.target.value;
                            setCohortSearchQueries(prev => ({
                              ...prev,
                              [cohortData.cohort_id]: value
                            }));
                            // A query shows its matches; an emptied box leaves the search tab
                            setActiveSubTab(prev => {
                              if (value.trim()) return {...prev, [cohortData.cohort_id]: 'search'};
                              return prev[cohortData.cohort_id] === 'search' ? {...prev, [cohortData.cohort_id]: 'metadata'} : prev;
                            });
                          }}
                          onClick={(e) => e.stopPropagation()}
                        />
                        {cohortSearchQueries[cohortData.cohort_id] && (
                          <button
                            onClick={(e: React.MouseEvent) => {
                              e.stopPropagation();
                              setCohortSearchQueries(prev => {
                                const next = { ...prev };
                                delete next[cohortData.cohort_id];
                                return next;
                              });
                              setActiveSubTab(prev =>
                                prev[cohortData.cohort_id] === 'search' ? {...prev, [cohortData.cohort_id]: 'metadata'} : prev
                              );
                            }}
                            className="btn btn-sm btn-ghost btn-circle"
                            title="Clear search"
                          >
                            ✕
                          </button>
                        )}
                      </div>
                    </div>
                  </>
                )}

                {/* Search Matches tab content: the per-cohort search results */}
                {activeSubTab[cohortData.cohort_id] === 'search' && (() => {
                  const cohortSearchQ = cohortSearchQueries[cohortData.cohort_id] || '';
                  const cohortSearchTerms = cohortSearchQ.trim().split(/\s+/).filter((t: string) => t.length > 0);
                  if (cohortSearchTerms.length === 0) return null;
                  return (
                    <CohortSearchResults
                      cohortId={cohortData.cohort_id}
                      cohortData={cohortData}
                      searchTerms={cohortSearchTerms}
                      searchMode={searchMode}
                    />
                  );
                })()}

                {/* Study Metadata Tab Content (also the fallback when the search tab is selected but its box is empty) */}
                {(activeSubTab[cohortData.cohort_id] === 'metadata' ||
                  !activeSubTab[cohortData.cohort_id] ||
                  (activeSubTab[cohortData.cohort_id] === 'search' && !(cohortSearchQueries[cohortData.cohort_id] || '').trim())) && (
                  <>
                {/* Display study objective section */}
                {cohortData.study_objective && (
                  <div className="mb-4 p-3 bg-base-200 rounded-lg">
                    <h3 className="font-bold mb-2">Study Objective:</h3>
                    <p>
                      <HighlightedText text={cohortData.study_objective} searchTerms={searchTerms} searchMode={searchMode} />
                    </p>
                  </div>
                )}
                
                {/* Display morbidity section */}
                {cohortData.morbidity && (
                  <div className="mb-4 p-3 bg-base-200 rounded-lg">
                    <h3 className="font-bold mb-2">Morbidity:</h3>
                    <p>
                      <HighlightedText text={cohortData.morbidity} searchTerms={searchTerms} searchMode={searchMode} />
                    </p>
                  </div>
                )}
                {/* ICD-10 morbidity terms (with their codes when they pair up) */}
                {(cohortData.morbidity_icd10_terms || []).length > 0 && (
                  <div className="mb-4 p-3 bg-base-200 rounded-lg">
                    <h3 className="font-bold mb-2">Morbidity (ICD-10):</h3>
                    <p>
                      <HighlightedText
                        text={(cohortData.morbidity_icd10_terms || []).map((term, i) => {
                          const codes = cohortData.morbidity_icd10_codes || [];
                          return codes.length === (cohortData.morbidity_icd10_terms || []).length ? `${term} (${codes[i]})` : term;
                        }).join('; ')}
                        searchTerms={searchTerms} searchMode={searchMode} />
                    </p>
                  </div>
                )}
                {/* Display outcome specifications section */}
                {(cohortData.primary_outcome_spec || cohortData.secondary_outcome_spec) && (
                  <div className="mb-4 p-3 bg-base-200 rounded-lg">
                    <h3 className="font-bold mb-2">Outcome Specifications:</h3>
                    {cohortData.primary_outcome_spec && (
                      <div className="mb-2">
                        <h4 className="font-semibold">Primary:</h4>
                        <p>
                          <HighlightedText text={cohortData.primary_outcome_spec} searchTerms={searchTerms} searchMode={searchMode} />
                        </p>
                      </div>
                    )}
                    {cohortData.secondary_outcome_spec && (
                      <div className="mb-2">
                        <h4 className="font-semibold">Secondary:</h4>
                        <p>
                          <HighlightedText text={cohortData.secondary_outcome_spec} searchTerms={searchTerms} searchMode={searchMode} />
                        </p>
                      </div>
                    )}
                  </div>
                )}
                
                {/* Display inclusion and exclusion criteria section */}
                <div className="p-4 bg-base-200 rounded-lg mb-4">
                  <div className="flex flex-row">
                    {/* Inclusion criteria - Left side */}
                    <div className="flex-1 pr-4 border-r border-gray-300">
                      <h4 className="font-semibold mb-2">Inclusion Criteria:</h4>
                      <div className="grid grid-cols-1 gap-2">
                        {cohortData.sex_inclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Sex: </span>
                            <span>{cohortData.sex_inclusion}</span>
                          </div>
                        )}
                        {cohortData.health_status_inclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Health Status: </span>
                            <span>{cohortData.health_status_inclusion}</span>
                          </div>
                        )}
                        {cohortData.clinically_relevant_exposure_inclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Clinically Relevant Exposure: </span>
                            <span>{cohortData.clinically_relevant_exposure_inclusion}</span>
                          </div>
                        )}
                        {cohortData.age_group_inclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Age Group: </span>
                            <span>{cohortData.age_group_inclusion}</span>
                          </div>
                        )}
                        {cohortData.bmi_range_inclusion && (
                          <div className="mb-1">
                            <span className="font-medium">BMI Range: </span>
                            <span>{cohortData.bmi_range_inclusion}</span>
                          </div>
                        )}
                        {cohortData.ethnicity_inclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Ethnicity: </span>
                            <span>{cohortData.ethnicity_inclusion}</span>
                          </div>
                        )}
                        {cohortData.family_status_inclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Family Status: </span>
                            <span>{cohortData.family_status_inclusion}</span>
                          </div>
                        )}
                        {cohortData.hospital_patient_inclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Hospital Patient: </span>
                            <span>{cohortData.hospital_patient_inclusion}</span>
                          </div>
                        )}
                        {cohortData.use_of_medication_inclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Use of Medication: </span>
                            <span>{cohortData.use_of_medication_inclusion}</span>
                          </div>
                        )}
                        {!cohortData.sex_inclusion && 
                         !cohortData.health_status_inclusion && 
                         !cohortData.clinically_relevant_exposure_inclusion && 
                         !cohortData.age_group_inclusion && 
                         !cohortData.bmi_range_inclusion && 
                         !cohortData.ethnicity_inclusion && 
                         !cohortData.family_status_inclusion && 
                         !cohortData.hospital_patient_inclusion && 
                         !cohortData.use_of_medication_inclusion && (
                          <p className="text-gray-500"><em>No inclusion criteria specified</em></p>
                        )}
                      </div>
                    </div>
                    
                    {/* Exclusion criteria - Right side */}
                    <div className="flex-1 pl-4">
                      <h4 className="font-semibold mb-2">Exclusion Criteria:</h4>
                      <div className="grid grid-cols-1 gap-2">
                        {cohortData.health_status_exclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Health Status: </span>
                            <span>{cohortData.health_status_exclusion}</span>
                          </div>
                        )}
                        {cohortData.bmi_range_exclusion && (
                          <div className="mb-1">
                            <span className="font-medium">BMI Range: </span>
                            <span>{cohortData.bmi_range_exclusion}</span>
                          </div>
                        )}
                        {cohortData.limited_life_expectancy_exclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Limited Life Expectancy: </span>
                            <span>{cohortData.limited_life_expectancy_exclusion}</span>
                          </div>
                        )}
                        {cohortData.need_for_surgery_exclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Need for Surgery: </span>
                            <span>{cohortData.need_for_surgery_exclusion}</span>
                          </div>
                        )}
                        {cohortData.surgical_procedure_history_exclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Surgical Procedure History: </span>
                            <span>{cohortData.surgical_procedure_history_exclusion}</span>
                          </div>
                        )}
                        {cohortData.clinically_relevant_exposure_exclusion && (
                          <div className="mb-1">
                            <span className="font-medium">Clinically Relevant Exposure: </span>
                            <span>{cohortData.clinically_relevant_exposure_exclusion}</span>
                          </div>
                        )}
                        {!cohortData.health_status_exclusion && 
                         !cohortData.bmi_range_exclusion && 
                         !cohortData.limited_life_expectancy_exclusion && 
                         !cohortData.need_for_surgery_exclusion && 
                         !cohortData.surgical_procedure_history_exclusion && 
                         !cohortData.clinically_relevant_exposure_exclusion && (
                          <p className="text-gray-500"><em>No exclusion criteria specified</em></p>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
                
                {/* Cohort Metadata Box */}
                <div className="bg-white shadow-md rounded-lg p-4 mb-4">
                  <h3 className="text-lg font-semibold mb-3 border-b pb-2">More Details</h3>
                  {/* Create an array of detail fields to render dynamically */}
                  {(() => {
                    // Define all possible detail fields with their labels and values
                    // Study information fields, grouped logically so the two-
                    // column layout below reads naturally:
                    //   1. Study descriptors (type/design, participants, dates)
                    //   2. Contacts / organisation
                    //   3. Population demographics
                    //   4. Data / methodology
                    //   5. Clinical context
                    //   6. Relationships & references
                    const detailFields = [
                      // Study descriptors
                      { label: 'Study Type', value: cohortData.study_type },
                      { label: 'Study Design', value: (cohortData as any).study_design },
                      { label: 'Number of Participants', value: cohortData.study_participants },
                      { label: 'Start Date', value: cohortData.study_start },
                      { label: 'End Date', value: cohortData.study_end },
                      { label: 'Part of Study', value: (cohortData as any).part_of_study },
                      // Contacts / organisation
                      { label: 'Institute', value: cohortData.institution },
                      { label: 'Principal Investigator', value: cohortData.pi ?? cohortData.administrator },
                      { label: 'PI Email', value: cohortData.pi_email ?? cohortData.administrator_email },
                      { label: 'Data Provider', value: cohortData.data_provider ?? cohortData.study_contact_person },
                      { label: 'Data Provider Email', value: cohortData.data_provider_email ?? cohortData.study_contact_person_email },
                      // Population demographics
                      { label: 'Population Location', value: cohortData.population_location },
                      { label: 'Language', value: cohortData.language },
                      { label: 'Race / Ethnicity', value: (cohortData as any).race_ethnicity },
                      {
                        label: 'Sex Distribution',
                        value: (cohortData.male_percentage !== null && cohortData.female_percentage !== null) ?
                          `Male: ${cohortData.male_percentage}%, Female: ${cohortData.female_percentage}%` : null
                      },
                      // Data / methodology
                      { label: 'Frequency of Data Collection', value: cohortData.data_collection_frequency },
                      { label: 'Dataset Format', value: (cohortData as any).dataset_format },
                      { label: 'Coding System', value: (cohortData as any).coding_system },
                      { label: 'Available Data Types', value: cohortData.available_data_types },
                      { label: 'Anonymisation/Pseudonymization Technique', value: (cohortData as any).anonymisation_technique },
                      // Clinical context
                      { label: 'Interventions', value: cohortData.interventions },
                      { label: 'Comparator', value: (cohortData as any).comparator },
                      { label: 'Enrolled with Diabetes', value: (cohortData as any).enrolled_with_diabetes },
                      { label: 'Enrolled with CVD (%)', value: (cohortData as any).enrolled_with_cvd },
                      // Relationships & references
                      {
                        label: 'References',
                        value: cohortData.references && cohortData.references.length > 0 ? cohortData.references : null,
                        isReference: true
                      },
                    ];
                    
                    // Helper function to check if a value is empty or empty-like
                    const isEmptyValue = (value: any): boolean => {
                      if (value === null || value === undefined) return true;
                      if (typeof value === 'string' && value.trim() === '') return true;
                      if (Array.isArray(value) && value.length === 0) return true;
                      return false;
                    };
                    
                    // Filter out fields with no values or empty values
                    const availableFields = detailFields.filter(field => !isEmptyValue(field.value));
                    
                    // Calculate the midpoint to split the array into two roughly equal parts
                    const midpoint = Math.ceil(availableFields.length / 2);
                    
                    // Split the array into two columns
                    const leftColumnFields = availableFields.slice(0, midpoint);
                    const rightColumnFields = availableFields.slice(midpoint);
                    
                    // Render the two columns
                    return (
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                        {/* Left Column */}
                        <div>
                          {leftColumnFields.map((field, index) => (
                            <div key={index} className="mb-2">
                              <span className="font-medium">{field.label}: </span>
                              {field.isReference ? (
                                <div>
                                  {(field.value as string[]).map((reference, refIndex) => (
                                    <div key={refIndex} className="mb-1">
                                      <a 
                                        href={reference.startsWith('http') ? reference : `https://${reference}`} 
                                        target="_blank" 
                                        rel="noopener noreferrer"
                                        className="text-blue-600 hover:underline"
                                      >
                                        {reference}
                                      </a>
                                    </div>
                                  ))}
                                </div>
                              ) : (
                                <span>{field.value as string}</span>
                              )}
                            </div>
                          ))}
                        </div>
                        
                        {/* Right Column */}
                        <div>
                          {rightColumnFields.map((field, index) => (
                            <div key={index} className="mb-2">
                              <span className="font-medium">{field.label}: </span>
                              {field.isReference ? (
                                <div>
                                  {(field.value as string[]).map((reference, refIndex) => (
                                    <div key={refIndex} className="mb-1">
                                      <a 
                                        href={reference.startsWith('http') ? reference : `https://${reference}`} 
                                        target="_blank" 
                                        rel="noopener noreferrer"
                                        className="text-blue-600 hover:underline"
                                      >
                                        {reference}
                                      </a>
                                    </div>
                                  ))}
                                </div>
                              ) : (
                                <span>{field.value as string}</span>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    );
                  })()}
                  {!cohortData.institution && 
                   !cohortData.administrator && 
                   !cohortData.administrator_email && 
                   !cohortData.study_contact_person && 
                   !cohortData.study_contact_person_email && 
                   !cohortData.pi && 
                   !cohortData.pi_email && 
                   !cohortData.data_provider && 
                   !cohortData.data_provider_email && 
                   !cohortData.study_start && 
                   !cohortData.study_end && 
                   (!cohortData.references || cohortData.references.length === 0) && 
                   !cohortData.population_location && 
                   !cohortData.language && 
                   !cohortData.data_collection_frequency && 
                   !(cohortData.male_percentage !== null && cohortData.female_percentage !== null) && 
                   !cohortData.study_participants && 
                   !cohortData.interventions && (
                    <p className="text-gray-500"><em>No metadata available</em></p>
                  )}
                  
                  {/* Visit Distribution Section */}
                  {(() => {
                    // Calculate visit distribution from variables
                    const visitCounts: { [key: string]: number } = {};
                    let totalWithVisits = 0;
                    
                    Object.values(cohortData.variables).forEach((variable) => {
                      if (variable.visit_concept_name && variable.visit_concept_name.trim()) {
                        // Capitalize first letter of each word for display
                        const visitValue = variable.visit_concept_name.trim()
                          .split(' ')
                          .map(word => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
                          .join(' ');
                        visitCounts[visitValue] = (visitCounts[visitValue] || 0) + 1;
                        totalWithVisits++;
                      }
                    });
                    
                    // Sort by count descending
                    const sortedVisits = Object.entries(visitCounts)
                      .sort((a, b) => b[1] - a[1]);
                    
                    if (sortedVisits.length > 0) {
                      return (
                        <div className="mt-4 pt-4 border-t">
                          <h4 className="font-semibold mb-2">Visit Distribution:</h4>
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                            {sortedVisits.map(([visit, count]) => (
                              <div key={visit} className="flex justify-between items-center bg-gray-50 px-3 py-2 rounded">
                                <span className="text-sm">{visit}</span>
                                <span className="badge badge-primary badge-sm">
                                  {count} {count === 1 ? 'variable' : 'variables'}
                                </span>
                              </div>
                            ))}
                          </div>
                          <p className="text-xs text-gray-500 mt-2">
                            {totalWithVisits} of {Object.keys(cohortData.variables).length} variables have visit information
                          </p>
                        </div>
                      );
                    }
                    return null;
                  })()}

                  {/* Dates of the files behind the cohort (from the server's file system, via the cache) */}
                  <div className="mt-4 pt-4 border-t text-sm space-y-1">
                    <p><strong>Data dictionary last updated:</strong> {formatFileDate(cohortData.dictionary_updated_at)}</p>
                    <p><strong>Most recent EDA (variable profiling):</strong> {formatFileDate(cohortData.eda_updated_at)}</p>
                    <p><strong>Shuffled sample generated:</strong> {formatFileDate(cohortData.shuffled_sample_generated_at, 'no shuffled sample available for this cohort')}</p>
                  </div>
                </div>
                  </>
                )}
                
                {/* Variables Graphs + List Tab Content */}
                {activeSubTab[cohortData.cohort_id] === 'graphs' && (
                  <>
                    {/* Summary Graphs Section */}
                    <CohortSummaryGraphs 
                  variables={cohortData.variables}
                  isExpanded={expandedCohorts[cohortData.cohort_id] || false}
                  cohortId={cohortData.cohort_id}
                  selectedOMOPDomains={getFiltersForCohort(cohortData.cohort_id).selectedOMOPDomains}
                  selectedDataTypes={getFiltersForCohort(cohortData.cohort_id).selectedDataTypes}
                  selectedCategoryTypes={getFiltersForCohort(cohortData.cohort_id).selectedCategoryTypes}
                  selectedVisitTypes={getFiltersForCohort(cohortData.cohort_id).selectedVisitTypes}
                  showOnlyOutcomes={showOnlyOutcomes[cohortData.cohort_id] || false}
                  filteredVariableCount={variableCounts[cohortData.cohort_id]?.filtered}
                  totalVariableCount={variableCounts[cohortData.cohort_id]?.total}
                  onDomainClick={(domain) => handleDomainClick(cohortData.cohort_id, domain)}
                  onTypeClick={(type) => handleTypeClick(cohortData.cohort_id, type)}
                  onCategoryClick={(category) => handleCategoryClick(cohortData.cohort_id, category)}
                  onVisitTypeClick={(visitType) => handleVisitTypeClick(cohortData.cohort_id, visitType)}
                  onResetFilters={() => resetCohortFilters(cohortData.cohort_id)}
                    />
                    
                    <VariablesList 
                  cohortId={cohortData.cohort_id} 
                  searchFilters={{
                    searchQuery: searchScope === 'variables' ? searchQuery : '', 
                    searchMode,
                    searchTerms,
                    searchScope
                  }}
                  selectedOMOPDomains={getFiltersForCohort(cohortData.cohort_id).selectedOMOPDomains}
                  selectedDataTypes={getFiltersForCohort(cohortData.cohort_id).selectedDataTypes}
                  selectedCategoryTypes={getFiltersForCohort(cohortData.cohort_id).selectedCategoryTypes}
                  selectedVisitTypes={getFiltersForCohort(cohortData.cohort_id).selectedVisitTypes}
                  showOnlyOutcomes={showOnlyOutcomes[cohortData.cohort_id] || false}
                  onOMOPDomainsChange={(domains: Set<string>) => updateCohortFilters(cohortData.cohort_id, 'selectedOMOPDomains', domains)}
                  onDataTypesChange={(types: Set<string>) => updateCohortFilters(cohortData.cohort_id, 'selectedDataTypes', types)}
                  onCategoryTypesChange={(categories: Set<string>) => updateCohortFilters(cohortData.cohort_id, 'selectedCategoryTypes', categories)}
                  onVisitTypesChange={(visitTypes: Set<string>) => updateCohortFilters(cohortData.cohort_id, 'selectedVisitTypes', visitTypes)}
                  onShowOnlyOutcomesChange={(value: boolean) => toggleShowOnlyOutcomes(cohortData.cohort_id)}
                  onVariableCountsChange={(filtered: number, total: number) => updateVariableCounts(cohortData.cohort_id, filtered, total)}
                  onResetFilters={() => resetCohortFilters(cohortData.cohort_id)}
                      onCloseCohort={() => setExpandedCohorts(prev => ({...prev, [cohortData.cohort_id]: false}))}
                    />
                  </>
                )}
                
                {/* Data quality issues: shared cohorts, admins and owners only */}
                {activeSubTab[cohortData.cohort_id] === 'quality' && qualityCohorts.has(cohortData.cohort_id) && (
                  <ExploreDataQualityTab cohort={cohortData.cohort_id} />
                )}

                {/* Variables List Only Tab Content */}
                {activeSubTab[cohortData.cohort_id] === 'list' && (
                  <VariablesList 
                    cohortId={cohortData.cohort_id} 
                    searchFilters={{
                      searchQuery: searchScope === 'variables' ? searchQuery : '', 
                      searchMode,
                      searchTerms,
                      searchScope
                    }}
                    selectedOMOPDomains={getFiltersForCohort(cohortData.cohort_id).selectedOMOPDomains}
                    selectedDataTypes={getFiltersForCohort(cohortData.cohort_id).selectedDataTypes}
                    selectedCategoryTypes={getFiltersForCohort(cohortData.cohort_id).selectedCategoryTypes}
                    selectedVisitTypes={getFiltersForCohort(cohortData.cohort_id).selectedVisitTypes}
                    showOnlyOutcomes={showOnlyOutcomes[cohortData.cohort_id] || false}
                    onOMOPDomainsChange={(domains: Set<string>) => updateCohortFilters(cohortData.cohort_id, 'selectedOMOPDomains', domains)}
                    onDataTypesChange={(types: Set<string>) => updateCohortFilters(cohortData.cohort_id, 'selectedDataTypes', types)}
                    onCategoryTypesChange={(categories: Set<string>) => updateCohortFilters(cohortData.cohort_id, 'selectedCategoryTypes', categories)}
                    onVisitTypesChange={(visitTypes: Set<string>) => updateCohortFilters(cohortData.cohort_id, 'selectedVisitTypes', visitTypes)}
                    onShowOnlyOutcomesChange={(value: boolean) => toggleShowOnlyOutcomes(cohortData.cohort_id)}
                    onVariableCountsChange={(filtered: number, total: number) => updateVariableCounts(cohortData.cohort_id, filtered, total)}
                    onResetFilters={() => resetCohortFilters(cohortData.cohort_id)}
                    onCloseCohort={() => setExpandedCohorts(prev => ({...prev, [cohortData.cohort_id]: false}))}
                  />
                )}
                
                {/* Analyses & Insights Tab Content */}
                {activeSubTab[cohortData.cohort_id] === 'eda' && (
                  <EdaDashboard cohortId={cohortData.cohort_id} />
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </main>
    </>
  );
}
