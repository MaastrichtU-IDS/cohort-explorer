"""Cohort variable graph (CMEO) from a data dictionary (.csv/.xlsx), plus optional EDA JSON.

Two steps
  1. reshape: each dictionary row becomes one record (variable, concepts, categories,
     unit, visit, ...). Splitting "|" lists, lining up names/codes/OMOP ids and deciding
     the statistical type happen here.
  2. build: the records become triples in the cohort's named graph
     https://w3id.org/CMEO/graph/<cohort>. The links from the study's variable
     specification to its variables go into https://w3id.org/CMEO/graph/studies_metadata
     in the same Dataset. Nothing is written to a triplestore here; main.py publishes.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd
from rdflib import DC, RDF, RDFS, Dataset, Graph, Literal, URIRef
from rdflib.namespace import XSD

from .utils import (
    OntologyNamespaces,
    create_code_uri,
    determine_var_uri,
    extract_tick_values,
    get_study_uri,
    get_var_uri,
    has_real_value,
    init_graph,
    is_categorical_variable,
    is_identifier_like_variable,
    load_dictionary,
    normalize_text,
    parse_joined_string,
    safe_int,
    split_categories,
    term_iri,
)

NS = OntologyNamespaces
CMEO, OBI, IAO, RO, SIO, STATO, OBCS, SKOS = (NS.CMEO.value, NS.OBI.value, NS.IAO.value, NS.RO.value,
                                             NS.SIO.value, NS.STATO.value, NS.OBCS.value, NS.SKOS.value)
STUDIES_GRAPH = URIRef("https://w3id.org/CMEO/graph/studies_metadata")
CASE_SENSITIVE_COLUMNS = {"units", "unit concept code"}


@dataclass
class Concept:
    standard_label: Optional[str] = None
    code: Optional[str] = None
    omop_id: Optional[int] = None

    @property
    def complete(self) -> bool:
        return bool(self.code and self.standard_label and self.omop_id)


@dataclass
class Category:
    value: Any                      # as split_categories parsed it: str, int, float or Timestamp
    label: str
    concept: Optional[Concept] = None


@dataclass
class VariableRecord:
    name: str
    var_uri: URIRef
    statistical_type: str
    statistical_type_uri: URIRef
    label: Optional[str] = None
    vartype: Optional[str] = None
    domain: Optional[str] = None
    concepts: list[Concept] = field(default_factory=list)       # variable concept, then additional context
    categories: list[Category] = field(default_factory=list)
    unit: Optional[tuple[str, Concept]] = None
    visit: Optional[tuple[str, Optional[Concept]]] = None
    missing: Optional[str] = None
    formula: Optional[str] = None
    device: Optional[str] = None
    sensor: Optional[str] = None
    wearer_location: Optional[str] = None


def value(row: pd.Series, column: str):
    """Cell value, or None if the column is absent or the cell is empty."""
    v = row[column] if column in row else None
    return None if v is None or (not isinstance(v, (list, dict)) and pd.isna(v)) else v


def concept_from(name, code, omop_id) -> Concept:
    return Concept(standard_label=name if pd.notna(name) else None,
                   code=code if pd.notna(code) else None,
                   omop_id=safe_int(omop_id) if pd.notna(omop_id) else None)


# ---- 1. reshape --------------------------------------------------------------------------
def read_dictionary(file_path: str) -> pd.DataFrame | None:
    """Dictionary with lower-case column names and lower-case text, except unit columns."""
    data = load_dictionary(file_path)
    if data is None or data.empty:
        return None
    data.columns = data.columns.str.lower()
    # explorer dictionaries may use the spaced header names
    data.columns = ["variablename" if c.strip() == "variable name" else
                    "variablelabel" if c.strip() == "variable label" else
                    "vartype" if c.strip() in ("variable type", "var type") else c
                    for c in data.columns]
    return data.apply(lambda col: col if col.name in CASE_SENSITIVE_COLUMNS
                      else col.map(lambda x: x.lower() if isinstance(x, str) else x))


def additional_concepts(row: pd.Series, warnings: list[str]) -> list[Concept]:
    """Additional context concepts; names, codes and OMOP ids are "|" lists of equal length."""
    names, codes, ids = (row["additional context concept name"], row["additional context concept code"],
                         row["additional context omop id"])
    if not (has_real_value(names) and has_real_value(codes) and has_real_value(ids)):
        return []
    names, codes, ids = parse_joined_string(names), str(codes).split("|"), str(ids).split("|")
    if not len(names) == len(codes) == len(ids):
        warnings.append(f"{row['variablename']}: additional context has {len(names)} names, {len(codes)} codes "
                        f"and {len(ids)} OMOP ids; left out")
        return []
    return [Concept(standard_label=n if pd.notna(n) and n != "na" else None, code=c, omop_id=safe_int(i))
            for n, c, i in zip(names, codes, ids)]


def categories_of(row: pd.Series, warnings: list[str]) -> list[Category]:
    """Categories from "1=yes|0=no", each with the concept in the same position of the
    categorical value concept columns."""
    if value(row, "categorical") is None or not value(row, "vartype"):
        return []
    values, labels_ = split_categories(row["categorical"])

    def column(name: str) -> list:
        cell = row[name]
        return str(cell).split("|") if pd.notna(cell) and str(cell) else [None] * len(values)

    names, codes, ids = column("categorical value concept name"), column("categorical value concept code"), \
        column("categorical value omop id")
    with_concepts = len(names) == len(values)
    if with_concepts and not len(codes) == len(ids) == len(values):
        warnings.append(f"{row['variablename']}: {len(values)} categories but {len(codes)} codes and "
                        f"{len(ids)} OMOP ids; missing ones left out")
    at = lambda xs, i: xs[i] if i < len(xs) else None
    return [Category(v, label, concept_from(names[i], at(codes, i), at(ids, i)) if with_concepts else None)
            for i, (v, label) in enumerate(zip(values, labels_))]


def reshape(data: pd.DataFrame, cohort_id: str) -> tuple[list[VariableRecord], list[str]]:
    binary, multi_class = is_categorical_variable(data)
    records, warnings = [], []
    for _, row in data.iterrows():
        if pd.isna(row["variablename"]):
            continue
        var_name = normalize_text(row["variablename"])
        var_uri = get_var_uri(cohort_id, var_name)
        if is_identifier_like_variable(row)[0]:
            statistical_type = "qualitative_variable"
            statistical_type_uri = URIRef(f"{var_uri}/statistical_type/{statistical_type}")
        else:
            statistical_type_uri, statistical_type = determine_var_uri(
                cohort_id, var_name, multi_class, binary, data_type=row["vartype"],
                unit=value(row, "units"), var_label=value(row, "variablelabel"))

        unit = None
        unit_text = str(row["units"]).strip() if pd.notna(row["units"]) else ""
        if unit_text and pd.notna(row["unit concept name"]):
            unit = (unit_text, concept_from(row["unit concept name"], row["unit concept code"], row["unit omop id"]))

        visit = None
        if value(row, "visits"):
            visit_concept = None
            if pd.notna(row["visit concept name"]) and normalize_text(row["visit concept name"]):
                visit_concept = concept_from(row["visit concept name"], row["visit concept code"], row["visit omop id"])
            visit = (row["visits"], visit_concept)

        records.append(VariableRecord(
            name=row["variablename"], var_uri=var_uri,
            statistical_type=statistical_type, statistical_type_uri=statistical_type_uri,
            label=value(row, "variablelabel"), vartype=value(row, "vartype"), domain=value(row, "domain"),
            concepts=[concept_from(row["variable concept name"], row["variable concept code"], row["variable omop id"])]
                     + additional_concepts(row, warnings),
            categories=categories_of(row, warnings), unit=unit, visit=visit,
            missing=value(row, "missing"), formula=value(row, "formula"),
            device=value(row, "device"), sensor=value(row, "sensor"), wearer_location=value(row, "wearer location")))
    return records, warnings


# ---- 2. build ------------------------------------------------------------------------------
def slug(text: str) -> str:
    return text.strip().lower().replace(" ", "_")


def add_concept(g: Graph, linked_uri: URIRef, concept: Concept, code_base: URIRef) -> None:
    """One concept annotating a category, unit or visit, as the output of a data standardization."""
    if not concept.complete:
        return
    standardization = URIRef(f"{linked_uri}/data_standardization")
    g.add((standardization, RDF.type, CMEO.data_standardization))
    g.add((linked_uri, OBI.is_specified_input_of, standardization))
    g.add((standardization, OBI.has_specified_input, linked_uri))
    code_uri = add_code(g, concept, code_base)
    g.add((code_uri, OBI.is_specified_output_of, standardization))
    g.add((standardization, OBI.has_specified_output, code_uri))
    g.add((linked_uri, SIO.has_annotation, code_uri))


def add_code(g: Graph, concept: Concept, code_base: URIRef) -> URIRef:
    """Concept node; a code from a vocabulary without a namespace (e.g. icv…) gets an IRI under code_base."""
    code = concept.code.strip()
    code_uri = create_code_uri(code, code_base)
    omop_uri = URIRef(f"{NS.OMOP.value}{concept.omop_id}")
    g.add((code_uri, RDF.type, SKOS.Concept))
    g.add((code_uri, RDFS.label, Literal(concept.standard_label.strip().replace("\n", ""), datatype=XSD.string)))
    g.add((code_uri, CMEO.has_value, Literal(code, datatype=XSD.string)))
    g.add((code_uri, IAO.denotes, omop_uri))
    g.add((omop_uri, RDF.type, CMEO.omop_id))
    g.add((omop_uri, CMEO.has_value, Literal(concept.omop_id, datatype=XSD.integer)))
    return code_uri


def add_code_set(g: Graph, var_uri: URIRef, concepts: list[Concept], code_base: URIRef) -> None:
    """The variable's concepts as an ordered code set (rdf:_1 is the variable concept). A position
    whose concept is incomplete stays empty, so later positions keep their number."""
    standardization, code_set = URIRef(f"{var_uri}/data_standardization"), URIRef(f"{var_uri}/code_set")
    g.add((standardization, RDF.type, CMEO.data_standardization))
    g.add((var_uri, OBI.is_specified_input_of, standardization))
    g.add((standardization, OBI.has_specified_input, var_uri))
    g.add((code_set, RDF.type, IAO.code_set))
    g.add((standardization, OBI.has_specified_output, code_set))
    g.add((code_set, OBI.is_specified_output_of, standardization))
    g.add((var_uri, SIO.has_annotation, code_set))
    for i, concept in enumerate(concepts, start=1):
        if None in (concept.code, concept.standard_label, concept.omop_id):
            continue
        code_uri = add_code(g, concept, code_base)
        g.add((code_set, RO.has_part, code_uri))
        g.add((code_uri, RO.is_part_of, code_set))
        g.add((code_set, RDF[f"_{i}"], code_uri))


def add_attribute(g: Graph, var_uri: URIRef, node: URIRef, cls: URIRef, text: str) -> None:
    g.add((node, RDF.type, cls))
    g.add((node, CMEO.has_value, Literal(text, datatype=XSD.string)))
    g.add((node, SIO.is_attribute_of, var_uri))
    g.add((var_uri, SIO.has_attribute, node))


def category_literal(v) -> Literal | None:
    if isinstance(v, str):
        return Literal(v, datatype=XSD.string)
    if isinstance(v, int):
        return Literal(v, datatype=XSD.integer)
    if isinstance(v, float):
        return Literal(v, datatype=XSD.decimal)
    if isinstance(v, pd.Timestamp):
        return Literal(v, datatype=XSD.dateTime)
    return None


def add_data_collection(g: Graph, r: VariableRecord, dataset_uri: URIRef) -> None:
    """Data collection producing the dataset; with device, sensor and wearer location if given."""
    collection = URIRef(f"{r.var_uri}/data_collection")
    g.add((collection, RDF.type, OBCS.data_collection))
    g.add((dataset_uri, OBI.is_specified_output_of, collection))
    g.add((collection, OBI.has_specified_output, dataset_uri))
    if not r.device:
        return
    device = URIRef(CMEO + f"wearable_device/{slug(r.device)}")
    g.add((device, RDF.type, CMEO.wearable_device))
    g.add((device, CMEO.has_value, Literal(slug(r.device), datatype=XSD.string)))
    g.add((collection, OBI.has_specified_input, device))
    g.add((device, OBI.is_specified_input_of, collection))
    if not r.sensor:
        return
    sensor = URIRef(CMEO + f"sensor/{slug(r.sensor)}")
    g.add((sensor, RDF.type, CMEO.sensor))
    g.add((sensor, CMEO.has_value, Literal(slug(r.sensor), datatype=XSD.string)))
    g.add((device, RO.has_part, sensor))
    g.add((sensor, RO.is_part_of, device))
    if r.wearer_location:
        location = URIRef(CMEO + f"body_region/{slug(r.wearer_location)}")
        g.add((sensor, RO.is_located_in, location))
        g.add((location, RDF.type, CMEO.body_region))
        g.add((collection, RO.occurs_in, location))
        g.add((location, CMEO.has_value, Literal(slug(r.wearer_location), datatype=XSD.string)))


def add_variable(g: Graph, r: VariableRecord, code_base: URIRef, varspec: URIRef) -> URIRef:
    """All triples of one variable; returns its dataset node (input of the EDA)."""
    v = r.var_uri
    g.add((v, RDF.type, CMEO.data_element))
    g.add((v, DC.identifier, Literal(r.name)))
    if r.label is not None:
        g.add((v, RDFS.label, Literal(r.label)))
    g.add((v, RO.is_part_of, varspec))

    if r.domain is not None:
        # the OMOP domain is an annotation node, a SKOS concept in the OMOP CDM domain scheme
        domain, scheme = URIRef(f"{v}/category/{slug(r.domain)}"), URIRef(CMEO + "scheme/omop_cdm_domain")
        g.add((scheme, RDF.type, SKOS.ConceptScheme))
        g.add((scheme, RDFS.label, Literal("OMOP CDM domain", datatype=XSD.string)))
        g.add((domain, RDF.type, SKOS.Concept))
        g.add((domain, SKOS.inScheme, scheme))
        g.add((v, SIO.has_annotation, domain))
        g.add((domain, CMEO.has_value, Literal(slug(r.domain))))

    st = r.statistical_type_uri
    g.add((st, RDF.type, term_iri(r.statistical_type)))
    g.add((st, CMEO.has_value, Literal(r.statistical_type, datatype=XSD.string)))
    g.add((v, IAO.is_denoted_by, st))
    g.add((st, IAO.denotes, v))

    if r.vartype is not None:
        add_attribute(g, v, URIRef(f"{v}/data_type/{r.vartype}"), CMEO.data_type, r.vartype)
    add_code_set(g, v, r.concepts, code_base)

    if r.visit:
        text, concept = r.visit
        visit = URIRef(f"{v}/visit/{normalize_text(normalize_text(text))}")
        add_attribute(g, v, visit, CMEO.visit_type, text)
        if concept:
            add_concept(g, visit, concept, code_base)

    for c in r.categories:
        spec = URIRef(f"{v}/categorical_value_specification/{normalize_text(c.label)}")
        g.add((spec, RDF.type, OBI.categorical_value_specification))
        g.add((v, OBI.has_value_specification, spec))
        g.add((spec, OBI.specifies_value_of, v))
        g.add((spec, RDFS.label, Literal(c.label, datatype=XSD.string)))
        if (lit := category_literal(c.value)) is not None:
            g.add((spec, CMEO.has_value, lit))
        if c.concept:
            add_concept(g, spec, c.concept, code_base)

    if r.unit:
        text, concept = r.unit
        unit = URIRef(f"{v}/measurement_unit_label")
        g.add((unit, RDF.type, OBI.measurement_unit_label))
        g.add((unit, CMEO.has_value, Literal(text, datatype=XSD.string)))
        add_concept(g, unit, concept, code_base)
        g.add((v, OBI.has_measurement_unit_label, unit))

    if r.missing is not None:
        missing = URIRef(f"{v}/missing_value_specification")
        g.add((missing, RDF.type, CMEO.missing_value_specification))
        g.add((missing, CMEO.has_value, Literal(r.missing, datatype=XSD.string)))
        g.add((missing, OBI.specifies_value_of, v))
        g.add((v, OBI.has_value_specification, missing))
    if r.formula is not None:
        add_attribute(g, v, URIRef(f"{v}/formula"), CMEO.formula, r.formula)

    dataset = URIRef(f"{v}/dataset")
    g.add((dataset, RDF.type, IAO.dataset))
    g.add((dataset, IAO.is_about, st))
    add_data_collection(g, r, dataset)
    return dataset


def process_variables_metadata_file(file_path: str, cohort_name: str, eda_file_path: str | None = None,
                                    verbose: bool = True, study_metadata_graph_file_path: str | None = None,
                                    ) -> tuple[Dataset | None, str | None]:
    """Cohort graph for one data dictionary; returns (Dataset, cohort id), or (None, None) if
    the dictionary is empty. Variables with the same name: the last row wins in the study link
    and the EDA, as before. study_metadata_graph_file_path is unused; it is kept because
    backend/src/upload.py still passes it."""
    data = read_dictionary(file_path)
    if data is None:
        return None, None
    cohort_id = normalize_text(cohort_name)
    cohort_uri = get_study_uri(cohort_id)
    cohort_graph = URIRef(CMEO + f"graph/{cohort_id}")
    records, warnings = reshape(data, cohort_id)
    if verbose:
        for w in warnings:
            print(f"[variables_kg] {cohort_id}: {w}")

    ds = init_graph(default_graph_identifier=cohort_graph)
    g = ds.graph(cohort_graph)
    varspec = URIRef(cohort_uri + "/study_design_variable_specification")
    g.add((varspec, RDF.type, CMEO.study_design_variable_specification))
    variables = {}                                   # name -> (variable, dataset)
    for r in records:
        # local codes (no known vocabulary) are minted under the cohort: …/CMEO/<cohort>/<code>
        variables[r.name] = (r.var_uri, add_variable(g, r, cohort_uri, varspec))

    links = ds.graph(STUDIES_GRAPH)
    for var_uri, _ in variables.values():
        links.add((varspec, RO.has_part, var_uri))
    if eda_file_path:
        add_variable_eda(g, variables, eda_file_path)
    return ds, cohort_id


# ---- EDA ------------------------------------------------------------------------------------
# (EDA keys tried in order, class, IRI suffix of the statistic node)
COMMON_STATISTICS = [
    (("count (metadata dictionary)",), STATO.count_, "count_"),
    (("min", "min (metadata dictionary)"), STATO.minimum_value, "minimum_value"),
    (("max", "max (metadata dictionary)"), STATO.maximum_value, "maximum_value"),
    (("count empty",), CMEO.missing_values_count, "number_of_missing_values"),
    (("number of unique values/categories",), CMEO.unique_values_count, "number_of_unique_values"),
]
CATEGORICAL_STATISTICS = [
    (("class balance",), OBCS.frequency_distribution, "frequency_distribution"),
    (("most frequent category",), STATO.mode, "mode"),
]
CONTINUOUS_STATISTICS = [
    (("outliers (iqr)",), STATO.outlier_count_by_iqr, "outlier_count_by_iqr"),
    (("outliers (z)",), STATO.outlier_count_by_z_score, "outlier_count_by_z_score"),
    (("w_test",), STATO.wilks_shapiro_test, "wilks_shapiro_test"),
    (("std dev",), STATO.standard_deviation, "standard_deviation"),
    (("mean",), STATO.mean, "average_value"),
    (("median",), STATO.median, "median"),
    (("iqr",), STATO.interquartile_range, "interquartile_range"),
    (("q1",), STATO.first_quartile, "first_quartile"),
    (("q3",), STATO.third_quartile, "third_quartile"),
    (("variance",), STATO.variance, "variance"),
    (("kurtosis",), STATO.kurtosis, "kurtosis"),
    (("skewness",), STATO.skewness, "skewness"),
]


def eda_value(eda: dict, keys: tuple[str, ...]):
    """Value of the first key present (a present key wins even if its value is empty)."""
    return next((eda[k] for k in keys if k in eda), None)


def numeric(v) -> tuple[Any, URIRef] | None:
    """(number, xsd type) for an int, a float or a string holding one; None otherwise."""
    if v is None or (not isinstance(v, (list, dict)) and pd.isna(v)):
        return None
    if isinstance(v, str):
        v = v.strip()
        if v.lower() == "nan":
            return None
        try:
            return int(v), XSD.integer
        except ValueError:
            try:
                return float(v), XSD.float
            except ValueError:
                return None
    if isinstance(v, int):
        return v, XSD.integer
    if isinstance(v, float):
        return v, XSD.float
    return None


def add_statistic(g: Graph, parent: URIRef, raw, cls: URIRef, suffix: str) -> None:
    """parent has part <parent>/<suffix>, a `cls` with the numeric value; skipped if not a number."""
    number = numeric(raw)
    if number is None:
        return
    node = URIRef(f"{parent}/{suffix}")
    g.add((node, RDF.type, cls))       # several statistics share a class (count); the label keeps them apart
    g.add((node, RDFS.label, Literal(suffix.strip("_").replace("_", " "), datatype=XSD.string)))
    g.add((node, CMEO.has_value, Literal(number[0], datatype=number[1])))
    g.add((parent, RO.has_part, node))
    g.add((node, RO.is_part_of, parent))


def normality_p_value(text) -> float | None:
    """The EDA reports e.g. 'p-value=0.0000 => non-normal'; only the p-value is kept.
    'p-value=n/a => insufficient data' gives None."""
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return None
    match = re.search(r"p-value\s*=\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", str(text))
    return float(match.group(1)) if match else None


def add_shapiro_wilk_test(g: Graph, statistic: URIRef, dataset: URIRef) -> None:
    """Shapiro-Wilk test (STATO_0000077) producing the W statistic and the normality p-value,
    added only when at least one of the two was written."""
    outputs = [URIRef(f"{statistic}/{s}") for s in ("wilks_shapiro_test", "normality_test")]
    outputs = [o for o in outputs if (o, RDF.type, None) in g]
    if not outputs:
        return
    test = URIRef(f"{statistic}/shapiro_wilk_test")
    g.add((test, RDF.type, STATO.shapiro_wilk_test))
    g.add((test, RDFS.label, Literal("shapiro wilk test", datatype=XSD.string)))
    g.add((test, OBI.has_specified_input, dataset))
    g.add((dataset, OBI.is_specified_input_of, test))
    for o in outputs:
        g.add((test, OBI.has_specified_output, o))
        g.add((o, OBI.is_specified_output_of, test))


def add_visualization(g: Graph, var_uri: URIRef, output: URIRef, output_class: URIRef, url: str) -> None:
    process = URIRef(f"{var_uri}/data_visualization_process")
    g.add((process, RDF.type, CMEO.data_visualization_process))
    g.add((var_uri, OBI.is_specified_input_of, process))
    g.add((process, OBI.has_specified_input, var_uri))
    g.add((output, RDF.type, output_class))
    g.add((process, OBI.has_specified_output, output))
    g.add((output, OBI.is_specified_output_of, process))
    g.add((output, CMEO.has_value, Literal(url, datatype=XSD.string)))


def add_part(g: Graph, whole: URIRef, part: URIRef, cls: URIRef, value_literal: Literal) -> None:
    g.add((part, RDF.type, cls))
    g.add((part, CMEO.has_value, value_literal))
    g.add((whole, RO.has_part, part))
    g.add((part, RO.is_part_of, whole))


def add_bar_chart(g: Graph, var_uri: URIRef, url, x_ticks, y_ticks) -> None:
    if url is None:
        return
    chart = URIRef(f"{var_uri}/bar_chart")
    add_visualization(g, var_uri, chart, OBCS.bar_chart, url)
    add_part(g, chart, URIRef(f"{chart}/x_axis"), CMEO.x_axis, Literal(x_ticks, datatype=XSD.string))
    add_part(g, chart, URIRef(f"{chart}/y_axis"), CMEO.y_axis, Literal(y_ticks, datatype=XSD.string))


def add_histogram(g: Graph, var_uri: URIRef, url, x_ticks, y_ticks) -> None:
    if url is None or x_ticks is None or y_ticks is None:
        return
    bin_edges = extract_tick_values(x_ticks)
    histogram = URIRef(f"{var_uri}/histogram")
    add_visualization(g, var_uri, histogram, IAO.histogram, url)
    add_part(g, histogram, URIRef(f"{histogram}/number_of_bins"), CMEO.number_of_bins,
             Literal(len(bin_edges) - 1, datatype=XSD.integer))
    edges = URIRef(f"{histogram}/bin_edges")
    g.add((edges, RDF.type, CMEO.bin_edges))
    g.add((edges, RDF.type, RDF.Seq))
    g.add((histogram, RO.has_part, edges))
    g.add((edges, RO.is_part_of, histogram))
    for i, edge in enumerate(bin_edges, start=1):
        g.add((edges, RDF[f"_{i}"], Literal(edge, datatype=XSD.float)))


def add_variable_eda(g: Graph, variables: dict[str, tuple[URIRef, URIRef]], eda_json_file_path: str) -> None:
    """EDA results per variable: an exploratory data analysis on the variable's dataset whose
    output statistic has the individual statistics as parts, plus a bar chart (categorical) or
    histogram (otherwise). Keys and variable names are matched case-insensitively."""
    with open(eda_json_file_path) as f:
        eda_data = {k.lower(): v for k, v in json.load(f).items()}
    for name, (var_uri, dataset) in variables.items():
        eda = {k.lower(): v for k, v in (eda_data.get(name) or {}).items()}
        if not eda:
            continue
        analysis, statistic = URIRef(f"{var_uri}/exploratory_data_analysis"), URIRef(f"{var_uri}/statistic")
        g.add((analysis, RDF.type, CMEO.exploratory_data_analysis))
        g.add((dataset, OBI.is_specified_input_of, analysis))
        g.add((analysis, OBI.has_specified_input, dataset))
        g.add((statistic, RDF.type, STATO.statistic))
        g.add((statistic, IAO.is_about, dataset))
        g.add((analysis, OBI.has_specified_output, statistic))
        g.add((statistic, OBI.is_specified_output_of, analysis))
        for keys, cls, suffix in COMMON_STATISTICS:
            add_statistic(g, statistic, eda_value(eda, keys), cls, suffix)

        eda_type = eda.get("type")
        if eda_type is None:
            continue
        url, x_ticks, y_ticks = eda.get("url"), eda.get("x-ticks"), eda.get("y-ticks")
        if "categorical" in eda_type.strip().lower():
            for keys, cls, suffix in CATEGORICAL_STATISTICS:
                add_statistic(g, statistic, eda_value(eda, keys), cls, suffix)
            add_statistic(g, var_uri, eda.get("chi-square test statistic"), STATO.chi_square_test_statistic,
                          "chi_square_test_value")
            add_bar_chart(g, var_uri, url, x_ticks, y_ticks)
        else:
            add_histogram(g, var_uri, url, x_ticks, y_ticks)
            for keys, cls, suffix in CONTINUOUS_STATISTICS:
                add_statistic(g, statistic, eda_value(eda, keys), cls, suffix)
            add_statistic(g, statistic, normality_p_value(eda.get("normality test")), STATO.normality_test,
                          "normality_test")
            add_shapiro_wilk_test(g, statistic, dataset)
