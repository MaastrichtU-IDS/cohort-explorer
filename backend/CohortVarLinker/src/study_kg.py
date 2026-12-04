"""Study metadata graph (CMEO) from studies_metadata.xlsx, sheet "Descriptions".

Two steps
  1. reshape: each sheet row becomes tidy records (one per study, person role, criterion
     item, intervention, ...). Only data cleaning happens here.
  2. build: the records become CMEO triples, all in the named graph
     https://w3id.org/CMEO/graph/studies_metadata

Cell conventions: ";" separates list items; line breaks are wrapped text. Language,
dataset format and population location are kept as one value each. Empty cells, cells
with only spaces and "not applicable" produce no triples.

Properties used below
  has value STATO_0000129, has part BFO_0000051, part of BFO_0000050, is about IAO_0000136,
  executes STATO_0000102, has time stamp IAO_0000581, has role RO_0000087, role of RO_0000081,
  has characteristic RO_0000053, characteristic of RO_0000052, has member RO_0002351,
  member of RO_0002350, has input RO_0002233, has output RO_0002234, has participant RO_0000057
"""
from __future__ import annotations

import re
import urllib.parse
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

from SPARQLWrapper import SPARQLWrapper,TURTLE
from rdflib import Dataset, Namespace, RDF, URIRef, Literal, RDFS, DC, XSD
import pandas as pd
from .utils import (
    init_graph,
    OntologyNamespaces,
    normalize_text,
    save_graph_to_trig_file,
    check_triple_exists,
    extract_age_range,
    create_code_uri,
    insert_graph_into_named_graph,
    study_design_class,
    term_iri,
    DUO_TERMS,
)
from .config import settings

SHEET = "Descriptions"
GRAPH_IRI = "https://w3id.org/CMEO/graph/studies_metadata"
CMEO_BASE = "https://w3id.org/CMEO/"
OBO = Namespace("http://purl.obolibrary.org/obo/")
SIO = Namespace("http://semanticscience.org/resource/")


# ---- cell helpers -------------------------------------------------------------------
def clean(value) -> str | None:
    """Cell text without surrounding whitespace (non-breaking spaces included), or None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def lower(value) -> str | None:
    text = clean(value)
    return text.lower() if text else None


def items(value, sep: str = ";") -> list[str]:
    """List cell split on `sep`, items stripped, empty items dropped."""
    text = clean(value)
    return [x.strip() for x in text.split(sep) if x.strip()] if text else []


def key(value) -> str | None:
    """IRI path segment as normalize_text builds it, not yet percent-encoded."""
    text = clean(value)
    return urllib.parse.unquote(normalize_text(text)) if text else None


MONTH_YEAR = re.compile(r"(january|february|march|april|may|june|july|august|"
                        r"september|october|november|december) \d{4}", re.I)


def parse_date(value) -> tuple[str | None, str | None]:
    """(kind, lexical value) for a start or end date cell; (None, None) if unparsed.
    A bare year -> xsd:gYear, "January 2008" -> xsd:gYearMonth, a date -> xsd:dateTime."""
    text = clean(value)
    if not text:
        return None, None
    if re.fullmatch(r"\d{4}", text):
        return "year", text
    if MONTH_YEAR.fullmatch(text):
        return "year_month", datetime.strptime(text, "%B %Y").strftime("%Y-%m")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d.%m.%Y"):
        try:
            return "datetime", datetime.strptime(text, fmt).strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            pass
    return None, None


DATE_TYPE = {"year": XSD.gYear, "year_month": XSD.gYearMonth, "datetime": XSD.dateTime}


# ---- 1. reshape the sheet into tidy records -------------------------------------------
def read_descriptions(xlsx_path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name=SHEET, dtype=str)
    df.columns = [re.sub(r"\s+", " ", str(c).strip().lower()) for c in df.columns]
    df = df[df["study name"].map(clean).notna()].copy()
    df["sid"] = df["study name"].map(key)
    return df


def reshape(df: pd.DataFrame) -> tuple[dict[str, list[dict]], list[str]]:
    """Tidy records per table, plus warnings about cells that were left out."""
    t: dict[str, list[dict]] = {name: [] for name in (
        "study", "timing", "person_role", "morbidity", "criterion", "age_criterion", "arm", "membership")}
    warnings = []
    design_slug_of = {}
    criterion_cols = [c for c in df.columns if c.endswith("criterion")]

    for r in df.to_dict(orient="records"):
        sid = r["sid"]
        design = clean(r.get("study design"))
        design_slug = key(design) or "study_design"
        design_slug_of[sid] = design_slug
        ongoing = lower(r.get("ongoing"))
        t["study"].append({
            "sid": sid,
            "study_identifier": lower(r["study name"]),
            "design_slug": design_slug,
            "design_value": key(design),                 # slug, as before: observational_design
            "design_class": study_design_class(design or ""),
            "study_type": lower(r.get("study type")),
            "objective": lower(r.get("study objective")),
            "institute": clean(r.get("institute")),
            "n_participants": clean(r.get("number of participants")),
            "dataset_format": lower(r.get("dataset format")),
            "language": lower(r.get("language")),
            "duration": lower(r.get("duration of observation")),
            "ongoing": None if not ongoing else ("true" if ongoing == "yes" else "false"),
            "data_collection_frequency": clean(r.get("frequency of data collection")),
            "mixed_sex": clean(r.get("mixed sex")),
            "age_distribution": clean(r.get("age distribution")),
            "location": clean(r.get("population location")),
            "primary_outcome": lower(r.get("primary outcome specification")),
            "secondary_outcome": lower(r.get("secondary outcome specification")),
        })

        for slot, column, cls in (("start_time", "start date", "CMEO_0000074"),
                                  ("end_time", "end date", "CMEO_0000075")):
            if not clean(r.get(column)):
                continue
            kind, value = parse_date(r.get(column))
            if kind is None:
                warnings.append(f"{sid}: {column} {clean(r.get(column))!r} is not a date; left out")
                continue
            t["timing"].append({"sid": sid, "slot": slot, "slot_class": OBO[cls], "kind": kind, "value": value})

        # person i in the name cell gets email i in the email cell. The explorer sheet's newer
        # columns ("data provider", "pi") win; the older ones are the fallback.
        for role_slug, role_class, names_cols, emails_cols in (
                ("study_contact_person_role", OBO.OBI_0001687, ("data provider", "study contact person"),
                 ("data provider email address", "study contact person email address")),
                ("administrator_role", SIO.SIO_000726, ("pi", "administrator"),
                 ("pi email address", "administrator email address"))):
            names_col = next((c for c in names_cols if clean(r.get(c))), names_cols[-1])
            emails_col = emails_cols[names_cols.index(names_col)]
            names, emails = items(r.get(names_col)), items(r.get(emails_col))
            if names and len(names) != len(emails):
                warnings.append(f"{sid}: {role_slug} has {len(names)} name(s) and {len(emails)} email(s)")
            for name, email in zip_longest(names, emails):
                if name:
                    t["person_role"].append({"sid": sid, "institute": clean(r.get("institute")),
                                             "role_slug": role_slug, "role_class": role_class,
                                             "person_name": name, "person_slug": key(name), "email": email})

        for morbidity in items(lower(r.get("morbidity"))):
            t["morbidity"].append({"sid": sid, "morbidity": morbidity, "morbidity_slug": key(morbidity)})

        for column in criterion_cols:
            slug = key(column)
            if slug == "age_group_inclusion_criterion":
                value = clean(r.get(column))
                if value and value.lower() != "not applicable":
                    low, high = extract_age_range(value) or (None, None)
                    t["age_criterion"].append({
                        "sid": sid, "value": value,
                        "min_age": None if low is None else str(float(low)),
                        "max_age": None if high is None else str(float(high))})
                continue
            values = [v for v in items(lower(r.get(column))) if v != "not applicable"]
            for n, value in enumerate(values, start=1):
                t["criterion"].append({
                    "sid": sid, "column": column, "slug": slug,
                    "criterion_class": term_iri(slug, warn=False),
                    "parent_slug": "inclusion_criterion" if column.endswith("inclusion criterion") else "exclusion_criterion",
                    "item_no": n, "value": value})

        for arm_slug, cls, label, column in (("intervention", "CMEO_0000072", "intervention specification", "interventions"),
                                             ("comparator", "CMEO_0000071", "comparator specification", "comparator")):
            for n, value in enumerate(items(r.get(column)), start=1):
                t["arm"].append({"sid": sid, "design_slug": design_slug, "arm_slug": arm_slug,
                                 "arm_class": OBO[cls], "label": label, "item_no": n, "value": value})

        for parent in items(lower(r.get("part of study"))):
            t["membership"].append({"sid": sid, "design_slug": design_slug, "parent_sid": key(parent)})

    # the child's design is part of the parent's actual design; unknown parents are dropped
    for m in t["membership"]:
        m["parent_design_slug"] = design_slug_of.get(m["parent_sid"])
    t["membership"] = [m for m in t["membership"] if m["parent_design_slug"]]
    pairs = {(m["sid"], m["parent_sid"]) for m in t["membership"]}
    for a, b in sorted(pairs):
        if a < b and (b, a) in pairs:
            warnings.append(f"'{a}' and '{b}' are each listed as part of the other; parthood is "
                            f"antisymmetric, so list a common parent study instead")
    return t, warnings


# ---- 2. build the triples -------------------------------------------------------------
def node(*parts) -> URIRef:
    """cmeo:<part>/<part>/... with each part percent-encoded."""
    return URIRef(CMEO_BASE + "/".join(urllib.parse.quote(str(p), safe="") for p in parts))


def build_graph(t: dict[str, list[dict]]) -> Dataset:
    ds = Dataset()
    g = ds.graph(URIRef(GRAPH_IRI))
    S = lambda v: Literal(v, datatype=XSD.string)
    HAS_VALUE, HAS_PART, PART_OF, IS_ABOUT = OBO.STATO_0000129, OBO.BFO_0000051, OBO.BFO_0000050, OBO.IAO_0000136

    def typed(s, cls, label=None, value=None, datatype=XSD.string):
        g.add((s, RDF.type, cls))
        if label:
            g.add((s, RDFS.label, S(label)))
        if value is not None:
            g.add((s, HAS_VALUE, Literal(value, datatype=datatype)))

    for r in t["study"]:
        sid = r["sid"]
        sde, design = node(sid, "study_design_execution"), node(sid, r["design_slug"])
        protocol = node(sid, r["design_slug"], "protocol")
        varspec, eligibility = node(sid, "study_design_variable_specification"), node(sid, "eligibility_criterion")
        inclusion, exclusion = node(sid, "inclusion_criterion"), node(sid, "exclusion_criterion")
        timeline, outcome = node(sid, "timeline_specification"), node(sid, "outcome_specification")
        population_in, population_out = node(sid, "input_population"), node(sid, "output_population")

        # study design execution, design and protocol
        typed(sde, OBO.OBI_0000471)
        g.add((sde, DC.identifier, S(r["study_identifier"])))
        g.add((sde, OBO.STATO_0000102, design))
        if r["language"]:
            g.add((sde, DC.language, S(r["language"])))
        typed(design, r["design_class"], value=r["design_value"])
        g.add((design, DC.identifier, S(sid)))
        g.add((design, HAS_PART, protocol))
        typed(protocol, OBO.OBI_0000272)
        g.add((protocol, PART_OF, design))
        for part in (varspec, eligibility, timeline, outcome):
            g.add((protocol, HAS_PART, part))
        if r["study_type"]:
            descriptor = node(sid, "descriptor")
            typed(descriptor, SIO.SIO_000133, label=r["study_type"])
            g.add((design, IS_ABOUT, descriptor))

        # protocol parts
        typed(varspec, OBO.CMEO_0000062, label="study design variable specification")
        if r["dataset_format"]:
            data_format = node(sid, "data_format_specification")
            typed(data_format, OBO.IAO_0000098, "data format specification", r["dataset_format"])
            g.add((varspec, DC.format, data_format))
        if r["objective"]:
            objective = node(sid, "objective_specification")
            typed(objective, OBO.IAO_0000005, "objective specification", r["objective"])
            g.add((protocol, HAS_PART, objective))
        if r["n_participants"]:
            participants = node(sid, "number_of_participants")
            typed(participants, OBO.STATO_0000088, "number of participants", r["n_participants"])
            g.add((participants, PART_OF, protocol))
            g.add((protocol, HAS_PART, participants))
        typed(timeline, OBO.CMEO_0000061, value=r["data_collection_frequency"])
        typed(outcome, OBO.CMEO_0000063, label="outcome specification")
        for field, slug, cls, label in (("primary_outcome", "primary_outcome_specification", OBO.CMEO_0000064, "primary outcome specification"),
                                        ("secondary_outcome", "secondary_outcome_specification", OBO.CMEO_0000065, "secondary outcome specification")):
            if r[field]:
                typed(node(sid, slug), cls, label, r[field])
                g.add((outcome, HAS_PART, node(sid, slug)))

        # execution: duration, status, institute
        if r["duration"]:
            duration = node(sid, "study_design_execution", "duration_of_observation")
            typed(duration, OBO.CMEO_0000081, value=r["duration"])
            g.add((duration, IS_ABOUT, sde))
        if r["ongoing"]:
            ongoing = node(sid, "ongoing")
            typed(ongoing, SIO.SIO_000035, value=r["ongoing"], datatype=XSD.boolean)
            g.add((ongoing, IS_ABOUT, sde))
        if r["institute"]:
            typed(node(sid, "institute"), OBO.OBI_0000245, value=r["institute"])
            g.add((sde, OBO.RO_0000057, node(sid, "institute")))

        # eligibility and population
        typed(eligibility, OBO.OBI_0500026)
        typed(inclusion, OBO.OBI_0500027)
        typed(exclusion, OBO.OBI_0500028)
        for part in (inclusion, exclusion):
            g.add((eligibility, HAS_PART, part))
            g.add((part, PART_OF, eligibility))
        enrollment = node(sid, "human_subject_enrollment")
        typed(enrollment, OBO.OBI_0600004)
        g.add((enrollment, OBO.STATO_0000102, eligibility))
        g.add((enrollment, OBO.RO_0002233, population_in))
        g.add((enrollment, OBO.RO_0002234, population_out))
        typed(population_in, OBO.OBI_0000181)
        typed(population_out, OBO.OBI_0000181)
        if r["mixed_sex"]:
            typed(node(sid, "mixed_sex"), OBO.PATO_0001338, "mixed sex", r["mixed_sex"])
            g.add((population_out, OBO.RO_0000053, node(sid, "mixed_sex")))
        if r["age_distribution"]:
            age_distribution = node(sid, "age_distribution")
            typed(age_distribution, OBO.CMEO_0000090, "age distribution", r["age_distribution"])
            g.add((age_distribution, IS_ABOUT, population_out))
        if r["location"]:
            site = node(sid, "output_population", "site")
            typed(site, OBO.BFO_0000029, value=r["location"])
            g.add((site, IS_ABOUT, population_out))

    for r in t["timing"]:
        stamp = node(r["sid"], "study_design_execution", r["slot"])
        g.add((node(r["sid"], "study_design_execution"), OBO.IAO_0000581, stamp))
        typed(stamp, r["slot_class"], value=r["value"], datatype=DATE_TYPE[r["kind"]])

    for r in t["person_role"]:
        sid = r["sid"]
        person, role = node(sid, r["person_slug"]), node(sid, r["person_slug"], r["role_slug"])
        typed(person, OBO.NCBITaxon_9606, value=r["person_name"])
        g.add((person, OBO.RO_0000087, role))
        typed(role, r["role_class"], value=r["person_name"])
        g.add((role, OBO.RO_0000081, person))
        if r["email"]:
            email = node(sid, r["person_slug"], "email_address")
            typed(email, OBO.IAO_0000429, value=r["email"])
            g.add((email, IS_ABOUT, person))
        if r["institute"]:
            g.add((person, OBO.RO_0002350, node(sid, "institute")))
            g.add((node(sid, "institute"), OBO.RO_0002351, person))

    for r in t["morbidity"]:
        population_out = node(r["sid"], "output_population")
        morbidity = node(r["sid"], "output_population", "morbidity", r["morbidity_slug"])
        typed(morbidity, OBO.PATO_0001415, r["morbidity"], r["morbidity"])
        g.add((morbidity, OBO.RO_0000052, population_out))
        g.add((population_out, OBO.RO_0000053, morbidity))

    for r in t["criterion"]:
        criterion, parent = node(r["sid"], r["slug"], r["item_no"]), node(r["sid"], r["parent_slug"])
        typed(criterion, r["criterion_class"], r["column"], r["value"])
        g.add((criterion, PART_OF, parent))
        g.add((parent, HAS_PART, criterion))

    for r in t["age_criterion"]:
        age_group, inclusion = node(r["sid"], "age_group_inclusion_criterion"), node(r["sid"], "inclusion_criterion")
        typed(age_group, OBO.OBI_0002555, "age group inclusion criterion", r["value"])
        g.add((age_group, PART_OF, inclusion))
        g.add((inclusion, HAS_PART, age_group))
        for field, slug, cls in (("min_age", "minimum_age_value_specification", OBO.OBI_0002556),
                                 ("max_age", "maximum_age_value_specification", OBO.OBI_0002557)):
            if r[field] is not None:
                bound = node(r["sid"], "age_group_inclusion_criterion", slug)
                typed(bound, cls, value=r[field], datatype=XSD.float)
                g.add((age_group, HAS_PART, bound))

    for r in t["arm"]:
        arm = node(r["sid"], r["arm_slug"], r["item_no"])
        typed(arm, r["arm_class"], r["label"], r["value"])
        g.add((node(r["sid"], r["design_slug"], "protocol"), HAS_PART, arm))

    for r in t["membership"]:                        # a sub-study's design is part of its parent's design
        child, parent = node(r["sid"], r["design_slug"]), node(r["parent_sid"], r["parent_design_slug"])
        g.add((child, PART_OF, parent))
        g.add((parent, HAS_PART, child))
    return ds


def generate_studies_kg(filepath: str | Path, verbose: bool = True) -> Dataset:
    """Study metadata graph for every study in the sheet, in the studies_metadata named graph."""
    tables, warnings = reshape(read_descriptions(filepath))
    if verbose:
        for w in warnings:
            print(f"[study_kg] {w}")
    return build_graph(tables)


def reconstruct_metadata_graph(graph_uri, metadata_graph_path) -> None:
    """
    Query the entire contents of a named graph from a SPARQL endpoint using a CONSTRUCT query.
    
    :param endpoint_url: URL of the SPARQL endpoint
    :param graph_uri: URI of the named graph to query
    :return: RDF data in TRiG format as a string, or None if an error occurs
    """
    # Initialize SPARQLWrapper with the endpoint URL
    sparql = SPARQLWrapper(settings.query_endpoint)
    # Prepare the CONSTRUCT query to retrieve all triples from the specified graph
    construct_query = f"""
        CONSTRUCT {{
            ?s ?p ?o .
        }}
        WHERE {{
            GRAPH <{graph_uri}> {{
                ?s ?p ?o .
            }}
        }}
    """
    sparql.setQuery(construct_query)
    
    # Request a specific return format; while TRiG is ideal, some endpoints may not support it directly.
    # If direct TRiG support is not available, you can retrieve in Turtle and convert externally.
    # For this example, we'll set the return format to Turtle and handle accordingly.
    sparql.setReturnFormat(TURTLE)
    
    try:
        # Execute the query and retrieve the result
        turtle_data_bytes = sparql.query().convert()
        g = init_graph()
        turtle_data = turtle_data_bytes.decode('utf-8') if isinstance(turtle_data_bytes, bytes) else turtle_data_bytes
        g.parse(data=turtle_data, format="turtle")
        # result_data is in RDFLib Graph format when using TURTLE return format
        save_graph_to_trig_file(g, metadata_graph_path)
    except Exception as e:
        return e
        # print(f"Error querying the graph: {e}") 

# def reconstruct_metadata_graph(graph_uri, metadata_graph_path):
#     """
#     Retrieves the entire contents of a named graph from GraphDB using the Graph Store Protocol.
#     Saves the result as a TRiG file.

#     :param repository_id: GraphDB repository ID
#     :param graph_uri: URI of the named graph to query
#     :param metadata_graph_path: Path to save the exported graph in TriG format
#     """
    
#     # print(f"Retrieving named graph from: {graph_uri}")

#     headers = {"Accept": "application/trig"}  # Request TriG format

#     try:
#         # Send GET request to retrieve the graph
#         response = requests.get(graph_uri, headers=headers, timeout=300)

#         if response.status_code == 200:
#             # print(f"Successfully retrieved RDF data from {graph_uri}")

#             # Parse the RDF data using rdflib
#             g = rdflib.Graph()
#             g.parse(data=response.text, format="trig")

#             # Save the RDF graph as a .trig file
#             with open(metadata_graph_path, "w", encoding="utf-8") as trig_file:
#                 trig_file.write(response.text)

#             # print(f"Saved RDF data to {metadata_graph_path}")
#             return True
#         else:
#             # print(f"Failed to retrieve graph: {response.status_code}, {response.text}")
#             return False

#     except Exception as e:
#         # print(f"Error querying the graph: {e}")
#         return False



def add_data_access_spec(study_name:str,  data_policy:list[str], data_modifier:list[str], disease_concept_code:str=None, disease_concept_label:str=None, disease_concept_omop_id:str =None, study_metadata_graph_file_path=None) -> None:
    """Add DUO data use permissions and modifiers for a study that is already in the metadata graph."""
    study_uri = URIRef(OntologyNamespaces.CMEO.value + normalize_text(study_name))
    study_design_execution_uri = URIRef(study_uri + "/study_design_execution")
    metadata_graph = "https://w3id.org/CMEO/graph/studies_metadata"
    if not check_triple_exists(metadata_graph, study_design_execution_uri, RDF.type, OntologyNamespaces.OBI.value.study_design_execution):
        return None
    add_data_use_permissions(study_uri, study_design_execution_uri, metadata_graph, data_policy, data_modifier, disease_concept_code, disease_concept_label, disease_concept_omop_id, study_metadata_graph_file_path)


def add_data_use_permissions(study_uri:URIRef, study_design_execution_uri: URIRef, metadata_graph: str, data_policy:list[str], data_modifier:list[str], disease_concept_code:str=None, disease_concept_label:str=None, disease_concept_omop_id:str =None, study_metadata_graph_file_path=None) -> None:
    """DUO data use permissions and modifiers are data items (IAO_0000027), so each one is linked
    directly to the study it applies to with IAO 'is about'; no assignment process node is created."""
    g = init_graph()
    graph = URIRef(metadata_graph)
    for policy in data_policy:
        policy = policy.strip().lower()
        policy_uri = URIRef(f"{study_uri}/data_use_permission/{normalize_text(policy)}")
        g.add((policy_uri, RDF.type, OntologyNamespaces.DUO.value.data_use_permission, graph))
        if policy in DUO_TERMS:
            g.add((policy_uri, RDF.type, URIRef(DUO_TERMS[policy]), graph))
        g.add((policy_uri, RDFS.label, Literal(policy, datatype=XSD.string), graph))
        g.add((policy_uri, OntologyNamespaces.IAO.value.is_about, study_design_execution_uri, graph))

        if policy == "disease specific research" and disease_concept_code and disease_concept_label:
            disease_concept_uri = create_code_uri(disease_concept_code, study_uri)
            g.add((policy_uri, OntologyNamespaces.IAO.value.is_about, disease_concept_uri, graph))
            g.add((disease_concept_uri, RDFS.label, Literal(disease_concept_label, datatype=XSD.string), graph))
            g.add((disease_concept_uri, OntologyNamespaces.CMEO.value.has_value, Literal(disease_concept_code, datatype=XSD.string), graph))
            if disease_concept_omop_id:
                g.add((disease_concept_uri, OntologyNamespaces.IAO.value.denotes, Literal(disease_concept_omop_id, datatype=XSD.string), graph))
    for modifier in data_modifier:
        modifier = modifier.strip().lower()
        modifier_uri = URIRef(f"{study_uri}/data_use_modifier/{normalize_text(modifier)}")
        g.add((modifier_uri, RDF.type, OntologyNamespaces.DUO.value.data_use_modifier, graph))
        if modifier in DUO_TERMS:
            g.add((modifier_uri, RDF.type, URIRef(DUO_TERMS[modifier]), graph))
        g.add((modifier_uri, RDFS.label, Literal(modifier, datatype=XSD.string), graph))
        g.add((modifier_uri, OntologyNamespaces.IAO.value.is_about, study_design_execution_uri, graph))
    insert_graph_into_named_graph(g, metadata_graph, chunk_size=500)
    # get all graph from triple store and save it as trig file
    reconstruct_metadata_graph(graph_uri=metadata_graph, metadata_graph_path=study_metadata_graph_file_path)
        
