
import os
import re
import glob
import uuid
import threading
import pandas as pd
from typing import Any, List, Dict, Tuple
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    VectorParams
)
import numpy as np
from .fuzz_match import FuzzyMatcher
from .data_model import MappingType, EmbeddingType 
from .config import settings
from .utils import (
    load_dictionary,
    get_embedding_model, 
    clean_label_remove_temporal_context,
    split_categories
)

# Thread lock for Qdrant client (httpx is not thread-safe)
_qdrant_lock = threading.Lock()
_embed_cache: Dict[str, Any] = {}


def load_vectordb(collection_name:str, vectordb_path: str ="komal.qdrant.137.120.31.148.nip.io",  recreate: bool = False, model_name: str = "biolord") -> tuple[Any, Any]:
    """
    Initialize the embedding model and Qdrant vector database.
    Connects to Qdrant at the provided host (e.g., 'localhost').
    
    If recreate is True, the collection is deleted (if it exists) and then created.
    Otherwise, if the collection does not exist, it is created.
    """
    # print("📥 Loading embedding model")

    embedding_model, embedding_size = get_embedding_model(model_name=model_name)
    vectordb = QdrantClient(host=vectordb_path, port=6333, timeout=240)

    def _create():
        vectordb.create_collection(
            collection_name=collection_name,
            vectors_config=_vectors_config(embedding_size),
            hnsw_config=models.HnswConfigDiff(m=32, ef_construct=200, full_scan_threshold=10000),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=100),
        )

    try:
        if recreate:
            vectordb.delete_collection(collection_name)
            _create()
    except Exception:
        _create()
    if recreate:
        _clear_collection_caches(collection_name)
    return vectordb, embedding_model


# ── Named vectors: "text" (one vector per point) and "parts" (one vector per
# label / concept / context item, MaxSim). OEH/OEC variable search scores
# "parts" with symmetric MaxSim; categories and NE/ED use "text". ─────────
TEXT_VECTOR = "text"
PARTS_VECTOR = "parts"
_has_parts_cache: Dict[str, bool] = {}
_parts_pool_cache: Dict[Tuple[str, str], List[Any]] = {}


def _vectors_config(size: int) -> Dict[str, VectorParams]:
    return {
        TEXT_VECTOR: VectorParams(size=size, distance=Distance.COSINE),
        PARTS_VECTOR: VectorParams(
            size=size, distance=Distance.COSINE,
            multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM)),
    }


def _clear_collection_caches(collection_name: str) -> None:
    _has_parts_cache.pop(collection_name, None)
    for k in [k for k in _parts_pool_cache if k[0] == collection_name]:
        del _parts_pool_cache[k]


def _has_parts(vectordb, collection_name: str) -> bool:
    """True for collections built with named text/parts vectors; older collections
    have one unnamed vector and keep the single-vector search."""
    if collection_name not in _has_parts_cache:
        with _qdrant_lock:
            vecs = vectordb.get_collection(collection_name).config.params.vectors
        _has_parts_cache[collection_name] = isinstance(vecs, dict) and PARTS_VECTOR in vecs
    return _has_parts_cache[collection_name]

   

def extract_field_values(row: Dict[str, Any], *field_names: str) -> List[str]:
    """
    Extract pipe-separated values from CSV fields, trying alternatives in order.
    Returns a list of stripped, lowercase values.
    
    Args:
        row: Dictionary from CSV row
        field_names: Field names to try in order (uses first one that has data)
    
    Returns:
        List of extracted values, empty list if none found
    """
    row_lower = {k.lower(): v for k, v in row.items()}
    
    for field_name in field_names:
        if field_name is None:
                continue
        field_key = field_name.lower()
        value = row_lower.get(field_key, '')
        
        if pd.notna(value) and isinstance(value, str):
            value = value.strip().lower()
            if value and value != '':
                return [v.strip() for v in value.split("|") if v.strip()]
    
    return []


# Trailing visit stamps the shared cleaner leaves ("... follow-up", "dose digoxin baseline",
# "... visit month 12", "... (visit 1)"). "from/before/since/to/after baseline" is kept.
_TRAILING_TEMPORAL_RE = re.compile(
    r"(?:\s*[-,]?\s*(?:follow[-\s]*up"
    r"|(?<!from )(?<!before )(?<!since )(?<!to )(?<!after )baseline"
    r"|visit\s+month\s*\d+"
    r"|\(visit\s*\d+(?:\s*\(\d+\))?\)))+\s*$",
    re.IGNORECASE,
)
_TEMPORAL_ONLY_RE = re.compile(r"^[\d\s]*(?:months?|years?|weeks?|days?)?\s*$", re.IGNORECASE)


def clean_label_for_embedding(label: str) -> str:
    """Label for embedding text: shared temporal cleaner plus trailing visit stamps.
    Kept separate from clean_label_remove_temporal_context, which also feeds LLM prompts."""
    s = clean_label_remove_temporal_context(label.strip().lower() if isinstance(label, str) else "")
    t = _TRAILING_TEMPORAL_RE.sub("", s).strip(" ,;-")
    return s if _TEMPORAL_ONLY_RE.match(t) else t


def embedding_text(parts: List[str]) -> str:
    """One text builder for index and query: split '|' lists, drop quotes,
    lowercase, lemma dedup, join with spaces."""
    flat = []
    for p in parts:
        if p is None or (not isinstance(p, str) and pd.isna(p)):
            continue
        flat.extend(str(p).split("|"))
    flat = [x.strip().strip('"').strip().lower() for x in flat]
    return " ".join(FuzzyMatcher._deduplicate_parts(parts=[x for x in flat if x], threshold=0.8))


def embedding_parts(parts: List[str]) -> List[str]:
    """Parts for MaxSim, built the same way on index and query side: split '|'
    lists, drop quotes, lowercase, drop exact repeats (kept in order)."""
    flat = []
    for p in parts:
        if p is None or (not isinstance(p, str) and pd.isna(p)):
            continue
        flat.extend(str(p).split("|"))
    flat = [x.strip().strip('"').strip().lower() for x in flat]
    return list(dict.fromkeys(x for x in flat if x))


def symmetric_maxsim(q: np.ndarray, d: np.ndarray) -> float:
    """Mean of best matches in both directions, for L2-normalised rows; one part
    on each side reduces to cosine."""
    s = q @ d.T
    return 0.5 * (float(s.max(axis=1).mean()) + float(s.max(axis=0).mean()))


def get_csv_text(row: Dict[str, Any], embedding_mode: str = EmbeddingType.ED.value) -> Tuple[List[str], List[str]]:
    """
    Generate embedding text from CSV row based on embedding mode.
    
    Args:
        row: Dictionary from CSV row
        embedding_mode: One of EmbeddingType (ED, EC, EH)
    
    Returns:
        Tuple of (embedding_text, category_labels_list)
    """
    parts = []
    row = {k.lower(): v for k, v in row.items()}

    var_label = row.get('variable label', row.get('variable name', '')).strip().lower() 
    var_label = clean_label_remove_temporal_context(var_label)
    var_concept = row.get('variable concept name', '').strip().lower() if pd.notna(row.get('variable concept name', '')) else None
    additional_context = row.get('additional context concept name', '').strip().lower() if pd.notna(row.get('additional context concept name', '')) else None
    
    # Extract categories as list (not just a set)
    categories_list = extract_field_values(row, 'categorical value concept name', None)

    # EH/EC: raw parts; embedding_text() cleans, splits context lists and dedups,
    # the same way NeuroSymbolicMatcher._vector_query builds the query.
    embed_label = clean_label_for_embedding(row.get('variable label', row.get('variable name', '')))
    if embedding_mode == EmbeddingType.EH.value:
        parts = [embed_label, var_concept, additional_context]

    elif embedding_mode == EmbeddingType.EC.value:
        if var_concept and str(var_concept).strip():
            parts = [var_concept, additional_context]
        else:
            parts = [embed_label]
                
    elif embedding_mode == EmbeddingType.ED.value:
        if var_label and str(var_label).strip():
            parts.append(var_label.strip())
         
    
    parts = [p for p in parts if p and str(p).strip()]
    return parts, categories_list




def _prepare_var_metadata(row: Dict[str, Any], study_name: str) -> Dict[str, Any]:
    """
    Prepare metadata dictionary from CSV row.
    Separates string and integer fields.
    """
    row_lower = {k.lower(): v for k, v in row.items()}
    
    var_data_int = {
        k.lower().strip().replace(" ", "_"): int(v) 
        for k, v in row_lower.items() 
        if isinstance(v, (int, float)) and (isinstance(v, int) or v.is_integer())
    }
    
    var_data_str = {
        k.lower().strip().replace(" ", "_"): str(v).lower().strip() 
        for k, v in row_lower.items() 
        if isinstance(v, str)
    }
    
    var_data = {**var_data_str, **var_data_int}
    var_data["study_name"] = study_name
    
    return var_data


def insert_in_db(vectordb, embedding_model, points, collection_name):
    valid_points = [(p, p["text"]) for p in points if p.get("text")]
    if not valid_points:
        # print("⚠️ No valid points to insert")
        return

    # Batch encode all texts in one forward pass
    texts = [text for _, text in valid_points]
    vectors = embedding_model.embed_batch(texts, is_query=False)  # corpus side

    named = _has_parts(vectordb, collection_name)
    part_vec = {}
    if named:   # one forward pass for every distinct part string
        uniq = sorted({x for p, t in valid_points for x in (p.get("parts") or [t])})
        part_vec = dict(zip(uniq, embedding_model.embed_batch(uniq, is_query=False)))

    point_structs = []
    for (point, text), vector in zip(valid_points, vectors):
        if named:
            vec = {TEXT_VECTOR: vector.tolist(),
                   PARTS_VECTOR: [part_vec[x].tolist() for x in (point.get("parts") or [text])]}
        else:
            vec = vector.tolist()
        point_structs.append(PointStruct(
            id=point.get("id", abs(hash(point["text"])) % (10**8)),
            vector=vec,
            payload=point.get("metadata", {}),
        ))

    vectordb.upsert(collection_name=collection_name, wait=True, points=point_structs)
    # print(f"✔ Inserted {len(point_structs)} points into Qdrant")

def _cache_key(model_name: str, text: str) -> str:
    return f"{model_name}::{text}"


def _composite_concept_key(row: Dict[str, Any], text: str,
                           embedding_mode: str) -> str:
    """Dedup key preserving compositional identity.
    
    Same base OMOP + same additional context = same concept (collapse visits).
    Same base OMOP + different context = different concepts (keep separate).
    NE mode: cleaned label text is the identity.
    """
    if embedding_mode == EmbeddingType.ED.value:
        return text

    omop_id = str(row.get('variable omop id', '')).strip()
    ctx_raw = row.get('additional context omop id', '')
    if pd.notna(ctx_raw) and str(ctx_raw).strip():
        ctx_ids = sorted(s.strip() for s in str(ctx_raw).split('|') if s.strip())
    else:
        ctx_ids = []
    return f"{omop_id}||{'|'.join(ctx_ids)}"


def _category_dedup_key(study_name: str, cat_label: str,
                        cat_omop_id: str, parent_concept_key: str) -> str:
    """Dedup key for category points: same category on same parent concept."""
    return f"{study_name}||cat||{parent_concept_key}||{cat_omop_id or cat_label}"


# ── Updated load_csv_points ──────────────────────────────────

def load_csv_points_dedup(csv_path: str, study_name: str = None,
                    embedding_mode: str = EmbeddingType.EC.value) -> List[Dict[str, Any]]:
    create_category_points = embedding_mode != EmbeddingType.ED.value
    df = load_dictionary(csv_path)
    df.columns = [col.lower() for col in df.columns]
    df = df.rename(columns={
        'variablename': 'variable name', 'variablelabel': 'variable label', 'visits': 'visit', 'units': 'unit'})

    # ── Phase 1: Group rows by composite concept key ──
    concept_groups = {}   # concept_key → accumulated data
    category_seen = {}    # cat_dedup_key → category point dict

    for index, row in enumerate(df.to_dict(orient="records")):
        if pd.isna(row.get('variable name', '')):
            continue
        parts, concept_categories = get_csv_text(row, embedding_mode=embedding_mode)
        if not parts:
            continue

        if embedding_mode == EmbeddingType.ED.value:
            text = " ".join(FuzzyMatcher._deduplicate_parts(parts=parts, threshold=0.8))
        else:
            text = embedding_text(parts)
        concept_key = _composite_concept_key(row, text, embedding_mode)
        visit = str(row.get('visit', row.get('visit_occurrence', ''))).strip().lower()
        var_name = str(row.get('variable name', '')).strip().lower()

        if concept_key not in concept_groups:
            var_data = _prepare_var_metadata(row, study_name)
            concept_val = str(row.get('variable omop id', row.get('variable name', '')))
            var_data['parent_variable_concept'] = (
                concept_val.lower().strip() if pd.notna(concept_val) else None)
            original_categories, category_labels = split_categories(
                row.get('categorical', None))
            var_data.pop('categorical', None)
            var_data['original_categories'] = "|".join(original_categories)
            var_data['original_categories_labels'] = "|".join(category_labels)

            concept_groups[concept_key] = {
                "text": text,
                "parts": [text] if embedding_mode == EmbeddingType.ED.value else embedding_parts(parts),
                "metadata": var_data,
                "visit": set(),
                "var_names": set(),
                "categories": concept_categories,
                "first_index": index,
                "name_visit_pairs": set(),
                "row": row,  # keep first row for category extraction
            }

        concept_groups[concept_key]["visit"].add(visit)
        concept_groups[concept_key]["var_names"].add(var_name)
        concept_groups[concept_key]["name_visit_pairs"].add((var_name, visit))
    # ── Phase 2: Build points ──
    points = []
    for ckey, group in concept_groups.items():
        point_id = str(uuid.uuid5(
            uuid.NAMESPACE_DNS, f"{study_name}_{group['first_index']}"))
        meta = group["metadata"]
        meta['parent_variable_id'] = point_id
        # Store representative variable_name (first alphabetically for determinism)
        # AND all names for reference

        pairs = sorted(group["name_visit_pairs"])          # sorts by name, then visit — keeps them bound
        sorted_names, sorted_visits = zip(*pairs) if pairs else ([], [])
      
        meta['variable_name']  = sorted_names[0]
        meta['variable_names'] = "|".join(sorted_names)
        meta['visit']          = "|".join(sorted_visits)

        points.append({
            "text": group["text"],
            "parts": group["parts"],
            "id": point_id,
            "metadata": {**meta, "is_category": 0, "point_type": "variable"},
        })

        # ── Category points: dedup across visits ──
        if create_category_points and group["categories"]:
            row = group["row"]
            cat_codes = extract_field_values(row, 'categorical value concept code')
            cat_omop_ids = extract_field_values(row, 'categorical value omop id')

            for idx, cat_label in enumerate(group["categories"]):
                cat_omop = cat_omop_ids[idx] if idx < len(cat_omop_ids) else None
                cat_dk = _category_dedup_key(study_name, cat_label, cat_omop, ckey)

                if cat_dk in category_seen:
                    continue  # already have this category for this concept

                cat_point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, cat_dk))
                cat_meta = meta.copy()
                cat_meta.update({
                    'is_category': 1,
                    'point_type': 'category',
                    'category_label': cat_label,
                    'category_code': cat_codes[idx] if idx < len(cat_codes) else None,
                    'category_omop_id': cat_omop,
                })
                cat_point = {"text": cat_label, "id": cat_point_id, "metadata": cat_meta}
                points.append(cat_point)
                category_seen[cat_dk] = True

    # print(f"📊 {len(points)} points from {csv_path} "
    #       f"(deduped from {len(df)} rows, "
    #       f"{len(concept_groups)} unique concepts, "
    #       f"{len(category_seen)} unique categories)")
    return points


def adaptive_retrieval(scores: np.ndarray, tau: float = 0.45, alpha: float = settings.ADAPTIVE_ALPHA,
                       decimals: int = 3) -> int:
    """
    Floor: tau_eff = max(tau, alpha * top_score). tau is the absolute lower
    bound; alpha * top_score drops hits that are much weaker than the best
    one. With alpha = 0.7 and a top score of 0.9, hits below 0.63 are dropped
    even though they clear tau = 0.5. With a top score of 0.7, alpha * top is
    0.49 and tau decides.

    Gap: cut at the first gap between neighbouring score levels that is more
    than twice the median gap. The result is min(gap cut, hits above the floor).

    Gaps are taken between distinct score levels (rounded to `decimals`), and
    every hit tied with the cut level is kept. Gaps between hits tied on
    score are 0: enough of them made the median gap 0, so any drop counted
    as significant and only the top hit was kept, and a cut could split hits
    with the same score.
    """
    n = scores.size
    if n == 0:
        return 0
    top = float(scores[0])
    tau_eff = max(tau, alpha * top)
    k_floor = int(np.searchsorted(-scores, -tau_eff, side="right"))
    if k_floor < 2:
        return k_floor
    rounded = np.round(scores, decimals)
    levels = np.unique(rounded)[::-1]          # distinct scores, high -> low
    if levels.size < 2:
        return k_floor
    diffs = levels[:-1] - levels[1:]
    median_gap = float(np.median(diffs))
    significant = diffs > 2 * median_gap   # 2× tunable
    if not significant.any():
        return k_floor
    cut_level = levels[int(np.argmax(significant))]
    k_gap = int(np.sum(rounded >= cut_level))  # keep every hit tied with the cut level
    return min(k_gap, k_floor)

class _Hit:
    __slots__ = ("score", "payload")

    def __init__(self, score, payload):
        self.score, self.payload = score, payload


def _parts_pool(vectordb, collection_name: str, study: str):
    """(payloads, part matrices) of a study's variable points, read once per collection."""
    key = (collection_name, study)
    if key not in _parts_pool_cache:
        payloads, mats, offset = [], [], None
        flt = models.Filter(must=[
            models.FieldCondition(key='study_name', match=models.MatchValue(value=study)),
            models.FieldCondition(key='is_category', match=models.MatchValue(value=0)),
        ])
        while True:
            with _qdrant_lock:
                pts, offset = vectordb.scroll(collection_name=collection_name, scroll_filter=flt, limit=1000,
                                              offset=offset, with_payload=True, with_vectors=[PARTS_VECTOR])
            for pt in pts:
                payloads.append(pt.payload)
                m = np.asarray(pt.vector[PARTS_VECTOR], dtype=np.float32)
                mats.append(m / np.linalg.norm(m, axis=1, keepdims=True))
            if offset is None:
                break
        _parts_pool_cache[key] = (payloads, mats)
    return _parts_pool_cache[key]


def _maxsim_search(vectordb, embedding_model, query_parts, target_study, collection_name, limit, min_threshold):
    """Exact symmetric MaxSim over the target studies' variable points; the
    hits >= min_threshold, best first, at most `limit` (as a Qdrant search would return)."""
    missing = [t for t in query_parts if _cache_key(embedding_model.model_name, t) not in _embed_cache]
    if missing:
        for t, v in zip(missing, embedding_model.embed_batch(missing, is_query=True)):
            _embed_cache[_cache_key(embedding_model.model_name, t)] = list(v)
    q = np.asarray([_embed_cache[_cache_key(embedding_model.model_name, t)] for t in query_parts], dtype=np.float32)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    hits = []
    for study in target_study:
        payloads, mats = _parts_pool(vectordb, collection_name, study)
        hits += [_Hit(symmetric_maxsim(q, m), pl) for pl, m in zip(payloads, mats)]
    hits = sorted((h for h in hits if h.score >= min_threshold), key=lambda h: -h.score)
    return hits[:limit]


def search_in_db(vectordb, embedding_model, query_text,
                 limit=settings.LIMIT, target_study=["gissi-hf"],
                 collection_name="studies_metadata",
                 mapping_mode=MappingType.OEH.value,
                 min_threshold=settings.ADAPTIVE_THRESHOLD,
                 with_names: bool = False,
                 query_parts: List[str] = None) -> List[Any]:
    """Return (key, score) per hit: the variable name in NE mode, else the main OMOP id.

    with_names=True returns (key, score, variable_names) for every retrieved
    point instead, so a caller can pair a hit with the target variables of
    that point rather than with every target variable sharing its main id.

    query_parts (OEH/OEC) on a collection with a "parts" vector: points are
    scored by symmetric MaxSim over all variable points of the target studies;
    min_threshold, limit and the adaptive cut-off apply as before.
    """
    named = _has_parts(vectordb, collection_name)
    if query_parts and named:
        results = _maxsim_search(vectordb, embedding_model, query_parts, target_study,
                                 collection_name, limit, min_threshold)
    else:
        query_text = clean_label_remove_temporal_context(query_text).lower()
        ck = _cache_key(embedding_model.model_name, query_text)
        query_vector = _embed_cache.get(ck)
        if query_vector is None:
            query_vector = embedding_model.embed_text(query_text, is_query=True)
            _embed_cache[ck] = query_vector

        with _qdrant_lock:
            results = vectordb.search(
                collection_name=collection_name,
                query_vector=(TEXT_VECTOR, query_vector) if named else query_vector,
                limit=limit,
                score_threshold=min_threshold,
                query_filter=models.Filter(must=[
                    models.FieldCondition(key='study_name', match=models.MatchAny(any=target_study)),
                    models.FieldCondition(key='is_category', match=models.MatchValue(value=0)),
                ]),
            )
    if not results:
        return []

    scores = np.array([r.score for r in results])
    cutoff = adaptive_retrieval(scores,min_threshold)
    # print(f"total {len(results)} and cutoff = {cutoff}")
    is_ne = mapping_mode == MappingType.NE.value
    seen, out = set(), []
    for r in results[:cutoff]:
        # if r.score < cutoff:
        #     break  # sorted descending, everything below is worse
        if is_ne:
            key = r.payload.get('variable_name', '')
        else:
            try:
                key = int(r.payload.get('variable_omop_id'))
            except (TypeError, ValueError):
                # No OMOP id (e.g. believe:epf_vasc_f in some indexes): the hit
                # cannot be paired by concept in OEH/OEC, so skip it.
                continue
        if with_names:
            names = tuple(n for n in str(r.payload.get('variable_names') or
                                         r.payload.get('variable_name') or '').split('|') if n)
            if key and (key, names) not in seen:
                seen.add((key, names))
                out.append((key, round(float(r.score), 4), names))
            continue
        if key and key not in seen:
            seen.add(key)
            # out.append((key, round(float(r.score), 4)) if is_ne else key)
            out.append((key, round(float(r.score), 4))) 
    return out[:limit]


def search_category_by_id(vectordb: QdrantClient, embedding_model: Any,
                          query_text: str, category_id: str,
                          target_study: List[str] = None,
                          min_score: float = 0.8,
                          limit: int = 3,
                          collection_name: str = "studies_metadata") -> List[Dict[str, Any]]:
    """Search for categories by exact code match. Dedup-safe."""
    query_text = clean_label_remove_temporal_context(query_text)
    ck = f"{embedding_model.model_name}::{query_text}"
    if ck in _embed_cache:
        embed_text = _embed_cache[ck]
    else:
        embed_text = embedding_model.embed_text(query_text, is_query=True)
        _embed_cache[ck] = embed_text

    named = _has_parts(vectordb, collection_name)   # takes the lock itself
    with _qdrant_lock:
        results = vectordb.search(
            collection_name=collection_name,
            query_vector=(TEXT_VECTOR, embed_text) if named else embed_text,
            limit=limit,
            score_threshold=min_score,
            query_filter=models.Filter(must=[
                models.FieldCondition(
                    key='is_category',
                    match=models.MatchValue(value=1)),
                models.FieldCondition(
                    key='category_omop_id',
                    match=models.MatchValue(value=category_id)),
            ] + ([models.FieldCondition(
                    key='study_name',
                    match=models.MatchAny(any=target_study)),
            ] if target_study else []))
        )

    # Dedup by (parent_concept, category_omop_id) — with index dedup
    # this should already be unique, but safety check
    seen, matches = set(), []
    scores = np.array([r.score for r in results])
    cutoff = adaptive_retrieval(scores, min_score)
    # print(f"total {len(results)} and cutoff =  {cutoff}")
    for point in results[:cutoff]:
        # if point.score < cutoff:
        #     continue
        dk = (point.payload.get('parent_variable_concept', ''),
              point.payload.get('category_omop_id', ''))
        if dk in seen:
            continue
        seen.add(dk)
        matches.append({
            'category_label': point.payload.get('category_label'),
            'category_code': point.payload.get('category_code'),
            'category_omop_id': point.payload.get('category_omop_id'),
            'parent_variable_id': point.payload.get('parent_variable_id'),
            'parent_variable_concept': point.payload.get('parent_variable_concept'),
            'study_name': point.payload.get('study_name'),
        })
    return matches

def generate_studies_embeddings(dir_path:str, vectordb_path:str, collection_name:str, model_name:str, embedding_mode:str=EmbeddingType.EC.value, recreate_db=False):
    """
    Generate embeddings for all studies in a directory.
    """
    vectordb, embedding_model = load_vectordb(recreate=recreate_db, collection_name=collection_name, vectordb_path=vectordb_path, model_name=model_name)
    if vectordb is None or embedding_model is None:
    #     print(f"❌ Error loading vector database or embedding model")
        return None, None
    # clear_embed_cache()
    if not recreate_db:
    #     print(f"📊 Database already exists, skipping generation")
        return vectordb, embedding_model
    
    for cohort_folder in os.listdir(dir_path):
        if cohort_folder.startswith('.'):  # Skip hidden files
            continue
        
        cohort_path = os.path.join(dir_path, cohort_folder)
        study_name = cohort_folder.lower()

        
        if os.path.isdir(cohort_path):
            # Find metadata files
            patterns = ("*.csv", "*.xlsx", "*.json")
            file_candidates: list[str] = []
            
            for pat in patterns:
                file_candidates.extend(glob.glob(os.path.join(cohort_path, pat)))
            
            cohort_metadata_file = None
            
            # Find first CSV/XLSX file
            for file in file_candidates:
                if file.lower().endswith((".csv", ".xlsx")):
                    cohort_metadata_file = file
                    break
            
            if cohort_metadata_file and os.path.exists(cohort_metadata_file):
                # print(f"📄 Found metadata file: {cohort_metadata_file}")
                
                points = load_csv_points_dedup(cohort_metadata_file, study_name, embedding_mode=embedding_mode)
                # print(f"📝 Generated {len(points)} points (variables + categories)")
                
                # Insert in batches
                batch_size = 300
                for i in range(0, len(points), batch_size):
                    batch_points = points[i:i + batch_size]
                    # batch_num = (i // batch_size) + 1
                    # print(f"\n  Batch {batch_num}: Inserting {len(batch_points)} points...")
                    insert_in_db(vectordb, embedding_model, batch_points, collection_name)
                
            # else:
                # print(f"⚠️ No metadata file found for {cohort_folder}")
    
    return vectordb, embedding_model


