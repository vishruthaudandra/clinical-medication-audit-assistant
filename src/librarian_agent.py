# src/librarian_agent.py
# MedAudit — Librarian Agent
# Handles: PDF/HTML loading, ChromaDB indexing, multi-protocol retrieval, case similarity

import os
import json
import logging
import re
import hashlib
from pypdf import PdfReader
from bs4 import BeautifulSoup
import chromadb
from chromadb.utils import embedding_functions

from clinical_reasoner import canonicalize_text, DRUG_CANONICAL_LOOKUP, extract_entities

PROTOCOLS_DIR = "data/protocols"
WARNING_LETTERS_DIR = "data/warning letters"
CLINICAL_NOTES_DIR = "data/clinical_notes"
GUIDELINES_DIR = "data/starter_sources/guidelines"
LABELS_DIR = "data/starter_sources/labels"
RXNORM_DIR = "data/starter_sources/rxnorm"
CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "medaudit_protocols"
CASES_COLLECTION = "medaudit_cases"
MANIFEST_PATH = os.path.join(CHROMA_PATH, "source_manifest.json")

logger = logging.getLogger(__name__)

SOURCE_TYPE_LABELS = {
    "protocol": "Clinical protocol / guideline-like source",
    "guideline": "Clinical practice guidance",
    "fda_label": "FDA drug label / prescribing information",
    "rxnorm_reference": "RxNorm drug normalization reference",
    "warning_letter": "FDA regulatory warning letter",
}


class SimpleHashEmbeddingFunction:
    """Offline fallback embedding function for Chroma."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def _embed_one(self, text: str):
        vec = [0.0] * self.dimension
        tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
        if not tokens:
            return vec
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            idx = int(digest[:8], 16) % self.dimension
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, input):
        if isinstance(input, str):
            return [self._embed_one(input)]
        return [self._embed_one(text) for text in input]

    def embed_query(self, input):
        if isinstance(input, list):
            return [self._embed_one(text) for text in input]
        return self._embed_one(input)

    def name(self):
        return "simple-hash"

    def __call__(self, input):
        if isinstance(input, str):
            return self.embed_query(input)
        return self.embed_documents(input)


class SafeEmbeddingFunction:
    """Try the sentence-transformer embedding first, then fall back to hashes."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dimension: int = 384):
        try:
            self.primary = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
        except Exception as exc:
            logger.warning("Using offline hash embeddings: %s", exc)
            self.primary = None
            self._using_fallback = True
        else:
            self._using_fallback = False
        self.fallback = SimpleHashEmbeddingFunction(dimension=dimension)

    def _embed(self, method_name: str, input):
        if self._using_fallback:
            return getattr(self.fallback, method_name)(input)
        try:
            return getattr(self.primary, method_name)(input)
        except Exception as exc:
            logger.warning("Falling back to offline hash embeddings: %s", exc)
            self._using_fallback = True
            return getattr(self.fallback, method_name)(input)

    def embed_documents(self, input):
        return self._embed("embed_documents", input)

    def embed_query(self, input):
        return self._embed("embed_query", input)

    def name(self):
        return "safe-hybrid"

    def __call__(self, input):
        if isinstance(input, str):
            return self.embed_query(input)
        return self.embed_documents(input)


def _get_embedding_function():
    return SafeEmbeddingFunction()


def load_pdf(path):
    try:
        reader = PdfReader(path)
        return "".join(page.extract_text() or "" for page in reader.pages).strip()
    except Exception as e:
        print(f"  [!] Could not read {path}: {e}")
        return ""


def load_html(path):
    try:
        with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
            return BeautifulSoup(f.read(), "html.parser").get_text(separator=" ", strip=True)
    except Exception as e:
        print(f"  [!] Could not read {path}: {e}")
        return ""


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read().lstrip("\ufeff")
            data = json.loads(raw)

        # openFDA label responses
        if isinstance(data, dict) and "results" in data:
            chunks = []
            for item in data["results"]:
                openfda = item.get("openfda", {})
                title = ", ".join(openfda.get("brand_name", []) or openfda.get("generic_name", [])) or "Unknown label"
                sections = []
                for field in [
                    "indications_and_usage",
                    "contraindications",
                    "warnings",
                    "adverse_reactions",
                    "drug_interactions",
                    "dosage_and_administration",
                    "boxed_warning",
                ]:
                    value = item.get(field)
                    if isinstance(value, list):
                        value = " ".join(value)
                    if value:
                        sections.append(f"{field.replace('_', ' ').title()}: {value}")
                chunks.append(f"Label: {title}\n" + "\n".join(sections))
            return "\n\n".join(chunks).strip()

        # RxNorm lookup responses
        if isinstance(data, dict) and "idGroup" in data:
            rx = data.get("idGroup", {}).get("rxnormId", [])
            if isinstance(rx, str):
                rx = [rx]
            name = os.path.basename(path).replace("_rxcui.json", "")
            return f"RxNorm lookup for {name}\nRxCUI: {', '.join(rx) if rx else 'Not found'}"

        return json.dumps(data, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"  [!] Could not read {path}: {e}")
        return ""


def _collect_source_manifest():
    manifest = {}
    for folder in [PROTOCOLS_DIR, WARNING_LETTERS_DIR, CLINICAL_NOTES_DIR, GUIDELINES_DIR, LABELS_DIR, RXNORM_DIR]:
        if not os.path.exists(folder):
            continue
        for root, _, files in os.walk(folder):
            for fname in files:
                fpath = os.path.join(root, fname)
                try:
                    stat = os.stat(fpath)
                    rel = os.path.relpath(fpath, start=os.getcwd())
                    manifest[rel] = {
                        "size": stat.st_size,
                        "mtime": int(stat.st_mtime),
                    }
                except OSError:
                    continue
    return manifest


def _manifest_changed(current_manifest):
    try:
        if not os.path.exists(MANIFEST_PATH):
            return True
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            stored = json.load(f)
        return stored != current_manifest
    except Exception:
        return True


def _save_manifest(manifest):
    os.makedirs(CHROMA_PATH, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def chunk_text(text, chunk_size=500, overlap=100):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if len(c.strip()) > 50]


def build_vector_db(force_rebuild=False):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = _get_embedding_function()
    existing = [c.name for c in client.list_collections()]
    current_manifest = _collect_source_manifest()
    using_fallback = isinstance(ef, SimpleHashEmbeddingFunction)
    rebuild_needed = force_rebuild or _manifest_changed(current_manifest) or using_fallback

    if COLLECTION_NAME in existing and not rebuild_needed:
        print("[Librarian] Loading existing vector DB...")
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
    else:
        if COLLECTION_NAME in existing:
            client.delete_collection(COLLECTION_NAME)
        collection = client.create_collection(name=COLLECTION_NAME, embedding_function=ef)
        print("[Librarian] Building vector DB...")

        doc_id = 0
        documents, metadatas, ids = [], [], []

        for folder, ftype, exts in [
            (PROTOCOLS_DIR, "protocol", [".pdf"]),
            (WARNING_LETTERS_DIR, "warning_letter", [".html"]),
            (GUIDELINES_DIR, "guideline", [".html"]),
            (LABELS_DIR, "fda_label", [".json", ".pdf", ".html", ".htm"]),
            (RXNORM_DIR, "rxnorm_reference", [".json"]),
        ]:
            if os.path.exists(folder):
                for fname in os.listdir(folder):
                    if any(fname.lower().endswith(e) for e in exts):
                        fpath = os.path.join(folder, fname)
                        print(f"  Loading: {fname}")
                        if ftype == "protocol":
                            text = load_pdf(fpath)
                        elif ftype in {"warning_letter", "guideline"}:
                            text = load_html(fpath)
                        elif fname.lower().endswith(".pdf"):
                            text = load_pdf(fpath)
                        elif fname.lower().endswith((".html", ".htm")):
                            text = load_html(fpath)
                        else:
                            text = load_json(fpath)
                        if text:
                            text = f"Source file: {fname}\nSource type: {ftype}\n\n{text}"
                        for chunk in chunk_text(text):
                            documents.append(chunk)
                            metadatas.append({
                                "source": fname,
                                "type": ftype,
                                "label": SOURCE_TYPE_LABELS.get(ftype, ftype),
                            })
                            ids.append(f"doc_{doc_id}")
                            doc_id += 1

        for i in range(0, len(documents), 100):
            collection.add(
                documents=documents[i:i+100],
                metadatas=metadatas[i:i+100],
                ids=ids[i:i+100]
            )
        print(f"[Librarian] Built with {doc_id} chunks.")
        _save_manifest(current_manifest)

    # Case similarity index
    if CASES_COLLECTION not in existing or rebuild_needed:
        if CASES_COLLECTION in existing:
            client.delete_collection(CASES_COLLECTION)
        cases_col = client.create_collection(name=CASES_COLLECTION, embedding_function=ef)
        if os.path.exists(CLINICAL_NOTES_DIR):
            case_docs, case_metas, case_ids = [], [], []
            for fname in sorted(os.listdir(CLINICAL_NOTES_DIR)):
                if fname.endswith(".txt"):
                    with open(os.path.join(CLINICAL_NOTES_DIR, fname), "r", encoding="utf-8") as f:
                        text = f.read().strip()
                    case_docs.append(text[:800])
                    case_metas.append({"filename": fname})
                    case_ids.append(fname)
            if case_docs:
                cases_col.add(documents=case_docs, metadatas=case_metas, ids=case_ids)

    return collection


def retrieve_rules(collection, query, k=5):
    return retrieve_evidence(
        collection,
        query,
        k=k,
        source_types={"protocol", "guideline"},
        source_priority=["guideline", "protocol"],
    )


def retrieve_drug_labels(collection, query, k=4):
    return retrieve_evidence(
        collection,
        query,
        k=k,
        source_types={"fda_label"},
        source_priority=["fda_label"],
    )


def retrieve_grounding_evidence(collection, query, k=4):
    return retrieve_evidence(
        collection,
        query,
        k=k,
        source_types={"protocol", "guideline", "fda_label", "warning_letter"},
        source_priority=["fda_label", "guideline", "protocol", "warning_letter"],
    )


def _query_variants(query):
    base = canonicalize_text(query or "", DRUG_CANONICAL_LOOKUP).strip()
    variants = []
    seen = set()

    def add_variant(value):
        value = canonicalize_text(value or "", DRUG_CANONICAL_LOOKUP).strip()
        key = value.lower()
        if value and key not in seen:
            variants.append(value)
            seen.add(key)

    add_variant(base)

    entities = extract_entities(query or "")
    drugs = entities.get("drugs", [])[:4]
    for drug in drugs:
        add_variant(f"{drug} label warnings contraindications adverse reactions")
        add_variant(f"{drug} prescribing information adverse reactions")
        add_variant(f"{drug} use contraindications warnings")

    if not drugs and base:
        add_variant(f"{base} warnings contraindications adverse reactions")

    return variants or [base or (query or "").strip()]


def retrieve_evidence(collection, query, k=5, source_types=None, source_priority=None):
    """
    Query the shared evidence collection and optionally filter to one or more
    source types. This keeps protocol guidance separate from regulatory
    background while still using a single vector store.
    """
    wanted = set(source_types) if source_types else None
    variants = _query_variants(query)
    filtered = {}

    source_weight = {
        "guideline": 1.12,
        "protocol": 1.10,
        "fda_label": 1.08,
        "warning_letter": 1.05,
        "rxnorm_reference": 0.98,
    }

    for expanded_query in variants:
        results = collection.query(query_texts=[expanded_query], n_results=max(k * 4, 20))
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results.get("distances", [[0] * len(docs)])[0]
        query_terms = {term for term in expanded_query.lower().split() if len(term) > 2}

        def query_overlap_score(text: str) -> float:
            if not query_terms:
                return 0.0
            tokens = set(canonicalize_text(text, DRUG_CANONICAL_LOOKUP).lower().split())
            if not tokens:
                return 0.0
            return len(tokens & query_terms) / len(query_terms)

        for doc, meta, dist in zip(docs, metas, distances):
            item_type = meta.get("type", "")
            if wanted and item_type not in wanted:
                continue
            lexical = query_overlap_score(doc)
            weighted_similarity = round(((1 - dist) * source_weight.get(item_type, 1.0)) + (lexical * 0.18), 3)
            key = (meta.get("source", "unknown"), item_type, doc)
            existing = filtered.get(key)
            candidate = {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "type": item_type,
                "label": meta.get("label", SOURCE_TYPE_LABELS.get(item_type, item_type)),
                "similarity": weighted_similarity,
                "lexical_overlap": round(lexical, 3),
            }
            if not existing or candidate["similarity"] > existing["similarity"]:
                filtered[key] = candidate

    filtered_list = list(filtered.values())
    if source_priority:
        rank = {name: i for i, name in enumerate(source_priority)}
        filtered_list.sort(key=lambda item: (rank.get(item["type"], len(rank)), -item["similarity"], -item.get("lexical_overlap", 0)))
    else:
        filtered_list.sort(key=lambda item: (item["similarity"], item.get("lexical_overlap", 0)), reverse=True)

    return filtered_list[:k]


def retrieve_rules_multi_protocol(collection, query, k_per_source=2):
    all_results = collection.query(query_texts=[query], n_results=50)
    docs = all_results["documents"][0]
    metas = all_results["metadatas"][0]
    distances = all_results["distances"][0]

    by_source = {}
    for doc, meta, dist in zip(docs, metas, distances):
        src = meta["source"]
        if src not in by_source:
            by_source[src] = []
        by_source[src].append({
            "text": doc, "source": src,
            "type": meta["type"],
            "similarity": round(1 - dist, 3)
        })

    multi = {}
    for src, chunks in by_source.items():
        top = sorted(chunks, key=lambda x: x["similarity"], reverse=True)[:k_per_source]
        avg = round(sum(c["similarity"] for c in top) / len(top), 3)
        multi[src] = {
            "chunks": top, "avg_similarity": avg,
            "match_strength": "Strong" if avg > 0.6 else "Moderate" if avg > 0.4 else "Weak",
            "relevance_summary": None  # filled later by auditor
        }

    return dict(sorted(multi.items(), key=lambda x: x[1]["avg_similarity"], reverse=True))


def find_similar_cases(query_note, current_filename="", top_k=3):
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        cases_col = client.get_collection(name=CASES_COLLECTION, embedding_function=ef)
        results = cases_col.query(query_texts=[query_note[:800]], n_results=top_k + 1)

        similar = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            fname = meta["filename"]
            if fname == current_filename:
                continue
            sim = round((1 - dist) * 100, 1)
            if sim > 30:
                similar.append({"filename": fname, "similarity": sim, "preview": doc[:200]})
        return similar[:top_k]
    except Exception as exc:
        logger.warning("Could not retrieve similar cases: %s", exc)
        return []


def flatten_multi_results(multi_results, top_n_sources=4):
    flat = []
    for src, data in list(multi_results.items())[:top_n_sources]:
        flat.extend(data["chunks"])
    return flat
