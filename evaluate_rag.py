"""
evaluate_rag.py
================
RAG Evaluation Script for KnowYourBite
---------------------------------------
Evaluates the retrieve_context() function from rag_engine.py across all four
test categories (blurry, lighting, tilted, warped) using the following metrics:

  1. Context Relevance Score  – Cosine similarity between query embedding and
                                 mean embedding of retrieved document chunks.
  2. INS Grounding Rate       – % of detected INS codes from ground truth that
                                 appear explicitly in the retrieved context.
  3. Retrieval Coverage       – % of unique relevant terms (from GT text) that
                                 appear in the retrieved context.
  4. Context Faithfulness     – Checks retrieved context only uses known FSSAI
                                 source vocabulary (no hallucinated codes).
  5. Retrieval Precision (k)  – Proportion of top-k chunks that contain ≥ 1
                                 GT INS code or key ingredient.

Usage:
    cd /Users/BindiGandhi1/Desktop/sem\ 6/KnowYourBite
    .venv/bin/python evaluate_rag.py
"""

import os
import sys
import re
import json
import math
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# PATHS
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).parent.resolve()
TESTING_DIR = BASE_DIR / "testing_vrushti"
TESTING_IMAGES_DIR = TESTING_DIR / "testing_images"
CHROMA_PATH = str(BASE_DIR / "storage" / "rag_db")

# Ground-truth and labeled-OCR JSON pairs, keyed by distortion category
CATEGORIES = ["blurry", "lighting", "tilted", "warped"]

# --------------------------------------------------------------------------- #
# Standalone embedding model (avoids rag_engine module-level singleton issues)
# --------------------------------------------------------------------------- #
print("Loading embedding model...")
from sentence_transformers import SentenceTransformer  # noqa: E402
import chromadb                                         # noqa: E402

_embed_model = SentenceTransformer('all-MiniLM-L6-v2')
print("Embedding model ready.")

# --------------------------------------------------------------------------- #
# HELPER: Extract INS codes from raw text
# --------------------------------------------------------------------------- #
def _extract_ins_from_text(text: str) -> set:
    """Extract INS/E-numbers from a raw ingredient string."""
    text = text.lower()
    found = set()
    patterns = [
        r"(?:ins|e)\s*(\d{3,4}[a-z]?(?:\([ivx]+\))?)",   # INS 322, E 500(ii)
        r"\((\d{3,4}[a-z]?(?:\([ivx]+\))?)\)",             # (442)
        r"\b(\d{3,4})\s*\([ivx]+\)",                        # 500(ii)
    ]
    for pat in patterns:
        for m in re.findall(pat, text):
            if isinstance(m, tuple):
                for part in m:
                    num = re.search(r"\d+", part)
                    if num:
                        found.add(num.group())
            else:
                num = re.search(r"\d+", m)
                if num:
                    found.add(num.group())
    return found


def _clean_tokens(text: str) -> set:
    """Lowercase alpha token set, length > 2."""
    text = re.sub(r"\d+%?", " ", text.lower())
    tokens = re.sub(r"[^a-z\s]", " ", text).split()
    return {t for t in tokens if len(t) > 2}


def _cosine_similarity(v1: list, v2: list) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(a * b for a, b in zip(v1, v2))
    mag1 = math.sqrt(sum(a * a for a in v1))
    mag2 = math.sqrt(sum(b * b for b in v2))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)


def _mean_vector(vectors: list) -> list:
    """Element-wise mean of a list of vectors."""
    if not vectors:
        return []
    n = len(vectors[0])
    mean = [0.0] * n
    for v in vectors:
        for i, x in enumerate(v):
            mean[i] += x
    return [x / len(vectors) for x in mean]


# --------------------------------------------------------------------------- #
# Load ChromaDB collection directly so we can inspect individual chunks
# --------------------------------------------------------------------------- #

_CHROMA_PATH = str(BASE_DIR / "storage" / "rag_db")


def _chroma_query(collection, query_text: str, n: int):
    """Query ChromaDB with sentence-transformers embedding."""
    q_emb = _embed_model.encode([query_text]).tolist()[0]
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=n,
        include=["documents", "embeddings", "distances"],  # ids returned by default
    )
    docs  = res["documents"][0] if res["documents"] else []
    embs  = [list(e) for e in (res["embeddings"][0] if res["embeddings"] else [])]
    dists = res["distances"][0] if res["distances"] else []
    ids   = res["ids"][0]       if res["ids"]        else []
    return docs, embs, dists, ids, q_emb


def _get_raw_chunks(product_name: str, ingredients_text: str, top_k: int = 5):
    """
    Returns (retrieved_docs, chunk_embeddings, distances, query_emb) from ChromaDB.
    Uses multi-query: primary query + per-additive queries for direct INS lookup.
    """
    try:
        client = chromadb.PersistentClient(path=_CHROMA_PATH)
        collection = client.get_collection("fssai_rules")
    except Exception as exc:
        print(f"  [WARN] ChromaDB error: {exc}")
        return [], [], [], []

    seen_ids  = set()
    all_docs  = []
    all_embs  = []
    query_emb = []

    # Primary query
    primary_q = (
        f"Product: {product_name}. Ingredients: {ingredients_text}. "
        "Find defining FSSAI category and applicable rules."
    )
    p_docs, p_embs, p_dists, p_ids, query_emb = _chroma_query(collection, primary_q, top_k)
    for doc, emb, rid in zip(p_docs, p_embs, p_ids):
        if rid not in seen_ids:
            seen_ids.add(rid)
            all_docs.append(doc)
            all_embs.append(emb)

    # Per-additive queries
    detected_ins = _extract_ins_from_text(ingredients_text)
    for ins_num in list(detected_ins)[:8]:
        add_q = f"INS {ins_num} food additive permitted FSSAI category maximum level"
        a_docs, a_embs, _, a_ids, _ = _chroma_query(collection, add_q, 3)
        for doc, emb, rid in zip(a_docs, a_embs, a_ids):
            if rid not in seen_ids:
                seen_ids.add(rid)
                all_docs.append(doc)
                all_embs.append(emb)

    return all_docs, all_embs, [], query_emb


# --------------------------------------------------------------------------- #
# METRIC FUNCTIONS
# --------------------------------------------------------------------------- #

def metric_context_relevance(query_emb: list, chunk_embs: list) -> float:
    """
    Metric 1 – Context Relevance Score (0–1).
    Mean cosine similarity between the query and each retrieved chunk embedding.
    High score → retrieved chunks are semantically close to the query.
    """
    # Convert numpy arrays to plain Python lists if needed
    chunk_embs_list = [list(ce) if hasattr(ce, '__iter__') and not isinstance(ce, list) else ce
                       for ce in chunk_embs]
    if not chunk_embs_list:
        return 0.0
    query_list = list(query_emb) if not isinstance(query_emb, list) else query_emb
    sims = [_cosine_similarity(query_list, ce) for ce in chunk_embs_list]
    return round(sum(sims) / len(sims), 4)


def metric_ins_grounding_rate(gt_ins_set: set, retrieved_context: str) -> float:
    """
    Metric 2 – INS Grounding Rate (0–100%).
    Fraction of GT INS codes that appear in the retrieved FSSAI context.
    High score → the RAG retrieved context that covers the actual additives.
    """
    if not gt_ins_set:
        return 100.0  # No additives to ground
    ctx_lower = retrieved_context.lower()
    covered = sum(1 for code in gt_ins_set if code in ctx_lower)
    return round((covered / len(gt_ins_set)) * 100, 2)


def metric_retrieval_coverage(gt_text: str, retrieved_context: str) -> float:
    """
    Metric 3 – Retrieval Coverage (0–100%).
    Proportion of key ingredient tokens from GT that appear in context.
    Focuses on non-trivial words (length > 4, no numbers).
    """
    gt_tokens = {t for t in _clean_tokens(gt_text) if len(t) > 4}
    ctx_tokens = _clean_tokens(retrieved_context)
    if not gt_tokens:
        return 0.0
    overlap = gt_tokens.intersection(ctx_tokens)
    return round((len(overlap) / len(gt_tokens)) * 100, 2)


def metric_context_faithfulness(retrieved_context: str) -> float:
    """
    Metric 4 – Context Faithfulness (0–1).
    Checks the retrieved context contains only plausible FSSAI vocabulary.
    Penalises if context includes synthetic/hallucinated INS codes (not in 100–1521 range).
    Returns 1.0 if all INS codes in context are in valid range, < 1.0 otherwise.
    """
    codes_in_ctx = set(re.findall(r"\b(\d{3,4})\b", retrieved_context))
    if not codes_in_ctx:
        return 1.0
    valid = {c for c in codes_in_ctx if 100 <= int(c) <= 1521}
    return round(len(valid) / len(codes_in_ctx), 4)


def metric_retrieval_precision(gt_ins_set: set, gt_text: str, chunks: list) -> float:
    """
    Metric 5 – Retrieval Precision @ k (0–100%).
    Proportion of retrieved chunks that contain ≥ 1 relevant signal
    (a GT INS code or a key ingredient token from GT text).
    """
    if not chunks:
        return 0.0
    gt_tokens = {t for t in _clean_tokens(gt_text) if len(t) > 4}
    relevant_count = 0
    for chunk in chunks:
        chunk_lower = chunk.lower()
        # Check for INS code match
        ins_hit = any(code in chunk_lower for code in gt_ins_set)
        # Check for token match
        chunk_tokens = _clean_tokens(chunk)
        token_hit = bool(gt_tokens.intersection(chunk_tokens))
        if ins_hit or token_hit:
            relevant_count += 1
    return round((relevant_count / len(chunks)) * 100, 2)


# --------------------------------------------------------------------------- #
# PER-IMAGE EVALUATION
# --------------------------------------------------------------------------- #

def evaluate_image(image_name: str, ingredients: list, gt_text: str, top_k: int = 5) -> dict:
    """Run all 5 RAG metrics for a single image."""
    ingredient_str = ", ".join(ingredients)
    product_name   = image_name.replace(".jpeg", "").replace(".jpg", "").replace(".png", "")

    # 1. Get raw chunks + context
    try:
        docs, chunk_embs, _, query_emb = _get_raw_chunks(product_name, ingredient_str, top_k)
        # Build the context string the same way retrieve_context does
        if docs:
            retrieved_context = "--- RELEVANT FSSAI REGULATORY CONTEXT ---\n"
            for doc in docs:
                retrieved_context += f"- {doc}\n"
        else:
            retrieved_context = ""
    except Exception as e:
        return {"error": str(e), "image": image_name}

    if not docs:
        return {
            "image": image_name,
            "context_relevance": 0.0,
            "ins_grounding_rate": 0.0,
            "retrieval_coverage": 0.0,
            "context_faithfulness": 0.0,
            "retrieval_precision": 0.0,
            "retrieved_chunks": 0,
            "error": "No chunks retrieved",
        }

    # Extract GT INS codes
    gt_ins = _extract_ins_from_text(gt_text)

    # Compute metrics
    m1 = metric_context_relevance(query_emb, chunk_embs)
    m2 = metric_ins_grounding_rate(gt_ins, retrieved_context)
    m3 = metric_retrieval_coverage(gt_text, retrieved_context)
    m4 = metric_context_faithfulness(retrieved_context)
    m5 = metric_retrieval_precision(gt_ins, gt_text, docs)

    return {
        "image": image_name,
        "context_relevance": m1,
        "ins_grounding_rate": m2,
        "retrieval_coverage": m3,
        "context_faithfulness": m4,
        "retrieval_precision": m5,
        "retrieved_chunks": len(docs),
        "gt_ins_count": len(gt_ins),
        "gt_ins": sorted(gt_ins),
    }


# --------------------------------------------------------------------------- #
# CATEGORY-LEVEL RUNNER
# --------------------------------------------------------------------------- #

def run_category(category: str) -> dict:
    """Run evaluation for a single distortion category."""
    labeled_path = TESTING_DIR / f"labeled_{category}.json"
    actual_path  = TESTING_DIR / f"actual_{category}.json"

    if not labeled_path.exists() or not actual_path.exists():
        print(f"  [SKIP] Missing files for category: {category}")
        return {}

    with open(labeled_path, "r") as f:
        labeled_data = json.load(f)
    with open(actual_path, "r") as f:
        actual_data = json.load(f)

    results = []
    matched = 0

    for img_name, gt_content in actual_data.items():
        if img_name not in labeled_data:
            continue

        labeled_entry = labeled_data[img_name]
        if labeled_entry.get("status") != "success":
            continue

        gt_text = gt_content.get("extracted_text", "")
        ingredients = labeled_entry.get("ingredients", [])

        if not gt_text or not ingredients:
            continue

        print(f"    Evaluating {img_name}...", end="", flush=True)
        result = evaluate_image(img_name, ingredients, gt_text)
        results.append(result)
        matched += 1
        print(f" ✓  [CR={result.get('context_relevance', 0):.3f} | "
              f"IGR={result.get('ins_grounding_rate', 0):.1f}% | "
              f"RC={result.get('retrieval_coverage', 0):.1f}%]")

    return {"category": category, "image_count": matched, "results": results}


# --------------------------------------------------------------------------- #
# REPORTING
# --------------------------------------------------------------------------- #

def print_summary(all_results: list):
    COL_W = 14
    BORDER = "=" * 88

    metric_keys = [
        ("context_relevance",   "CR Score",    "{:.4f}"),
        ("ins_grounding_rate",  "INS Grnd%",   "{:.2f}%"),
        ("retrieval_coverage",  "Ret Cov%",    "{:.2f}%"),
        ("context_faithfulness","Faithfulness", "{:.4f}"),
        ("retrieval_precision", "Ret Prec%",   "{:.2f}%"),
    ]

    print("\n" + BORDER)
    print("  KnowYourBite — RAG Evaluation Results")
    print(BORDER)

    header = f"  {'Category':<12} {'Image':<12}"
    for _, label, _ in metric_keys:
        header += f" {label:>{COL_W}}"
    print(header)
    print("-" * 88)

    grand_totals = {k: [] for k, _, _ in metric_keys}

    for cat_data in all_results:
        cat = cat_data.get("category", "?")
        cat_totals = {k: [] for k, _, _ in metric_keys}

        for r in cat_data.get("results", []):
            row = f"  {cat:<12} {r['image']:<12}"
            for key, _, fmt in metric_keys:
                val = r.get(key, 0.0)
                row += f" {fmt.format(val):>{COL_W}}"
                cat_totals[key].append(val)
                grand_totals[key].append(val)
            print(row)

        if cat_totals[list(cat_totals.keys())[0]]:
            avg_row = f"  {'  AVG →':<12} {'':<12}"
            for key, _, fmt in metric_keys:
                vals = cat_totals[key]
                avg = sum(vals) / len(vals) if vals else 0
                avg_row += f" {('↑ ' + fmt.format(avg)):>{COL_W}}"
            print(avg_row)
            print()

    print("=" * 88)
    grand_row = f"  {'GRAND AVG':<12} {'':<12}"
    for key, _, fmt in metric_keys:
        vals = grand_totals[key]
        avg = sum(vals) / len(vals) if vals else 0
        grand_row += f" {fmt.format(avg):>{COL_W}}"
    print(grand_row)
    print(BORDER)

    # Explanation of metrics
    print("""
  METRIC LEGEND:
  ─────────────────────────────────────────────────────────────────────────
  CR Score       – Context Relevance Score (cosine sim, 0–1).
                   Measures semantic similarity between query and retrieved chunks.
                   Higher → more on-topic retrieval.

  INS Grnd%      – INS Grounding Rate (0–100%).
                   % of ground-truth INS codes that appear in retrieved context.
                   Higher → RAG covers more of the actual additives.

  Ret Cov%       – Retrieval Coverage (0–100%).
                   % of key ingredient tokens from GT found in retrieved context.
                   Higher → broader ingredient knowledge in context.

  Faithfulness   – Context Faithfulness Score (0–1).
                   Fraction of numeric codes in context that are in valid FSSAI
                   range (INS 100–1521). Higher → no hallucinated codes.

  Ret Prec%      – Retrieval Precision @ k (0–100%).
                   % of retrieved chunks containing ≥1 GT INS code or ingredient.
                   Higher → better chunk-level relevance.
  ─────────────────────────────────────────────────────────────────────────
""")


def save_json_report(all_results: list, output_path: str):
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"  → Full JSON report saved to: {output_path}")


# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  KnowYourBite RAG Evaluator")
    print("  Testing on all distortion categories...")
    print("=" * 60 + "\n")

    # Make sure the RAG index exists
    try:
        _check_client = chromadb.PersistentClient(path=_CHROMA_PATH)
        col = _check_client.get_collection("fssai_rules")
        print(f"  \u2713 RAG index loaded ({col.count()} documents)\n")
    except Exception:
        print("  \u2717 RAG index not found. Building now...")
        sys.path.insert(0, str(BASE_DIR))
        from rag_engine import build_index
        build_index()
        print()

    all_results = []

    for category in CATEGORIES:
        print(f"[{category.upper()}]")
        cat_data = run_category(category)
        if cat_data:
            all_results.append(cat_data)
        print()

    print_summary(all_results)

    # Save JSON report next to evaluation script
    report_path = str(BASE_DIR / "docs" / "rag_evaluation_report.json")
    save_json_report(all_results, report_path)
