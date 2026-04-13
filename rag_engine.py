import os
import re as _re
import json
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "storage", "rag_db")

# Initialize ChromaDB Persistent Client
client = chromadb.PersistentClient(path=DB_PATH)

# Initialize Embedding Model (Runs efficiently on CPU)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')


def build_index():
    """
    Parses FSSAI regulatory CSVs and embeds them into ChromaDB for quick retrieval.
    Acts as the RAG Knowledge Base.

    Document Sources:
      A. Category Definitions  (food_categories_defination.csv)
      B. Category Keywords     (foodcategory_compressed_keyword.csv)
      C. Hand-coded Rules      (category_rules.json)
      D. INS Additive Info     (ins_codes_functional_class_dataset.csv)  [NEW]
      E. FSSAI Allowance Rows  (Fssai_table_expanded.csv)                [NEW]
    """
    print("Building Regulatory Knowledge Base (RAG)...")

    # 1. Delete existing collection if we need to rebuild
    try:
        client.delete_collection("fssai_rules")
    except Exception:
        pass

    collection = client.create_collection("fssai_rules")

    # 2. Gather Data
    docs = []
    ids = []
    metadatas = []

    # --- A. Category Definitions ---
    cat_def_path = os.path.join(BASE_DIR, "data", "food_categories_defination.csv")
    if os.path.exists(cat_def_path):
        try:
            df_def = pd.read_csv(cat_def_path, encoding='utf-8')
        except Exception:
            df_def = pd.read_csv(cat_def_path, encoding='latin1')

        df_def.columns = df_def.columns.str.strip().str.replace('ï»¿', '').str.replace('\ufeff', '')

        for idx, row in df_def.iterrows():
            code = str(row.get('Category_Code', '')).strip()
            name = str(row.get('Category_Name', '')).strip()
            desc = str(row.get('Description', '')).strip()

            if code and name:
                doc_text = f"FSSAI Category {code} - {name}: {desc}"
                docs.append(doc_text)
                ids.append(f"cat_def_{code}")
                metadatas.append({"type": "definition", "category_code": code, "name": name})

    # --- B. Category Keywords (Semantic hints) ---
    kw_path = os.path.join(BASE_DIR, "data", "foodcategory_compressed_keyword.csv")
    if os.path.exists(kw_path):
        try:
            df_kw = pd.read_csv(kw_path, encoding='utf-8')
        except Exception:
            df_kw = pd.read_csv(kw_path, encoding='latin1')

        df_kw.columns = df_kw.columns.str.strip().str.replace('ï»¿', '').str.replace('\ufeff', '')

        for idx, row in df_kw.iterrows():
            code = str(row.get('Category_Code', '')).strip()
            kws = ""
            for c in df_kw.columns:
                if 'keyword' in c.lower() or 'matching' in c.lower():
                    kws = str(row.get(c, ''))
                    break

            if code and kws and str(kws) != 'nan':
                doc_text = f"FSSAI Category {code} commonly contains ingredients or is known as: {kws}"
                docs.append(doc_text)
                ids.append(f"cat_kw_{code}_{idx}")
                metadatas.append({"type": "keywords", "category_code": code})

    # --- C. Generic Hand-Coded Rules from category_rules.json ---
    json_path = os.path.join(BASE_DIR, "data", "category_rules.json")
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            rules = json.load(f)
            for code, data in rules.items():
                name = data.get('name', '')
                for i, r in enumerate(data.get('rules', [])):
                    expl = r.get('explanation', '')
                    if expl:
                        doc_text = f"Rule for FSSAI Category {code} ({name}): {expl}"
                        docs.append(doc_text)
                        ids.append(f"cat_rule_{code}_{i}")
                        metadatas.append({"type": "legacy_rule", "category_code": code})

    # --- D. INS Additive Info (NEW) ---
    # Embeds each INS additive as: "INS {number} ({name}) is a {function}. {description}"
    # Enables direct retrieval when a specific INS code appears in the query.
    ins_path = os.path.join(BASE_DIR, "data", "ins_codes_functional_class_dataset.csv")
    if os.path.exists(ins_path):
        try:
            df_ins = pd.read_csv(ins_path, encoding='utf-8', dtype=str)
        except Exception:
            df_ins = pd.read_csv(ins_path, encoding='latin1', dtype=str)

        df_ins.columns = df_ins.columns.str.strip().str.replace('\ufeff', '')
        ins_added = set()

        for idx, row in df_ins.iterrows():
            ins_num = str(row.get('INSNumber', '')).strip()
            name    = str(row.get('Food Additive Name', '')).strip()
            func    = str(row.get('Technical functions', '')).strip()
            desc    = str(row.get('Description', '')).strip()

            if not ins_num or ins_num == 'nan':
                continue
            if ins_num in ins_added:
                continue
            ins_added.add(ins_num)

            # Truncate very long descriptions
            if len(desc) > 400:
                desc = desc[:400] + "..."

            doc_text = (
                f"INS {ins_num} ({name}) is a food additive classified as: {func}. "
                f"{desc}"
            )
            docs.append(doc_text)
            ids.append(f"ins_additive_{ins_num}")
            metadatas.append({
                "type": "ins_additive",
                "ins_number": ins_num,
                "name": name,
                "function": func
            })

        print(f"  Source D: {len(ins_added)} INS additive documents prepared.")

    # --- E. FSSAI Allowance Rows (NEW) ---
    # Embeds each (INS, Category) allowance as a short declarative sentence.
    # "INS X is permitted in FSSAI food category Y at a maximum level of Z."
    fssai_path = os.path.join(BASE_DIR, "data", "Fssai_table_expanded.csv")
    if os.path.exists(fssai_path):
        try:
            df_fssai = pd.read_csv(fssai_path, encoding='latin1', dtype=str)
        except Exception:
            df_fssai = pd.read_csv(fssai_path, encoding='utf-8', errors='replace', dtype=str)

        df_fssai.columns = df_fssai.columns.str.strip().str.replace('\ufeff', '')

        # Normalise column names
        col_map = {}
        for c in df_fssai.columns:
            cl = c.strip()
            if 'INS' in cl and 'No' in cl:
                col_map[c] = 'INS_No'
            elif 'Category' in cl and 'Code' in cl:
                col_map[c] = 'Category_Code'
            elif 'Category' in cl and 'Name' in cl:
                col_map[c] = 'Category_Name'
            elif 'Max' in cl or 'Level' in cl:
                col_map[c] = 'Max_Level'
            elif 'Additive' in cl or 'Food_Additive' in cl:
                col_map[c] = 'Food_Additive'
        df_fssai.rename(columns=col_map, inplace=True)

        allowance_count = 0
        if 'INS_No' in df_fssai.columns and 'Category_Code' in df_fssai.columns:
            for ins_no, group in df_fssai.groupby('INS_No'):
                ins_no = str(ins_no).strip()
                if not ins_no or ins_no == 'nan':
                    continue

                additive_name = ""
                if 'Food_Additive' in group.columns:
                    additive_name = str(group['Food_Additive'].iloc[0]).strip()

                for _, row in group.iterrows():
                    cat_code = str(row.get('Category_Code', '')).strip()
                    cat_name = str(row.get('Category_Name', '')).strip()
                    max_lvl  = str(row.get('Max_Level', 'GMP')).strip()
                    if not cat_code or cat_code == 'nan':
                        continue

                    doc_id = (
                        f"fssai_allow_{ins_no}_{cat_code}"
                        .replace("(", "").replace(")", "").replace(" ", "_")
                    )
                    if doc_id in ids:
                        continue  # skip duplicates

                    name_part = f" ({additive_name})" if additive_name and additive_name != 'nan' else ""
                    cat_part  = f" - {cat_name}" if cat_name and cat_name != 'nan' else ""
                    max_part  = max_lvl if max_lvl and max_lvl != 'nan' else "GMP"

                    doc_text = (
                        f"INS {ins_no}{name_part} is permitted in FSSAI food category "
                        f"{cat_code}{cat_part} at a maximum level of {max_part}."
                    )
                    docs.append(doc_text)
                    ids.append(doc_id)
                    metadatas.append({
                        "type": "fssai_allowance",
                        "ins_number": ins_no,
                        "category_code": cat_code,
                        "max_level": max_part
                    })
                    allowance_count += 1

        print(f"  Source E: {allowance_count} FSSAI allowance documents prepared.")

    if not docs:
        print("Warning: No documents found to embed.")
        return

    print(f"Embedding {len(docs)} regulatory documents total. This will take a few minutes...")

    # 3. Embed & Insert into ChromaDB (Batch processing)
    batch_size = 100
    for i in range(0, len(docs), batch_size):
        end = min(i + batch_size, len(docs))
        batch_docs = docs[i:end]
        batch_ids  = ids[i:end]
        batch_meta = metadatas[i:end]

        embeddings = embedding_model.encode(batch_docs).tolist()

        collection.add(
            documents=batch_docs,
            embeddings=embeddings,
            metadatas=batch_meta,
            ids=batch_ids
        )
        print(f"  Inserted {end}/{len(docs)} documents...")

    print("RAG Knowledge Base Built Successfully!")


def _extract_ins_numbers(text: str) -> list:
    """Extract bare INS numbers from ingredient text for targeted additive queries."""
    text_lower = text.lower()
    found = set()
    patterns = [
        r"(?:ins|e)\s*(\d{3,4}[a-z]?(?:\([ivxi]+\))?)",
        r"\((\d{3,4}[a-z]?(?:\([ivxi]+\))?)\)",
        r"\be(\d{3,4}[a-z]?)\b",
    ]
    for pat in patterns:
        for m in _re.findall(pat, text_lower):
            num = _re.search(r"\d+", m)
            if num:
                found.add(num.group())
    return sorted(found)


def retrieve_context(product_name, ingredients_text, top_k=5):
    """
    Retrieves the most relevant FSSAI category definitions and rules.

    Strategy (multi-query):
      1. Primary query  : product name + all ingredients -> category / keyword chunks
      2. Additive query : for each detected INS code, fetch direct allowance/info chunks
    Results are deduplicated and merged into a single context string.
    """
    try:
        collection = client.get_collection("fssai_rules")
    except Exception:
        print("Collection not found. Did you run build_index() first?")
        return ""

    seen_ids  = set()
    all_docs  = []
    all_metas = []

    def _query(q_text, n):
        q_emb = embedding_model.encode([q_text]).tolist()[0]
        res = collection.query(
            query_embeddings=[q_emb],
            n_results=n,
            include=["documents", "metadatas", "ids"]
        )
        return (
            res["documents"][0] if res["documents"] else [],
            res["metadatas"][0] if res["metadatas"] else [],
            res["ids"][0]       if res["ids"]        else [],
        )

    # --- Primary query (category / keyword / rule retrieval) ---
    primary_q = (
        f"Product: {product_name}. Ingredients: {ingredients_text}. "
        "Find defining FSSAI category and applicable rules."
    )
    p_docs, p_metas, p_ids = _query(primary_q, top_k)
    for doc, meta, rid in zip(p_docs, p_metas, p_ids):
        if rid not in seen_ids:
            seen_ids.add(rid)
            all_docs.append(doc)
            all_metas.append(meta)

    # --- Per-additive queries (INS allowance + info retrieval) ---
    detected_ins = _extract_ins_numbers(str(ingredients_text))
    for ins_num in detected_ins[:8]:   # cap at 8 to stay fast
        additive_q = (
            f"INS {ins_num} food additive permitted FSSAI category maximum level"
        )
        a_docs, a_metas, a_ids = _query(additive_q, 3)
        for doc, meta, rid in zip(a_docs, a_metas, a_ids):
            if rid not in seen_ids:
                seen_ids.add(rid)
                all_docs.append(doc)
                all_metas.append(meta)

    if not all_docs:
        return "No relevant FSSAI context found."

    context_str = "--- RELEVANT FSSAI REGULATORY CONTEXT ---\n"
    for doc, meta in zip(all_docs, all_metas):
        context_str += f"- [{meta.get('type', 'rule')}]: {doc}\n"

    return context_str


if __name__ == "__main__":
    build_index()

    # Test
    print("\n--- Test Retrieval ---")
    print("Query: Strawberry Milkshake, Milk, Sugar, INS 322, INS 471, Colors")
    ctx = retrieve_context("Strawberry Milkshake", "Milk, Sugar, INS 322, INS 471, Colors")
    print(ctx)
