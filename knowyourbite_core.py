# =========================================
# KnowYourBite – Core Deterministic Engine
# =========================================

import os
import sqlite3
import json
import re
import pandas as pd

# ---------- CONFIG ----------
DB_PATH = "storage/knowyourbite.sqlite"

# 🔴 CHANGE THIS IF YOUR PROJECT PATH IS DIFFERENT
BASE = "/Users/BindiGandhi1/Desktop/sem 6/KnowYourBite/data"

# ---------- DATABASE CREATION ----------
def ensure_sqlite_from_csv(db_path=DB_PATH):
    """
    Creates SQLite database from CSV files if not already created.
    Handles non-UTF8 CSV encodings safely.
    Returns sqlite3 connection.
    """
    if os.path.exists(db_path):
        return sqlite3.connect(db_path)

    conn = sqlite3.connect(db_path)

    csv_files = {
        "ins": "ins_codes_functional_class_dataset.csv",
        "fssai": "Fssai_table_expanded.csv",
        "ingredients_canonical": "ingredients_canonical.csv",
        "foodcat_kw": "foodcategory_compressed_keyword.csv",
        "notes": "Notes.csv",
        "max_level": "Max_Level.csv"
    }

    for table, fname in csv_files.items():
        path = os.path.join(BASE, fname)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path, dtype=str, low_memory=False, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(path, dtype=str, low_memory=False, encoding="latin1")

            df.to_sql(table, conn, if_exists="replace", index=False)

    # Optional category rules
    rules_path = os.path.join(BASE, "category_rules.json")
    if os.path.exists(rules_path):
        with open(rules_path, "r", encoding="utf-8") as f:
            rules = json.load(f)
        rows = [{"code": k, "json": json.dumps(v)} for k, v in rules.items()]
        pd.DataFrame(rows).to_sql(
            "category_rules", conn, if_exists="replace", index=False
        )

    return conn


# ---------- TEXT NORMALIZATION ----------
def canonicalize_text(text):
    if not text:
        return ""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def to_signal_tokens(text):
    return set(canonicalize_text(text).split())


# ---------- MAIN ANALYSIS FUNCTION ----------
def analyze_product_deterministic(ingredients, conn=None):
    """
    Deterministic food compliance analysis.
    ALWAYS returns a dictionary.
    """

    created_conn = False
    if conn is None:
        conn = ensure_sqlite_from_csv()
        created_conn = True

    cursor = conn.cursor()

    # ---- STEP 1: Normalize ingredients ----
    normalized = [canonicalize_text(i) for i in ingredients]
    signals = set().union(*(to_signal_tokens(i) for i in normalized))

    # ---- STEP 2: Food category detection ----
    category_scores = {}

    try:
        cat_df = pd.read_sql_query(
            """
            SELECT Category_Code,
                   `Keywords (for matching / explanation)` AS keywords
            FROM foodcat_kw
            """,
            conn
        )
    except Exception:
        cat_df = pd.DataFrame()

    for _, row in cat_df.iterrows():
        code = row["Category_Code"]
        keywords = canonicalize_text(row["keywords"])
        score = 0

        for kw in keywords.split(","):
            kw = kw.strip()
            if not kw:
                continue
            if any(kw in ing for ing in normalized):
                score += 3
            if kw in signals:
                score += 1

        if score > 0:
            category_scores[code] = score

    best_category = max(category_scores, key=category_scores.get) if category_scores else None

    # ---- STEP 3: Identify additives (INS) ----
    additives_found = []

    for ing in normalized:
        pattern = f"%{ing}%"
        try:
            rows = cursor.execute(
                """
                SELECT INSNumber,
                       `Food Additive Name`,
                       `Technical functions`,
                       Description
                FROM ins
                WHERE lower(`Food Additive Name`) LIKE ?
                   OR lower(Description) LIKE ?
                   OR lower(`Technical functions`) LIKE ?
                """,
                (pattern, pattern, pattern)
            ).fetchall()
        except Exception:
            rows = []

        for r in rows:
            additives_found.append({
                "ingredient_text": ing,
                "INSNumber": r[0],
                "name": r[1],
                "functions": r[2],
                "description": r[3]
            })

    # Deduplicate additives
    seen = set()
    unique_additives = []
    for a in additives_found:
        key = (a["INSNumber"], a["name"])
        if key not in seen:
            seen.add(key)
            unique_additives.append(a)

    # ---- STEP 4: FSSAI legality check ----
    checked_additives = []

    for a in unique_additives:
        ins_no = a["INSNumber"]
        permitted = False
        notes_collected = []

        try:
            rows = cursor.execute(
                """
                SELECT Category_Code, Notes
                FROM fssai
                WHERE INS_No = ? OR INS_No LIKE ?
                """,
                (ins_no, f"{ins_no}%")
            ).fetchall()
        except Exception:
            rows = []

        if rows:
            if best_category:
                rows = [r for r in rows if r[0] == best_category] or rows
            permitted = True

            for r in rows:
                note_ref = r[1]
                if note_ref:
                    try:
                        note_rows = cursor.execute(
                            "SELECT `Note Text` FROM notes WHERE `Note No.` = ?",
                            (note_ref,)
                        ).fetchall()
                        for n in note_rows:
                            notes_collected.append(n[0])
                    except Exception:
                        pass

        checked_additives.append({
            **a,
            "permitted": permitted,
            "notes": list(set(notes_collected))
        })

    # ---- STEP 5: Final decision ----
    if any(not a["permitted"] for a in checked_additives):
        final_decision = "Not Allowed"
    elif any(a["notes"] for a in checked_additives):
        final_decision = "Conditionally Allowed"
    else:
        final_decision = "Allowed"

    # ---- FINAL RESULT ----
    result = {
        "input_ingredients": ingredients,
        "normalized": normalized,
        "signals": sorted(signals),
        "determined_category": best_category,
        "category_scores": category_scores,
        "additives": checked_additives,
        "final_decision": final_decision
    }

    if created_conn:
        conn.close()

    return result