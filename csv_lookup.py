# csv_lookup.py
import pandas as pd
import os
 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
 
# Load once
INS_DF = pd.read_csv(os.path.join(DATASET_DIR, "ins_codes_functional_class_dataset.csv"), dtype=str).fillna("")
FUNC_DF = pd.read_csv(os.path.join(DATASET_DIR, "functional_classes_explanation.csv"), dtype=str).fillna("")
NOTES_DF = pd.read_csv(os.path.join(DATASET_DIR, "Notes.csv"), dtype=str).fillna("")
 
 
def get_ins_basic_info(ins):
    """
    INS → name, functional class, description
    """
    row = INS_DF[INS_DF["INSNumber"] == ins]
    if row.empty:
        return {}
 
    r = row.iloc[0]
    return {
        "name": r.get("Food Additive Name", ""),
        "functional_class": r.get("Technical functions", ""),
        "description": r.get("Description", "")
    }
 
 
def get_functional_class_explanation(functional_class):
    """
    Functional class → plain explanation
    """
    if not functional_class:
        return ""
 
    row = FUNC_DF[FUNC_DF["Functional Classes"].str.contains(functional_class, case=False, na=False)]
    if row.empty:
        return ""
 
    return row.iloc[0].get("Definition", "")
 
 
def resolve_notes(note_list):
    """
    Note numbers → note text
    """
    texts = []
    for note in note_list:
        ids = [n.strip() for n in note.split(",")]
        rows = NOTES_DF[NOTES_DF["Note No."].astype(str).isin(ids)]
        for _, r in rows.iterrows():
            txt = r.get("Note Text", "").strip()
            if txt:
                texts.append(txt)
    return texts
 
 
def build_fact_block(ins, engine_info):
    """
    Build the ONLY text the SLM is allowed to see
    """
    info = get_ins_basic_info(ins)
    func_expl = get_functional_class_explanation(info.get("functional_class", ""))
    notes = resolve_notes(engine_info.get("notes", []))
 
    return f"""
INS {ins} – {info.get("name","")}
 
Functional role: {info.get("functional_class","")}
Meaning: {func_expl}
 
Description: {info.get("description","")}
 
Permitted levels:
{engine_info.get("plausible_max_levels","")}
 
Notes:
{"; ".join(notes) if notes else "None"}
""".strip()