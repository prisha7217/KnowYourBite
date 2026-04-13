"""
KnowYourBite – Flask API Backend
Wraps the existing RegulatoryEngine to serve the React frontend.
"""

import os
import sys
import json
import tempfile
import traceback
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

# ---------------------------------------------------------------------------
# PATH SETUP – so we can import from the project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TESTING_DIR = os.path.join(PROJECT_ROOT, "testing_vrushti")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, TESTING_DIR)

from regulatory_engine import RegulatoryDataHandler, RegulatoryEngine
from ml_health_scorer import infer_risk_score
from rag_engine import retrieve_context

# ---------------------------------------------------------------------------
# OCR PIPELINE
# ---------------------------------------------------------------------------
_ocr_pipeline = None
_ingredient_refiner = None

try:
    from ocr_attempt3 import FoodLabelOCR
    _ocr_pipeline = FoodLabelOCR(
        lang='en',
        debug_dir=os.path.join(tempfile.gettempdir(), 'kyb_ocr_debug'),
    )
    print("INFO: OCR pipeline (FoodLabelOCR) loaded.")
except Exception as e:
    print(f"WARN: OCR pipeline could not be loaded: {e}")

try:
    from post_processing import IngredientRefiner
    _ingredient_refiner = IngredientRefiner(
        master_path=os.path.join(TESTING_DIR, "master_ingredients.csv"),
        ins_path=os.path.join(TESTING_DIR, "ins_codes.csv"),
        keyword_path=os.path.join(TESTING_DIR, "category_keywords.csv"),
    )
    print("INFO: IngredientRefiner loaded.")
except Exception as e:
    print(f"WARN: IngredientRefiner could not be loaded: {e}")

# ---------------------------------------------------------------------------
# INITIALISE ENGINE
# ---------------------------------------------------------------------------
handler = RegulatoryDataHandler(
    os.path.join(PROJECT_ROOT, "Fssai_table_expanded.csv"),
    os.path.join(PROJECT_ROOT, "foodcategory_compressed_keyword.csv"),
    os.path.join(PROJECT_ROOT, "ins_codes_functional_class_dataset.csv"),
)
engine = RegulatoryEngine(handler, dataset_dir=PROJECT_ROOT)

# Optional: load extra CSVs for browse / stats endpoints
_ins_df = handler.ins_df
_food_cat_path = os.path.join(PROJECT_ROOT, "food_categories_defination.csv")
_func_class_path = os.path.join(PROJECT_ROOT, "functional_classes_explanation.csv")
_notes_path = os.path.join(PROJECT_ROOT, "Notes.csv")

try:
    _food_cat_df = pd.read_csv(_food_cat_path, encoding="latin1", dtype=str).fillna("")
except Exception:
    _food_cat_df = pd.DataFrame()

try:
    _func_class_df = pd.read_csv(_func_class_path, encoding="latin1", dtype=str).fillna("")
except Exception:
    _func_class_df = pd.DataFrame()

try:
    _notes_df = pd.read_csv(_notes_path, encoding="latin1", dtype=str).fillna("")
except Exception:
    _notes_df = pd.DataFrame()

# Optional SLM
# SLM Explainer is now explicitly enabled
ENABLE_SLM = True
_slm_explain = None
if ENABLE_SLM:
    try:
        from slm_explainer import explain as _slm_explain_fn
        _slm_explain = _slm_explain_fn
        print("INFO: SLM explainer loaded.")
    except Exception as e:
        print(f"WARN: SLM could not be loaded: {e}")

# ---------------------------------------------------------------------------
# FLASK APP
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "slm_enabled": ENABLE_SLM})


# ── Main analysis endpoint ────────────────────────────────────────────────
@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "Invalid JSON body."}), 400
    if not data or not isinstance(data, dict):
        return jsonify({"error": "Invalid request body."}), 400
    ingredients = data.get("ingredients", "").strip()
    product_name = data.get("product_name", "").strip()

    if not ingredients:
        return jsonify({"error": "Ingredients text is required."}), 400

    try:
        result = engine.analyze(ingredients_text=ingredients, product_name=product_name)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Analysis engine error: {str(e)}"}), 500

    # RAG Context
    rag_context = ""
    try:
        rag_context = retrieve_context(product_name, ingredients)
        result["rag_context"] = rag_context
    except Exception as e:
        print("WARN: RAG Context Failed:", e)

    # ML Inference
    contexts = result.get("meta", {}).get("context_categories", [])
    primary_category = contexts[0] if contexts else "UNKNOWN"
    additives = result.get("meta", {}).get("detected_additives", [])
    try:
        risk_score = infer_risk_score(additives, primary_category)
        result["health_risk"] = risk_score
    except Exception as e:
        print("WARN: ML Inference Failed:", e)

    # Optional SLM explanation
    if _slm_explain:
        try:
            slm_result = _slm_explain(result, rag_context)
            result["slm_explanation"] = slm_result.get("slm_raw_output")
        except Exception:
            result["slm_explanation"] = None

    return jsonify(result)


# ── Browse all FSSAI food categories ───────────────────────────────────────
@app.route("/api/categories")
def categories():
    if _food_cat_df.empty:
        return jsonify([])

    cats = []
    for _, row in _food_cat_df.iterrows():
        cats.append({
            "code": str(row.get("Category_Code", "")).strip(),
            "name": str(row.get("Category_Name", "")).strip(),
            "description": str(row.get("Description", "")).strip(),
        })
    return jsonify(cats)


# ── Single additive lookup ─────────────────────────────────────────────────
@app.route("/api/additive/<ins>")
def additive(ins):
    ins = str(ins).strip()
    col = "INSNumber" if "INSNumber" in _ins_df.columns else "Number"
    match = _ins_df[_ins_df[col].astype(str).str.strip() == ins]

    if match.empty:
        return jsonify({"error": f"INS {ins} not found"}), 404

    row = match.iloc[0]
    info = {
        "ins": ins,
        "name": str(row.get("Food Additive Name", "")).strip(),
        "functional_class": str(row.get("Technical functions", "")).strip(),
        "description": str(row.get("Description", "")).strip(),
    }

    # Try to resolve functional class explanation
    fc = info["functional_class"]
    if fc and not _func_class_df.empty:
        fc_match = _func_class_df[
            _func_class_df["Functional Classes"].astype(str).str.contains(fc, case=False, na=False)
        ]
        if not fc_match.empty:
            info["functional_class_explanation"] = str(
                fc_match.iloc[0].get("Definition", "")
            ).strip()

    return jsonify(info)


# ── Dataset statistics ─────────────────────────────────────────────────────
@app.route("/api/stats")
def stats():
    fssai_rows = len(handler.fssai_df) if handler.fssai_df is not None else 0
    ins_count = len(_ins_df) if _ins_df is not None else 0
    cat_count = len(_food_cat_df) if not _food_cat_df.empty else 0
    notes_count = len(_notes_df) if not _notes_df.empty else 0

    # Count unique category roots
    unique_roots = set()
    if not _food_cat_df.empty:
        for code in _food_cat_df.get("Category_Code", []):
            root = str(code).split(".")[0]
            if root.isdigit():
                unique_roots.add(root)

    return jsonify({
        "total_regulations": fssai_rows,
        "total_additives": ins_count,
        "total_categories": cat_count,
        "total_notes": notes_count,
        "category_roots": len(unique_roots),
        "datasets": [
            {"name": "FSSAI Regulations", "rows": fssai_rows},
            {"name": "INS Additive Codes", "rows": ins_count},
            {"name": "Food Categories", "rows": cat_count},
            {"name": "Regulatory Notes", "rows": notes_count},
        ],
    })


# ── OCR: extract ingredients from image ────────────────────────────────────
@app.route("/api/ocr", methods=["POST"])
def ocr_extract():
    """Accept an image upload, run the OCR pipeline, return extracted text."""
    if _ocr_pipeline is None:
        return jsonify({"error": "OCR pipeline is not available. Install paddleocr and opencv-python."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Send as 'image' in form-data."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    # Check file size (max 10 MB)
    file.seek(0, 2)
    size = file.tell()
    file.seek(0)
    if size > 10 * 1024 * 1024:
        return jsonify({"error": "File too large. Maximum 10 MB."}), 413

    # Save to a temp file
    suffix = os.path.splitext(file.filename)[1] or ".jpg"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        file.save(tmp.name)
        tmp.close()

        # 1. Preprocess
        clean_image = _ocr_pipeline.preprocess(tmp.name)
        if clean_image is None:
            return jsonify({"error": "Image preprocessing failed. Try a clearer photo."}), 422

        # 2. OCR extraction
        raw_text = _ocr_pipeline.extract(clean_image)

        # 2b. FALLBACK: If preprocessed image yields nothing, try raw image
        if (not raw_text or not raw_text.strip()):
            import cv2
            raw_img = cv2.imread(tmp.name)
            if raw_img is not None:
                print("INFO: Preprocessed OCR empty, trying raw image fallback...")
                raw_text = _ocr_pipeline.extract(raw_img)

        if not raw_text or not raw_text.strip():
            return jsonify({"error": "No text could be extracted from the image."}), 422

        # 3. Post-processing (refine OCR output)
        refined_list = []
        if _ingredient_refiner:
            try:
                refined_list = _ingredient_refiner.process_ocr(raw_text)
            except Exception as e:
                print(f"WARN: IngredientRefiner failed: {e}")

        # Build a clean comma-separated string from the refined list
        if refined_list:
            ingredients_text = ", ".join(refined_list)
        else:
            ingredients_text = raw_text

        return jsonify({
            "raw_ocr_text": raw_text,
            "refined_ingredients": refined_list,
            "ingredients_text": ingredients_text,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"OCR processing failed: {str(e)}"}), 500
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ── OCR + Analyze in one shot ──────────────────────────────────────────────
@app.route("/api/ocr-analyze", methods=["POST"])
def ocr_analyze():
    """Accept image + optional product_name, run OCR then regulatory analysis."""
    if _ocr_pipeline is None:
        return jsonify({"error": "OCR pipeline is not available."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    product_name = request.form.get("product_name", "").strip()

    # Check file size (max 10 MB)
    file.seek(0, 2)
    size = file.tell()
    file.seek(0)
    if size > 10 * 1024 * 1024:
        return jsonify({"error": "File too large. Maximum 10 MB."}), 413

    suffix = os.path.splitext(file.filename)[1] or ".jpg"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        file.save(tmp.name)
        tmp.close()


        # OCR
        clean_image = _ocr_pipeline.preprocess(tmp.name)
        if clean_image is None:
            return jsonify({"error": "Image preprocessing failed."}), 422

        raw_text = _ocr_pipeline.extract(clean_image)

        # FALLBACK: If preprocessed image yields nothing, try raw image
        if not raw_text or not raw_text.strip():
            import cv2
            raw_img = cv2.imread(tmp.name)
            if raw_img is not None:
                print("INFO: Preprocessed OCR empty, trying raw image fallback...")
                raw_text = _ocr_pipeline.extract(raw_img)

        if not raw_text or not raw_text.strip():
            return jsonify({"error": "No text could be extracted."}), 422

        # Refine
        refined_list = []
        if _ingredient_refiner:
            try:
                refined_list = _ingredient_refiner.process_ocr(raw_text)
            except Exception:
                pass

        ingredients_text = ", ".join(refined_list) if refined_list else raw_text

        # Regulatory analysis
        result = engine.analyze(ingredients_text=ingredients_text, product_name=product_name)

        # RAG Context
        rag_context = ""
        try:
            rag_context = retrieve_context(product_name, ingredients_text)
            result["rag_context"] = rag_context
        except Exception as e:
            print("WARN: RAG Context Failed:", e)

        # ML Inference
        contexts = result.get("meta", {}).get("context_categories", [])
        primary_category = contexts[0] if contexts else "UNKNOWN"
        additives = result.get("meta", {}).get("detected_additives", [])
        try:
            risk_score = infer_risk_score(additives, primary_category)
            result["health_risk"] = risk_score
        except Exception as e:
            print("WARN: ML Inference Failed:", e)

        # Optional SLM
        if _slm_explain:
            try:
                slm_result = _slm_explain(result, rag_context)
                result["slm_explanation"] = slm_result.get("slm_raw_output")
            except Exception:
                result["slm_explanation"] = None

        # Attach OCR info
        result["ocr"] = {
            "raw_ocr_text": raw_text,
            "refined_ingredients": refined_list,
            "ingredients_text": ingredients_text,
        }

        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ── Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("KnowYourBite API running on http://localhost:5001")
    app.run(debug=True, port=5001, use_reloader=False)
