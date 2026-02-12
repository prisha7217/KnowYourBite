import json
import os
import pandas as pd
# Assuming your IngredientRefiner class is in a file named ingredient_refiner.py
from post_processing import IngredientRefiner

def run_post_processing(input_json, output_json, paths):
    """
    Reads OCR results, refines them using fuzzy matching/INS lookups, 
    and saves as a labeled list format.
    """
    
    # 1. Initialize the Refiner with your CSV paths
    try:
        processor = IngredientRefiner(
            master_path=paths['master'],
            ins_path=paths['ins'],
            keyword_path=paths['keywords']
        )
        print("[INFO] IngredientRefiner initialized and datasets loaded.")
    except Exception as e:
        print(f"[ERROR] Initialization failed: {e}")
        return

    # 2. Load the raw OCR results
    if not os.path.exists(input_json):
        print(f"[ERROR] Input file {input_json} not found.")
        return

    with open(input_json, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    processed_results = {}

    print(f"Refining results from {len(raw_data)} images...")

    # 3. Process each entry
    for image_name, data in raw_data.items():
        raw_text = data.get("extracted_text", "")
        
        if data.get("status") == "success" and raw_text:
            # Run your process_ocr algorithm
            refined_list = processor.process_ocr(raw_text)
            
            processed_results[image_name] = {
                "status": "success",
                "ingredient_count": len(refined_list),
                "ingredients": refined_list  # This is now a clean list
            }
        else:
            processed_results[image_name] = {
                "status": "skipped",
                "error": data.get("error", "No text extracted"),
                "ingredients": []
            }

    # 4. Save the final labeled JSON
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(processed_results, f, indent=4, ensure_ascii=False)

    print(f"✅ Success! Labeled results saved to: {output_json}")

if __name__ == "__main__":
    # Configuration
    FILE_CONFIG = {
        "input_ocr": "ocr_warped.json",
        "output_labeled": "labeled_warped.json",
        "csv_paths": {
            "master": "master_ingredients.csv",
            "ins": "ins_codes.csv",
            "keywords": "category_keywords.csv"
        }
    }

    run_post_processing(
        FILE_CONFIG["input_ocr"], 
        FILE_CONFIG["output_labeled"], 
        FILE_CONFIG["csv_paths"]
    )