import json
import os
import logging
from tqdm import tqdm
# Import the class from your other file
from ocr_attempt3 import FoodLabelOCR 

# Optional: Silence logs if they get too noisy during batching
logging.getLogger("ppocr").setLevel(logging.ERROR)

def run_batch_test(image_folder, output_json, total_images=36):
    """
    Runs the OCR pipeline on test1.jpg through testN.jpg
    and saves the results to a JSON file.
    """
    # Initialize the pipeline once to load models into memory
    pipeline = FoodLabelOCR()
    results = {}

    print(f"Starting Batch Processing: {total_images} images")

    for i in tqdm(range(1, total_images + 1)):
        image_name = f"test{i}.jpeg"
        image_path = os.path.join(image_folder, image_name)
        
        # Check if the file exists
        if not os.path.exists(image_path):
            results[image_name] = {
                "status": "error",
                "error": "File not found",
                "extracted_text": ""
            }
            continue

        try:
            # 1. Run Preprocessing
            # We pass the path directly to the pipeline's preprocess method
            clean_image = pipeline.preprocess(image_path)
            
            if clean_image is not None:
                # 2. Run Extraction
                text_output = pipeline.extract(clean_image)
                
                results[image_name] = {
                    "status": "success",
                    "extracted_text": text_output
                }
            else:
                results[image_name] = {
                    "status": "failed",
                    "error": "Preprocessing returned None",
                    "extracted_text": ""
                }

        except Exception as e:
            results[image_name] = {
                "status": "exception",
                "error": str(e),
                "extracted_text": ""
            }

    # Write the final JSON file
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"\nDone! Results saved to {output_json}")

if __name__ == "__main__":
    # Settings
    IMG_DIR = "testing_images/warped"  # Change this to the folder where your test images are
    SAVE_PATH = "ocr_warped.json"
    
    # Ensure the image directory exists before running
    if os.path.exists(IMG_DIR) or IMG_DIR == ".":
        run_batch_test(IMG_DIR, SAVE_PATH, total_images=36)
    else:
        print(f"Error: The directory '{IMG_DIR}' does not exist.")