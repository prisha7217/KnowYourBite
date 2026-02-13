
import os
import sys
import psutil
import cv2
import traceback
from ocr_attempt3 import FoodLabelOCR

def print_memory(label):
    process = psutil.Process(os.getpid())
    mem = process.memory_info().rss / 1024 / 1024
    print(f"[DIAGNOSIS_MAIN] {label} | Memory: {mem:.1f} MB")

def main():
    image_path = "testing_images/lighting/test28.jpeg"
    if len(sys.argv) > 1:
        image_path = sys.argv[1]

    print(f"--- Starting Diagnosis for {image_path} ---")
    print_memory("Start")

    try:
        print("1. Initializing FoodLabelOCR...")
        pipeline = FoodLabelOCR()
        print_memory("After Init")

        print("2. Running Preprocess...")
        # Note: preprocess() now has internal logging too
        processed_img = pipeline.preprocess(image_path)
        
        if processed_img is None:
            print("ERROR: Preprocessing returned None")
            return

        print(f"Preprocessed Image Shape: {processed_img.shape}")
        print_memory("After Preprocess")

        print("3. Running Extract...")
        text = pipeline.extract(processed_img)
        print_memory("After Extract")

        print(f"--- SUCCESS ---")
        print(f"Extracted Text Length: {len(text)}")
        print(f"Text Preview: {text[:100] if text else 'EMPTY'}")

    except Exception:
        print("--- EXCEPTION CAUGHT ---")
        traceback.print_exc()

if __name__ == "__main__":
    main()
