import cv2
import numpy as np
import os
import re
import logging
import logging
import psutil
from paddleocr import PaddleOCR

logging.getLogger("ppocr").setLevel(logging.ERROR)

class FoodLabelOCR:
    def __init__(self, lang='en', debug_dir='ocr_debug'):
        self.ocr_model = PaddleOCR(use_angle_cls=True, lang='en')
        self.debug_dir = debug_dir
        if not os.path.exists(self.debug_dir):
            os.makedirs(self.debug_dir)

    def save_step(self, image, step_name):
        pass

    def add_padding(self, image, padding=50):
        return cv2.copyMakeBorder(
            image, padding, padding, padding, padding,
            cv2.BORDER_CONSTANT, value=[255, 255, 255]
        )

    def log_memory(self, step_name, image=None):
        process = psutil.Process(os.getpid())
        mem = process.memory_info().rss / 1024 / 1024  # MB
        dims = f"{image.shape[:2]}" if image is not None else "N/A"
        print(f"[DIAGNOSIS] Step: {step_name} | Memory: {mem:.1f} MB | Dims: {dims}")

    def preprocess(self, image_path):
        self.log_memory("Start Preprocess")
        img = cv2.imread(image_path)
        if img is None:
            print("Error: Could not read image.")
            return None

        # Reverted downscaling logic as per user request
        # MAX_DIM = 2048 ... (removed)

        self.save_step(img, "01_original")
        self.log_memory("After Read", img)

        # 1. Perspective Correction
        warped = self._correct_perspective(img)
        self.save_step(warped, "02_warped_perspective")
        self.log_memory("After Perspective", warped)

        # 2. GATED Deblur
        gray_for_blur_check = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray_for_blur_check, cv2.CV_64F).var()

        if blur_score < 120:
            deblurred = self.mild_deblur(warped)
        else:
            deblurred = warped

        self.save_step(deblurred, "02b_deblurred")

        # --- 3. SMART CHANNEL ISOLATION (UPGRADED) ---
        b, g, r = cv2.split(deblurred)
        r_mean, g_mean, b_mean = np.mean(r), np.mean(g), np.mean(b)
        
        # Color-Aware selection: Use Green for warm colors (Red/Yellow/Orange)
        if r_mean > 110 and b_mean < 110:
            gray = g
        else:
            variances = [np.var(b), np.var(g), np.var(r)]
            gray = [b, g, r][np.argmax(variances)]

        # --- NEW: DYNAMIC RANGE STRETCH ---
        # This is the fix for dark-on-dark. It stretches the pixels so the 
        # darkest becomes 0 and lightest becomes 255 before checking polarity.
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

        # --- 4. IMPROVED POLARITY GUARD ---
        h, w = gray.shape
        # Individual edge means to avoid inhomogeneous shape errors
        top    = np.mean(gray[0:5, :])
        bottom = np.mean(gray[-5:, :])
        left   = np.mean(gray[:, 0:5])
        right  = np.mean(gray[:, -5:])
        avg_bg = (top + bottom + left + right) / 4.0

        # We lower the threshold to 110 to avoid mid-tone flip-flops
        if avg_bg < 110:
            print(f"[DEBUG] Dark BG detected ({avg_bg:.1f}). Inverting...")
            gray = cv2.bitwise_not(gray)
        else:
            print(f"[DEBUG] Light/Mid BG detected. No inversion.")

        self.save_step(gray, "03_best_contrast_channel")

        # --- 4b. YOUR ORIGINAL CLAHE (KEEPING IT GENTLE) ---
        clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(16, 16))
        clahe_img = clahe.apply(gray)
        gray_clahe = cv2.addWeighted(gray, 0.65, clahe_img, 0.35, 0)
        self.save_step(gray_clahe, "04_clahe_normalized")

        # 5. CONDITIONAL UPSCALING (CAPPED)
        upscaled = self._upscale_by_text_height(gray_clahe, target_height=32)
        
        # MEMORY OPTIMIZATION: Cap final image size to prevent OOM on large images
        up_h, up_w = upscaled.shape[:2]
        if max(up_h, up_w) > 1500:
            cap_scale = 1500 / max(up_h, up_w)
            upscaled = cv2.resize(upscaled, None, fx=cap_scale, fy=cap_scale, interpolation=cv2.INTER_AREA)
            print(f"[DEBUG] Post-upscale cap: {up_w}x{up_h} -> {upscaled.shape[1]}x{upscaled.shape[0]}")
        
        self.save_step(upscaled, "05_upscaled_resolution")
        self.log_memory("After Upscale", upscaled)

        # 6. DENOISE ONLY (NO MORPHOLOGY)
        denoised = cv2.fastNlMeansDenoising(upscaled, h=5)
        self.save_step(denoised, "06_denoised")
        self.log_memory("After Denoise", denoised)

        # 7. Padding (Final Step before OCR)
        padded = self.add_padding(denoised, padding=40)
        self.save_step(padded, "07_final_with_padding")
        self.log_memory("Final Preprocessed", padded)

        return padded

    def _correct_perspective(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # --- PHASE 1: Try Box Detection (Your original logic) ---
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        edged = cv2.Canny(blurred, 50, 150)
        cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        img_area = image.shape[0] * image.shape[1]
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

        for c in cnts:
            if cv2.contourArea(c) > (img_area * 0.1):
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                if len(approx) == 4:
                    # [Keep your existing warp logic here if a box is found]
                    pts = approx.reshape(4, 2)
                    rect = np.zeros((4, 2), dtype="float32")
                    s = pts.sum(axis=1); rect[0] = pts[np.argmin(s)]; rect[2] = pts[np.argmax(s)]
                    diff = np.diff(pts, axis=1); rect[1] = pts[np.argmin(diff)]; rect[3] = pts[np.argmax(diff)]
                    (tl, tr, br, bl) = rect
                    w = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
                    h = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
                    if w > 0 and h > 0:
                        M = cv2.getPerspectiveTransform(rect, np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32"))
                        return cv2.warpPerspective(image, M, (w, h))

        # --- PHASE 2: Fallback to Deskewing (For images like test34) ---
        # This detects the angle of the text lines and straightens them.
        coords = np.column_stack(np.where(edged > 0))
        if coords.size == 0:
            return image
        angle = cv2.minAreaRect(coords)[-1]
        
        # Adjust angle logic for cv2.minAreaRect behavior
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
            
        # Only rotate if the tilt is significant but not extreme
        if 0.5 < abs(angle) < 45:
            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            print(f"[DEBUG] No box found. Deskewing by {angle:.2f} degrees.")
            return rotated

        return image

    def _upscale_by_text_height(self, gray_img, target_height=32):
        _, binary = cv2.threshold(
            gray_img, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        heights = [
            cv2.boundingRect(c)[3]
            for c in contours
            if 6 < cv2.boundingRect(c)[3] < 120
        ]

        if heights:
            median_h = np.median(heights)
            if median_h < target_height:
                scale = min(1.6, target_height / median_h)
                return cv2.resize(
                    gray_img,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_CUBIC
                )

        return gray_img

    def mild_deblur(self, image):
        kernel = np.array([
            [0, -1,  0],
            [-1, 5, -1],
            [0, -1,  0]
        ])
        return cv2.filter2D(image, -1, kernel)
    
    def visualize_blocks(self, image, blocks, output_path="ocr_debug.jpg"):
        """Draws boxes and order numbers on the image for debugging."""
        vis_img = image.copy()
        for i, b in enumerate(blocks):
            # Draw the bounding box
            pts = np.array([
                [b["x_left"], b["y_top"]], [b["x_right"], b["y_top"]],
                [b["x_right"], b["y_bottom"]], [b["x_left"], b["y_bottom"]]
            ], np.int32)
            cv2.polylines(vis_img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            
            # Label with the sequence index
            cv2.putText(vis_img, str(i), (int(b["x_left"]), int(b["y_top"] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        cv2.imwrite(output_path, vis_img)
        print(f"[DEBUG] Visualized OCR result saved to {output_path}")

    def _is_section_header(self, text):
        return bool(re.match(r'^[A-Za-z ]{3,}:\s*$', text))

    def extract(self, image):
        if image is None: return ""
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        
        ocr_result = self.ocr_model.predict(image)
        if not ocr_result: return ""

        blocks = []
        for res in ocr_result:
            if isinstance(res, dict) and "rec_texts" in res:
                for t, b in zip(res["rec_texts"], res["dt_polys"]):
                    x_coords = [p[0] for p in b]
                    y_coords = [p[1] for p in b]
                    
                    # Calculate the center point for more stable sorting
                    blocks.append({
                        "text": t,
                        "x_left": min(x_coords),
                        "x_right": max(x_coords),
                        "y_top": min(y_coords),
                        "y_bottom": max(y_coords),
                        "y_center": sum(y_coords) / len(y_coords),
                        "height": max(y_coords) - min(y_coords)
                    })

        if not blocks: return ""

        # --- STEP A: COLUMN DETECTION ---
        # (Remains similar, but we sort by x_left first)
        blocks.sort(key=lambda b: b["x_left"])
        columns = []
        current_col = [blocks[0]]
        for i in range(1, len(blocks)):
            prev_b = current_col[-1]
            curr_b = blocks[i]
            # Threshold for column gap
            if curr_b["x_left"] - prev_b["x_right"] > (image.shape[1] * 0.15):
                columns.append(current_col)
                current_col = [curr_b]
            else:
                current_col.append(curr_b)
        columns.append(current_col)

        final_text_parts = []
        for col in columns:
            # --- STEP B: TILT-RESILIENT LINE GROUPING ---
            # 1. Sort primarily by Y, but we won't rely on it being perfect
            col.sort(key=lambda b: b["y_center"])
            
            lines = []
            if col:
                active_lines = [] # List of line groups
                
                for b in col:
                    matched = False
                    # Try to fit block into an existing line based on vertical overlap
                    for line in active_lines:
                        # Calculate average center of the current line group
                        line_y_center = sum(item["y_center"] for item in line) / len(line)
                        line_avg_height = sum(item["height"] for item in line) / len(line)
                        
                        # If the block is within 50-60% of the line's height vertically
                        if abs(b["y_center"] - line_y_center) < (line_avg_height * 0.5):
                            line.append(b)
                            matched = True
                            break
                    
                    if not matched:
                        active_lines.append([b])
                
                # Sort the detected lines vertically
                active_lines.sort(key=lambda l: sum(item["y_center"] for item in l) / len(l))
                
                # Sort blocks within each line horizontally
                for line in active_lines:
                    line.sort(key=lambda b: b["x_left"])
                    
                    line_str = " ".join([b["text"] for b in line])
                    if not line_str.strip().endswith(':'):
                        line_str += ","
                    lines.append(line_str)

            final_text_parts.append(" ".join(lines))

        full_output = " | ".join(final_text_parts)
        return re.sub(r',\s*,', ',', full_output).strip(' ,|')

# --- Usage ---
if __name__ == "__main__":
    pipeline = FoodLabelOCR()
    clean_image = pipeline.preprocess(r"testing_images\test14.jpeg")
    if clean_image is not None:
        text = pipeline.extract(clean_image)
        print(f"\nExtracted Ingredients:\n{text}")
