import json
import re

class FoodLabelEvaluator:
    def __init__(self):
        # UPDATED REGEX: Looks for ANY 1-4 letter prefix followed by 3-4 digits
        # This catches "Fins 150", "1NS 322", "E 150c", etc.
        self.ins_pattern = re.compile(r'(?:[a-z]{1,4})\s?(\d{3,4})\s?([a-z1l]{1,4})?(?:\s?\(([ivx1l\s]+)\))?', re.I)
        
    def normalize_ins_code(self, digits, suffix, roman):
        """Standardizes messy OCR characters into clean INS format."""
        digits = str(digits)
        suffix = (suffix or "").lower().replace('1', 'i').replace('l', 'i')
        roman = (roman or "").lower().replace('1', 'i').replace('l', 'i').replace(' ', '')
        return f"e{digits}{suffix}{roman}"

    def get_ins_from_raw_string(self, raw_text):
        """Extracts and normalizes INS codes from Ground Truth or Raw OCR."""
        found = self.ins_pattern.findall(raw_text.lower())
        results = set()
        for d, s, r in found:
            results.add(self.normalize_ins_code(d, s, r))
        return results

    def get_ins_from_list(self, ingredient_list):
        """Extracts INS codes from your already processed 'eXXX' list."""
        return {item.lower() for item in ingredient_list if re.match(r'^e\d{3}', item.lower())}

    def _levenshtein_distance(self, s1, s2):
        if len(s1) < len(s2): return self._levenshtein_distance(s2, s1)
        if len(s2) == 0: return len(s1)
        prev_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            curr_row = [i + 1]
            for j, c2 in enumerate(s2):
                curr_row.append(min(prev_row[j+1]+1, curr_row[j]+1, prev_row[j]+(c1!=c2)))
            prev_row = curr_row
        return prev_row[-1]

    def calculate_metrics(self, pred_ingredients, gt_raw_text):
        # 1. INS METRICS
        gt_ins = self.get_ins_from_raw_string(gt_raw_text)
        pred_ins = self.get_ins_from_list(pred_ingredients)
        ins_hits = gt_ins.intersection(pred_ins)
        ins_recall = (len(ins_hits) / len(gt_ins)) * 100 if gt_ins else 100.0
        
        # 2. TOKEN METRICS (Jaccard/F1)
        # Using a helper for cleaning tokens (as per your original _get_tokens)
        def clean(t):
            t = re.sub(r'\d+%', '', str(t).lower())
            return {w for w in re.sub(r'[^a-z0-9\s]', ' ', t).split() if len(w) > 2}

        p_tokens = clean(" ".join(pred_ingredients))
        g_tokens = clean(gt_raw_text)
        
        tp = len(g_tokens.intersection(p_tokens))
        fp, fn = len(p_tokens - g_tokens), len(g_tokens - p_tokens)
        
        f1 = (2 * tp / (2 * tp + fp + fn)) * 100 if (2 * tp + fp + fn) > 0 else 0
        jac = (tp / len(p_tokens.union(g_tokens))) * 100 if p_tokens.union(g_tokens) else 0

        # 3. CER
        c_gt = re.sub(r'[^a-z0-9]', '', gt_raw_text.lower())
        c_p = re.sub(r'[^a-z0-9]', '', "".join(pred_ingredients).lower())
        dist = self._levenshtein_distance(c_gt, c_p)
        cer = (dist / len(c_gt)) * 100 if len(c_gt) > 0 else 0

        return {
            "ins_recall": round(ins_recall, 2),
            "jaccard_sim": round(jac, 2),
            "f1_score": round(f1, 2),
            "cer": round(cer, 2),
            "missing_ins": list(gt_ins - pred_ins)
        }

def run_test(processed_path, ground_truth_path):
    evaluator = FoodLabelEvaluator()
    with open(processed_path, 'r') as f: processed_data = json.load(f)
    with open(ground_truth_path, 'r') as f: gt_data = json.load(f)

    header = f"{'Image':<12} | {'INS Rec':<8} | {'Jac %':<7} | {'F1 %':<7} | {'CER %':<7} | {'Missing INS'}"
    print(header)
    print("-" * len(header))

    metrics_store = {"ins": [], "jac": [], "f1": [], "cer": []}
    
    for img_name, gt_content in gt_data.items():
        if img_name in processed_data:
            pred_list = processed_data[img_name].get("ingredients", [])
            gt_text = gt_content.get("extracted_text", "")
            m = evaluator.calculate_metrics(pred_list, gt_text)
            
            metrics_store["ins"].append(m['ins_recall'])
            metrics_store["jac"].append(m['jaccard_sim'])
            metrics_store["f1"].append(m['f1_score'])
            metrics_store["cer"].append(m['cer'])
            
            missing = ",".join(m['missing_ins']) if m['missing_ins'] else "None"
            print(f"{img_name:<12} | {m['ins_recall']:>7}% | {m['jaccard_sim']:>6}% | {m['f1_score']:>6}% | {m['cer']:>6}% | {missing}")

    if metrics_store["ins"]:
        print("-" * len(header))
        print(f"AVERAGES:     INS: {sum(metrics_store['ins'])/len(metrics_store['ins']):.2f}% | "
              f"JAC: {sum(metrics_store['jac'])/len(metrics_store['jac']):.2f}% | "
              f"F1: {sum(metrics_store['f1'])/len(metrics_store['f1']):.2f}% | "
              f"CER: {sum(metrics_store['cer'])/len(metrics_store['cer']):.2f}%")

if __name__ == "__main__":
    run_test("labeled_blurry.json", "actual_blurry.json")