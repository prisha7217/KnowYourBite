
import pandas as pd
import re
import json
import os

class RegulatoryDataHandler:
    def __init__(self, fssai_csv, keyword_csv, ins_csv):
        self.fssai_df = self._load_csv(fssai_csv)
        self.keyword_df = self._load_csv(keyword_csv)
        self.ins_df = self._load_csv(ins_csv)
        
        self.keyword_map = self._build_keyword_map()
        self.ins_map = self._build_ins_map()
        self.cat_name_map = self._build_cat_name_map()


    def _load_csv(self, path):
        try:
            # Try latin1 first as it's cleaner for this legacy data
            df = pd.read_csv(path, encoding='latin1')
        except:
            df = pd.read_csv(path, encoding='utf-8', errors='replace')
        
        # Robust Column Normalization (The Fix)
        # Remove BOM, then remove newlines/returns inside headers
        df.columns = df.columns.str.strip().str.replace('ï»¿', '').str.replace('\ufeff', '')
        df.columns = df.columns.str.replace(r'[\r\n]+', ' ', regex=True)
        
        # Standardize 'Category Code' to 'Category_Code'
        new_cols = []
        for c in df.columns:
            c_clean = c.strip()
            # Check for various forms of "INS Number"
            if "Category" in c_clean and "Code" in c_clean:
                new_cols.append("Category_Code")
            elif "Category" in c_clean and "Name" in c_clean:
                new_cols.append("Category_Name")
            elif "Number" in c_clean and ("INS" in c_clean or c_clean == "Number"):
                new_cols.append("INSNumber")
            else:
                new_cols.append(c_clean)
        df.columns = new_cols
        
        # Cast Category_Code to string immediately
        if "Category_Code" in df.columns:
            df["Category_Code"] = df["Category_Code"].astype(str).str.strip()
            
        return df

    def _build_keyword_map(self):
        """Map keywords (lower) to list of Category Codes."""
        m = {}
        if "Keywords (for matching / explanation)" not in self.keyword_df.columns:
            return m
            
        for _, row in self.keyword_df.iterrows():
            cat = row.get("Category_Code")
            kws = str(row.get("Keywords (for matching / explanation)", "")).split(",")
            for k in kws:
                k = k.strip().lower()
                if len(k) > 2:
                    if k not in m: m[k] = []
                    m[k].append(cat)
        return m
    
    def _build_ins_map(self):
        """Map extracted INS number to Name."""
        m = {}
        # Relaxed check
        col = "INSNumber" if "INSNumber" in self.ins_df.columns else "Number"
        if col not in self.ins_df.columns: 
             return m
             
        for _, row in self.ins_df.iterrows():
            ins = str(row.get(col, "")).strip()
            name = str(row.get("Food Additive Name", "")).strip()
            if ins:
                m[ins] = name
        return m

    def _build_name_map(self):
        """Map Additive Name (lower) to INS Number."""
        m = {}
        # Relaxed check
        col = "INSNumber" if "INSNumber" in self.ins_df.columns else "Number"
        if col not in self.ins_df.columns: 
             return m
             
        for _, row in self.ins_df.iterrows():
            ins = str(row.get(col, "")).strip()
            # Normalize name: lowercase
            raw_name = str(row.get("Food Additive Name", "")).strip()
            if raw_name and ins:
                m[raw_name.lower()] = ins
        return m

    def _build_cat_name_map(self):
        m = {}
        if "Category_Name" in self.fssai_df.columns:
            for _, r in self.fssai_df.iterrows():
                m[r["Category_Code"]] = r["Category_Name"]
        return m

    def _build_ins_cat_map(self):
        """Map INS Number to set of Allowed Category Codes (Voting Rights)."""
        m = {}
        # Iterate FSSAI dataframe to see where each INS is allowed
        # This allows additives to "Vote" for their valid categories
        if "INSNumber" not in self.fssai_df.columns:
            return m
            
        for _, row in self.fssai_df.iterrows():
            ins = str(row.get("INSNumber", "")).strip()
            cat = str(row.get("Category_Code", "")).strip()
            
            if ins and cat:
                if ins not in m: m[ins] = set()
                m[ins].add(cat)
        return m


class RegulatoryEngine:
    def __init__(self, data_handler, dataset_dir=None):
        self.data = data_handler
        self.dataset_dir = dataset_dir or os.path.join(os.getcwd(), "data")
        
        # Lazy load reverse map if not present (simple hack usually handled in DataHandler but let's check)
        if hasattr(self.data, "_build_name_map") and not hasattr(self.data, "name_to_ins_map"):
            self.data.name_to_ins_map = self.data._build_name_map()
        
        # Lazy load INS Voting Map
        if hasattr(self.data, "_build_ins_cat_map") and not hasattr(self.data, "ins_cat_map"):
            self.data.ins_cat_map = self.data._build_ins_cat_map()
            
        self._load_semantic_rules()

    def _extract_ins(self, text):
        found = set()
        t = text.lower()
        
        # --- CARAMEL COLOR ALIAS FIX ---
        # Map "caramel color" variations to 150d (Generic Safe Caramel)
        if "caramel color" in t or "caramel colour" in t:
             found.add("150d")
        # -------------------------------

        # Robust regex for INS/E-numbers
        patterns = [
            # 1. Standard Prefix (INS 415, E 150d)
            r"(?:ins|e)\s*(\d{3,4}[a-z]?)",
            
            # 2. Inside Parentheses alone ( (415) )
            r"\((\d{3,4}[a-z]?)\)",
            
            # 3. Number + Roman Suffix ( 500(i) )
            r"(\d{3,4})\s*\([ivx]+\)",
            
            # 4. Number + Letter Suffix ( 150d, 150 d )
            r"(\d{3,4})\s*[a-z]\b",
            
            # 5. Hyphenated ( - 415 )
            r"-\s*(\d{3,4})\b",
            
            # 6. Chained with or without suffixes ( 500(i) & 503(ii), 627 & 631 )
            r"(\d{3,4})(?:\([a-z]+\)|[a-z])?\s*(?:&|and|,)\s*(\d{3,4})(?:\([a-z]+\)|[a-z])?"
        ]
        
        # 1. Regex Search (Numbers)
        for pat in patterns:
            for m in re.findall(pat, t):
                if isinstance(m, tuple):
                    for part in m:
                        val = re.search(r"\d+", part)
                        if val: found.add(val.group())
                else:
                    val = re.search(r"\d+", m)
                    if val: found.add(val.group())
        
        # 2. Name Reverse Lookup (Strings)
        # Scan for known additive names in the text
        # Only check names > 3 chars to avoid false positives on short words
        for name, ins in self.data.name_to_ins_map.items():
            if len(name) > 3 and name in t:
                 found.add(ins)
        
        # Post-filter: only keep numbers that exist in our INS database
        found = {ins for ins in found if ins in self.data.ins_map}
        return sorted(found)

    def _find_contexts(self, ingredients_text, product_name=""):
        """
        Identify categories using a Consensus Scoring Algorithm.
        Score = (Name Match * 6) + (Ingredient Match * 2) + (INS Vote * 1)
        """
        scores = {} # Key: Category Code, Value: Score
        
        def add_score(cat, points):
            if not cat: return
            if cat not in scores: scores[cat] = 0
            scores[cat] += points

        # 1. Product Name Signal (Very High Weight)
        product_name_lower = product_name.lower()
        for keyword, cats in self.data.keyword_map.items():
            if keyword in product_name_lower:
                for c in cats:
                    add_score(c, 6)

        # 2. Ingredient Keyword Signal (Medium Weight)
        text_lower = ingredients_text.lower()
        for keyword, cats in self.data.keyword_map.items():
            if keyword in text_lower:
                for c in cats:
                    # Generic Keyword Filter is IMPLICITLY handled by voting.
                    add_score(c, 2)
                    
        # 3. INS Compatibility Voting (The Clean-Up Crew)
        # REFORM: Additives can ONLY vote for categories that are already "Seeded" by Keywords or Semantics.
        # This prevents "Leakage" (e.g., INS 501 voting for Fruit when only Noodle keywords exist).
        
        seeded_cats = set(scores.keys())
        # Also include ROOTS of seeded cats (e.g., if 1.1.2 is seeded, 1 is a valid target)
        for cat in list(seeded_cats):
            parts = cat.split('.')
            if len(parts) > 1:
                seeded_cats.add(parts[0])
                if len(parts) > 2:
                    seeded_cats.add(f"{parts[0]}.{parts[1]}")

        detected_ins_list = self._extract_ins(ingredients_text)
        for ins in detected_ins_list:
            allowed_cats = self.data.ins_cat_map.get(ins, set())
            for c in allowed_cats:
                 # Check if 'c' or its root is in seeded_cats
                is_supported = False
                if c in seeded_cats:
                    is_supported = True
                else:
                    # Check partial matches (e.g. if seed is "6.2", allows "6.2.1")
                    # Check parent matches (e.g. if seed is "6.2.1", allows "6") -> Supported by root logic above
                    parts = c.split('.')
                    root = parts[0]
                    if root in seeded_cats:
                        is_supported = True
                
                if is_supported:
                    # Only add finding to score if it's already in scores?
                    # No, we want to allow new sub-categories if the parent is seeded.
                    # But safest to just boost existing scores first.
                    # Let's stick to the plan: Vote adds to score.
                    if c not in scores: scores[c] = 0
                    add_score(c, 1)

        # --- SELECTION LOGIC ---
        if not scores:
            return set(), {} # Return empty set and empty scores dict
            
        # Strategy: Keep ALL matches.
        # Dominance logic in 'analyze' will separate Product Identity from Carry-Over/Ingredients.
        # We need low-scoring keyword matches (e.g. "Flour" score 2) to survive as Carry-Over candidates
        # even if the Product Identity (e.g. "Cookie" score 150) is massive.
        
        final_cats = set()
        for cat, score in scores.items():
            if score > 0:
                final_cats.add(cat)
                
        return final_cats, scores

    def _find_formulation_contexts(self, text):
        """Deprecated: Logic is now handled by Consensus Scoring in _find_contexts."""
        return set()

    def _is_contradicted(self, category_code, text):
        """Deprecated: Scoring system handles pruning automatically."""
        return False

    def _load_semantic_rules(self):
        """Loads token_map.json and category_rules.json"""
        import json
        try:
            with open(os.path.join(self.dataset_dir, "token_map.json"), "r") as f:
                self.token_map = json.load(f)
            with open(os.path.join(self.dataset_dir, "category_rules.json"), "r") as f:
                self.category_rules = json.load(f)
            print("INFO: Semantic Rules Loaded Successfully.")
        except Exception as e:
            print(f"ERROR: Failed to load semantic rules: {e}")
            self.token_map = {}
            self.category_rules = {}

    def _tokenize_ingredients(self, ingredients_text):
        """
        Converts raw ingredient text into a set of (Token, Role) tuples.
        Example: "Milk, Sugar, Stabilizer" -> {("MILK_FLUID", "STRUCTURAL"), ("SUGAR", "STRUCTURAL"), ("STABILIZER", "INCIDENTAL")}
        """
        tokens = set()
        text_lower = ingredients_text.lower()
        
        # Normalize E-numbers to INS-numbers for token matching
        # "e 440" -> "ins 440", "e440" -> "ins 440"
        import re
        text_lower = re.sub(r'\be\s*(\d+)', r'ins \1', text_lower)
        text_lower = re.sub(r'\be(\d+)', r'ins \1', text_lower)
        
        # Simple extraction by checking if known terms exist in the text
        for token_name, data in self.token_map.items():
            role = data.get("role", "INCIDENTAL")
            for term in data.get("terms", []):
                if term in text_lower: # basic substring match
                    tokens.add((token_name, role))
                    break # One match per token type is sufficient for presence
        
        return tokens

    def _apply_semantic_rules(self, tokens):
        """
        Evaluates tokens against category_rules.json.
        Returns a dictionary {category_code: match_score}
        match_score is largely based on Priority.
        """
        matches = {}
        
        # We generally care about STRUCTURAL tokens for purity checks,
        # but for Inference Rules (like Noodles), we might need INCIDENTAL tags (like Acidity Regulator).
        structural_tokens = {t[0] for t in tokens if t[1] == "STRUCTURAL"}
        all_token_names = {t[0] for t in tokens}
        
        for cat_code, data in self.category_rules.items():
            rules = data.get("rules", [])
            for rule in rules:
                priority = rule.get("priority", 0)
                
                # 1. Must Contain All (Check against ALL tokens)
                required = rule.get("must_contain_all", [])
                if not all(req in all_token_names for req in required):
                    continue # Rule failed
                
                # 2. Must Contain One Of (Check against ALL tokens)
                one_of = rule.get("must_contain_one_of", [])
                if one_of and not any(opt in all_token_names for opt in one_of):
                    continue # Rule failed
                
                # 3. Cannot Contain Any (Check against ALL tokens for safety)
                forbidden = rule.get("cannot_contain_any", [])
                if any(forb in all_token_names for forb in forbidden):
                    continue # Rule failed (Disqualified)

                # 4. Max Ingredients Limit (Heuristic for Pure products - keep restricted to STRUCTURAL)
                # "Milk" shouldn't fail just because it has "Vitamin A" (Incidental)
                max_limit = rule.get("max_ingredients_limit")
                if max_limit and len(structural_tokens) > max_limit:
                    continue

                matches[cat_code] = priority
        
        return matches

    def _check_alcohol_gate(self, text):
        """
        Hard Exclusion Gate for Alcoholic Beverages (14.2).
        Returns True if Alcohol is detected, False otherwise.
        """
        # Strict Alcohol Keywords
        keywords = ['alcohol', 'ethanol', 'ethyl alcohol', '% alc', 'abv', 'proof', '% v/v']
        text_lower = text.lower()
        
        for k in keywords:
            # Check for generic word boundary or specific suffix
            if k in text_lower:
                return True
        return False

    def analyze(self, ingredients_text, product_name=""):
        # --- ALCOHOL GATE CHECK ---
        is_alcoholic = self._check_alcohol_gate(ingredients_text + " " + product_name)
        # --------------------------

        detected_ins = self._extract_ins(ingredients_text)
        
        # --- NEW SEMANTIC ENGINE ---
        tokens = self._tokenize_ingredients(ingredients_text)
        rule_matches = self._apply_semantic_rules(tokens)
        
        # Convert rule matches to the format expected by the rest of the engine
        # We treat rule matches as "High Confidence" signals.
        # If we have rule matches, they largely supersede generic keyword scoring.
        
        semantic_cats = set(rule_matches.keys())
        # ---------------------------

        # 1. Multi-Source Context Discovery (Legacy + Semantic)
        keyword_cats, cat_scores = self._find_contexts(ingredients_text, product_name)
        formulation_cats = self._find_formulation_contexts(ingredients_text + " " + product_name)
        
        # Merge Semantic Signals
        # If Semantic Rules found something, give them a massive score boost in the legacy system
        if semantic_cats:
            print(f"DEBUG: Semantic Rules Matched: {semantic_cats}")
            for cat in semantic_cats:
                # Add a significant score based on rule priority, default to 50 if no priority
                score_boost = rule_matches.get(cat, 0) + 50 
                cat_scores[cat] = cat_scores.get(cat, 0) + score_boost # Massive boost
        
        plausible_cats = keyword_cats.union(formulation_cats).union(semantic_cats)

        # --- ALCOHOL GATE ENFORCEMENT ---
        if not is_alcoholic:
            # Prune 14.2 if it exists
            if "14.2" in plausible_cats:
                print("DEBUG: Pruning Category 14.2 (Alcoholic) due to Alcohol Gate.")
                plausible_cats.discard("14.2")
                if "14.2" in cat_scores: del cat_scores["14.2"]
                # Also remove from valid_roots later if needed, but plausible_cats drives it
        # --------------------------------
        
        anchor_roots = set()
        for c in plausible_cats:
            if c:
                anchor_roots.add(c.split(".")[0])
        
        # --- DOMINANCE HIERARCHY FILTER ---
        DOMINANT_ROOTS = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "13", "14", "15"}
        
        dominant_candidates = [r for r in anchor_roots if r in DOMINANT_ROOTS]
        
        # Special Logic for Category 1 dominance if semantic match exists
        if any(c.startswith("1.") for c in semantic_cats):
             dominant_candidates.append("1")
        
        valid_roots = set()
        if dominant_candidates:
            ROOT_WEIGHTS = {"12": 0.4} 
            
            def get_root_score(root):
                total = 0
                for c, s in cat_scores.items():
                    if c.startswith(root + "."):
                        total += s
                    elif c == root:
                        total += s
                
                # Apply Weighting
                weight = ROOT_WEIGHTS.get(root, 1.0)
                return total * weight
            
            # Find Best Dominant
            best_root = max(dominant_candidates, key=get_root_score)
            
            # Keep ONLY the Best Dominant (and maybe second best if very close? No, strict.)
            valid_roots.add(best_root)
        else:
            # Fallback: No Dominant Container detected. Keep all.
            valid_roots = anchor_roots

        # Identify Carry-Over Roots (Suppressed Candidates)
        # These are roots that were plausible (consensual) but lost to Dominance.
        # We check them if the primary context forbids an additive.
        carry_over_roots = anchor_roots - valid_roots

        results = {}
        
        for ins in detected_ins:
            notes = set() # Initialize per additive
            # Query FSSAI Table for this INS: Union of Specific AND Parent
            # 1. Normalize column (Remove .0 suffix)
            normalized_col = self.data.fssai_df["INS_No"].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
            norm_ins = str(ins).strip()
            
            # 2. Calculate Base INS (Parent)
            base_ins = re.sub(r'\(.*?\)|[a-z]+$', '', norm_ins).strip()
            
            # 3. Build Query Mask
            # Match Exact INS
            mask = (normalized_col == norm_ins)
            
            # Match Parent INS (if different)
            has_parent = (base_ins and base_ins != norm_ins)
            if has_parent:
                mask = mask | (normalized_col == base_ins)
            
            # 4. Execute Query
            ins_rows = self.data.fssai_df[mask]
            
            # 5. Add Note if Parent Logic likely applied
            # (If parent rows exist, we assume they contribute)
            if has_parent and not ins_rows.empty:
                # Check if parent actually exists to avoid adding note if only child exists
                parent_exists = not self.data.fssai_df[normalized_col == base_ins].empty
                if parent_exists:
                    notes.add(f"Includes limits from Parent INS {base_ins}")
            
            
            valid_limits = []
            carry_over_limits = [] # Store potential carry-over limits
            # notes = set() # MOVED UP to allow Parent Note preservation.
            
            for _, row in ins_rows.iterrows():
                cc = str(row["Category_Code"]).strip()
                row_root = cc.split(".")[0]
                
                lvl = str(row.get("Max_Level", "GMP")).strip()
                note = str(row.get("Notes", "")).strip()
                if note.lower() == "nan": note = ""

                # Check Valid (Dominant) Roots
                if row_root in valid_roots:
                    valid_limits.append({"cat": cc, "limit": lvl})
                    if note: notes.add(note)
                
                # Check Carry-Over (Suppressed) Roots
                elif row_root in carry_over_roots:
                    carry_over_limits.append({"cat": cc, "limit": lvl})

            final_limits = []
            is_carry_over = False
            
            if valid_limits:
                final_limits = valid_limits
            elif carry_over_limits:
                final_limits = carry_over_limits
                is_carry_over = True
                notes.add("Potential Carry-Over from Ingredients")

            grouped_limits = {}
            for item in final_limits:
                parts = item["cat"].split(".")

                if len(parts) >= 2:
                    key = f"{parts[0]}.{parts[1]}" # e.g. "1.6"
                else:
                    key = parts[0] # e.g. "1"
                    
                if key not in grouped_limits: grouped_limits[key] = set()
                grouped_limits[key].add(item["limit"])
            
            # Format the output string
            limit_strings = []
            
            # Helper to get name
            def get_cat_name(code):
                # Try exact match
                if code in self.data.cat_name_map: 
                     name = self.data.cat_name_map[code]
                     # Truncate very long names
                     if len(name) > 30: return name[:27] + "..."
                     return name
                
                # If Level 2 code not found, try Level 1 parent name
                root = code.split(".")[0]
                defaults = {
                    "1": "Dairy", "2": "Fats/Oils", "3": "Edible Ice", "4": "Fruit/Veg",
                    "5": "Confectionery", "6": "Cereals", "7": "Bakery", "8": "Meat",
                    "9": "Fish", "10": "Eggs", "11": "Sweeteners", "12": "Salt/Sauces",
                    "13": "Special", "14": "Beverages", "15": "Snacks"
                }
                return defaults.get(root, f"Cat {code}")

            for key, limits_set in grouped_limits.items():
                name = get_cat_name(key)
                ls = sorted(list(limits_set))
                limit_strings.append(f"{name} ({key}): {', '.join(ls)}")
            
            # Sort strings for consistent output? (Optional but good)
            limit_strings.sort()

            if not limit_strings:
                limit_summary = "N/A"
                status = "Not Explicitly Allowed"
            else:
                limit_summary = " | ".join(limit_strings)
                status = "Permitted"

            results[ins] = {
                "plausible_max_levels": limit_summary,
                "notes": list(notes),
                "explanation": "range varies because regulatory category depends on formulation"
            }

        # Filter meta categories to match the logic applied
        active_contexts = {c for c in plausible_cats if c.split(".")[0] in valid_roots}

        # --- DIETARY CLASSIFICATION ---
        # Detect if Non-Veg likely
        non_veg_roots = {"8", "9", "10"} # Meat, Fish, Egg
        is_non_veg = any(r in non_veg_roots for r in anchor_roots)
        
        # Also check simple keywords in case category inference missed it (e.g. small % chicken)
        if not is_non_veg:
            nv_keywords = ["chicken", "pork", "beef", "lamb", "mutton", "fish", "egg", "meat", "poultry"]
            text_lower = ingredients_text.lower()
            if any(k in text_lower for k in nv_keywords):
                is_non_veg = True

        dietary_class = "Non-Vegetarian" if is_non_veg else "Vegetarian"

        return {
            "meta": {
                "product_name": product_name,
                "detected_additives": detected_ins,
                "context_categories": sorted(list(active_contexts)),
                "dietary_preference": dietary_class
            },
            "regulatory_analysis": results
        }
