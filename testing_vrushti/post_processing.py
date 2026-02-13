import re

import pandas as pd

from rapidfuzz import process, fuzz



class IngredientRefiner:

    def __init__(self, master_path, ins_path, keyword_path):

        self.master_df = pd.read_csv(master_path)

        self.ins_df = pd.read_csv(ins_path)

        self.cat_df = pd.read_csv(keyword_path)



        self.master_list = self.master_df.iloc[:, 0].dropna().str.lower().tolist()

       

        # Build word-level lookup for typo correction

        self.master_words = set()

        for ingredient in self.master_list:

            words = re.split(r'[\s,\-()]+', ingredient.lower())

            for word in words:

                if len(word) >= 2:  # Lowered from 3 to catch "il", "al", etc.

                    self.master_words.add(word)

       

        self.ins_lookup = {

            re.sub(r'\W+', '', str(k)).lower(): str(v).strip()

            for k, v in zip(self.ins_df.iloc[:, 0], self.ins_df.iloc[:, 1])

        }

        self.keywords = set(self.cat_df.iloc[:, 0].dropna().str.lower().tolist())



    def _fix_typos(self, text):

        """Fix typos at word level before matching phrases"""

        words = text.split()

        fixed_words = []

       

        for word in words:

            # Skip numbers and percentages

            if re.match(r'^\d+\.?\d*%?$', word):

                fixed_words.append(word)

                continue

           

            # Keep single letters as-is (will be filtered later if needed)

            if len(word) < 2:

                fixed_words.append(word)

                continue

           

            # If word is already in master words, keep it

            if word in self.master_words:

                fixed_words.append(word)

                continue

           

            # Try fuzzy match against master words

            match_data = process.extractOne(

                word,

                list(self.master_words),

                scorer=fuzz.ratio,

                score_cutoff=65  # Even lower for catching "il" → "chilli"

            )

           

            if match_data:

                fixed_words.append(match_data[0])

            else:

                fixed_words.append(word)

       

        return ' '.join(fixed_words)



    def _resolve(self, chunk):
        """Resolve chunk to ingredient, specifically capturing smushed INS suffixes."""
        chunk = chunk.strip().lower()
        if len(chunk) < 2:
            return None

        # 1. UPDATED INS MATCH: Capture suffixes AND Roman numerals in parentheses
        # Pattern: digits + optional letters + optional (roman numerals)
        # Handles: 503(ii), 500(ii), 450(i), 150c
        ins_match = re.search(r'(\d{3,4})([a-z]+)?(?:\s?\((i+v?|v?i+)\))?', chunk)
        
        if ins_match:
            digits = ins_match.group(1)
            suffix = ins_match.group(2) or ''
            roman = ins_match.group(3) or ''
            
            if digits in self.ins_lookup:
                # Reconstruct with the roman numeral if it exists
                full_suffix = f"{suffix}{roman}"
                return f"e{digits}{full_suffix}"

        # 2. Fix typos at word level (Proceed only if not an INS match)
        chunk_fixed = self._fix_typos(chunk)
        
        # 3. Try exact match after typo fixing
        if chunk_fixed in self.master_list:
            return chunk_fixed.title()
        
        # 4. Fuzzy match
        match_data = process.extractOne(
            chunk_fixed, 
            self.master_list, 
            scorer=fuzz.token_sort_ratio,
            score_cutoff=85
        )
        if match_data:
            return match_data[0].title()
            
        # 5. Keyword/Functional Class
        if chunk_fixed in self.keywords:
            return chunk_fixed.title()
        
        # 6. Recognized word check
        words = chunk_fixed.split()
        if len(words) >= 2 and all(w in self.master_words for w in words):
            return chunk_fixed.title()

        return None


    def _split_camelcase(self, text):
        """
        Split camelCase ONLY when both sides are valid master words.
        Example: redChilliPowder → red chilli powder
        """
        def replacer(match):
            word = match.group(0).lower()

            # Try all possible split points
            for i in range(3, len(word) - 2):
                left = word[:i]
                right = word[i:]

                if left in self.master_words and right in self.master_words:
                    return f"{left} {right}"

            return word  # leave unchanged if unsafe

        # Find long alphabetic tokens only
        return re.sub(r'\b[a-z]{6,}\b', replacer, text)


    def process_ocr(self, raw_ocr):

        if not raw_ocr or not isinstance(raw_ocr, str):
            return []

        # Initial cleanup

        cleaned = raw_ocr.lower()

        cleaned = self._split_camelcase(cleaned)


        # Remove common section headers

        cleaned = re.sub(r'\b(ingredients|noos|masala|tastemaker)\b', '', cleaned, flags=re.IGNORECASE)

       

        # Normalize separators - keep & as separator too

        cleaned = re.sub(r'[\n;•·*|@]', ',', cleaned)

        cleaned = cleaned.replace('[', '(').replace(']', ')')
        cleaned = cleaned.replace(' & ', ', ')  # Convert & to comma

       

        # Split by comma and brackets

        raw_chunks = re.split(r'[,()]', cleaned)

       

        # Better merging logic

        merged_chunks = []

        i = 0

        while i < len(raw_chunks):

            current = raw_chunks[i].strip()

           

            # Look ahead for single characters to merge

            while (
                i + 1 < len(raw_chunks)
                and re.fullmatch(r'[ivx]{1,3}[a-z]?', raw_chunks[i+1].strip())

            ):


                next_char = raw_chunks[i+1].strip()

                # Merge letters but skip obvious noise

                if next_char.isalpha() and next_char not in ['w']:

                    current += next_char

                    i += 1

                else:

                    break

           

            # Accept all non-empty chunks (even single words)

            if current:
                if (
                    re.fullmatch(r'[ivx]{1,3}[a-z]?', current)
                    and merged_chunks
                    and re.search(r'\d{3,4}$', merged_chunks[-1])
                ):
                    merged_chunks[-1] += current
                    i += 1
                    continue

                merged_chunks.append(current)

           

            i += 1



        final_list = []

        seen = set()

       

        for chunk in merged_chunks:

            chunk = chunk.strip()

           

            # Skip ONLY pure numbers with no context

            # Keep things like "508" (INS code) or "36.5%" (will be rejected by resolve)

            if re.match(r'^[\d\s%\.]+$', chunk) and '%' in chunk:

                continue  # Skip percentages

           

            resolved = self._resolve(chunk)
            if not resolved:
                continue

            if isinstance(resolved, list):
                for r in resolved:
                    key = r.lower()
                    if key not in seen:
                        seen.add(key)
                        final_list.append(r)
                continue

            key = resolved.lower()

            # If we already saw e150 but now see e150c → replace
            if key.startswith("e") and len(key) > 4:
                base = key[:4]  # e150
                if base in seen:
                    final_list = [x for x in final_list if x.lower() != base]
                    seen.remove(base)

            if key not in seen:
                seen.add(key)
                final_list.append(resolved)

       

        return final_list





if __name__ == "__main__":

    import json



    try:

        processor = IngredientRefiner(

            master_path='master_ingredients.csv',

            ins_path='ins_codes.csv',

            keyword_path='category_keywords.csv'

        )

        print("[INFO] Datasets loaded successfully.")

    except Exception as e:

        print(f"[ERROR] Could not load CSV files: {e}")

        exit()



    hardcoded_ocr = """NGREDIENTS:Chocofiling (36%)Sugar, Edible Vegetable Oil (Palm), CocoSolids, Emulsifier (INS322), EdibleCommonSalt,VanillinFlavour], Refined, WheatFlour (Maida),HydrogenatedVegetable Oils, Sugar, Starch, Milk Solids, InvertSyrup, Bufter, CocoaSolids(.3%),LiquidGlucose, EdibleCommanSalt, Emulsifier(NS322),RaisingAgent-[INS500(ii),INS503(ii)],flavours."""



    print("\n" + "="*30)

    print("RAW OCR INPUT:")

    print(hardcoded_ocr)

    print("="*30)



    structured_output = processor.process_ocr(hardcoded_ocr)



    print("\nCLEANED STRUCTURED OUTPUT:")

    print(json.dumps(structured_output, indent=4))

    print(f"\nTotal ingredients found: {len(structured_output)}")