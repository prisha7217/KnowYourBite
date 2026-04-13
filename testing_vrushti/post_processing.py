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

        # --- Change 4: Fix category keywords parsing ---
        # CSV rows contain comma-separated keyword lists; split them into individual words
        self.keywords = set()
        for row in self.cat_df.iloc[:, 0].dropna().tolist():
            for kw in str(row).split(','):
                kw = kw.strip().lower()
                if len(kw) > 2:
                    self.keywords.add(kw)

        # Compile allergen/disclaimer patterns once for reuse
        # --- Improvement 6: Tighter allergen filter ---
        # Use lookahead anchors so allergen phrases don't consume preceding INS codes
        self._allergen_pattern = re.compile(
            r'(?:'
            r'(?:^|[,.]\s*)allergen\s+(information|declaration|note)[:\s].*?(?=[,.]|$)|'
            r'(?:^|[,.]\s*)may\s+contain\s+.*?(?=[,.]|$)|'
            r'contains\s+(permitted\s+)?(natural\s+|artificial\s+)*(and\s+)?(synthetic\s+)?(food\s+)?colou?r(s|ing)?|'
            r'contains\s+(wheat|milk|soy|nut|egg|gluten|barley|sesame|tree\s*nut|cereals|sulphite)[\w\s,&]*(?=[,.]|$)|'
            r'(?:^|[,.]\s*)manufactured\s+on\s+equipment.*?(?=[,.]|$)|'
            r'numbers?\s+in\s+brackets.*?(?=[,.]|$)|'
            r'trans\s+fat\s+not\s+more.*?(?=[,.]|$)|'
            r'saturated\s+fat[i\s]*not\s+more.*?(?=[,.]|$)|'
            r'international\s+numbering\s+system.*?(?=[,.]|$)'
            r')',
            re.IGNORECASE
        )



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

           

            # --- Change 2: Length-aware fuzzy thresholds ---
            # Scale score cutoff based on word length to prevent short-word false matches
            if len(word) <= 3:
                cutoff = 100  # exact match only for very short words
            elif len(word) <= 5:
                cutoff = 80
            else:
                cutoff = 70

            match_data = process.extractOne(

                word,

                list(self.master_words),

                scorer=fuzz.ratio,

                score_cutoff=cutoff

            )

           

            if match_data:

                fixed_words.append(match_data[0])

            else:

                fixed_words.append(word)

       

        return ' '.join(fixed_words)



    def _resolve_single(self, chunk):
        """Core resolution logic for a single chunk (no sub-splitting).
        Returns a string ingredient name, an INS code, or None."""
        chunk = chunk.strip().lower()

        # --- Change 6: Tighter noise guard ---
        # Allow pure digits (potential INS codes) but reject other non-alpha chunks
        if len(chunk) < 2:
            return None
        if re.fullmatch(r'[^a-z0-9]*', chunk):
            return None

        # --- Improvement 2: OCR character confusion normalization ---
        # (Main normalization happens in process_ocr before lowercasing;
        #  this handles any remaining patterns in already-lowercase text)
        chunk = re.sub(r'(?<=\d)o(?=\d|\b|\()', '0', chunk)   # letter-o after digit → zero

        # 1. INS MATCH with normalized prefix handling
        # --- Improvement 1: Expanded OCR misread prefixes (added snd, ns) ---
        normalized_for_ins = re.sub(r'\b(fins|1ns|ins|sni|snd|lns|ns|e)\s*', '', chunk)
        # --- Improvement 4: Extended regex to capture letter suffixes in parens e.g. (e) ---
        ins_match = re.search(r'(\d{3,4})([a-z]*)?(?:\s?\(([ivx]+|[a-e])\))?', normalized_for_ins)
        
        if ins_match:
            digits = ins_match.group(1)
            raw_suffix = ins_match.group(2) or ''
            paren_content = ins_match.group(3) or ''
            
            # Determine if paren content is a roman numeral or a letter suffix
            if re.fullmatch(r'[ivx]+', paren_content):
                roman = paren_content
                paren_suffix = ''
            else:
                roman = ''
                paren_suffix = paren_content  # e.g. 'e' from 472(e)
            
            # Clean suffix: only keep valid INS suffixes (a-e, i-v)
            # Strip trailing noise like 's' from OCR (e.g. '322s' -> '322')
            suffix = ''
            for ch in raw_suffix:
                if ch in 'abcdeivx':
                    suffix += ch
                else:
                    break  # stop at first invalid char
            
            # Combine suffix from inline and parenthesized parts
            combined_suffix = suffix or paren_suffix
            
            # Check multiple key formats: full key first, then bare digits
            full_key = f"{digits}{combined_suffix}"
            if full_key in self.ins_lookup or digits in self.ins_lookup:
                full_suffix = f"{combined_suffix}{roman}"
                return f"e{digits}{full_suffix}"

        # 1b. Bare digit chunk (e.g. '330' after 'INS,' was split)
        bare_digits = re.fullmatch(r'(\d{3,4})', chunk.strip())
        if bare_digits and bare_digits.group(1) in self.ins_lookup:
            return f"e{bare_digits.group(1)}"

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


    def _resolve(self, chunk):
        """Resolve chunk to ingredient, with sub-splitting for long unresolved strings."""
        chunk = chunk.strip().lower()
        if len(chunk) < 2:
            return None

        # First, try resolving as a whole
        result = self._resolve_single(chunk)
        if result:
            return result

        # --- Change 7: Space-based sub-splitting for long unresolved chunks ---
        # When a chunk has 3+ words and didn't resolve as a whole,
        # try a sliding window (3 -> 2 -> 1 words) to extract individual ingredients
        words = chunk.split()
        if len(words) >= 3:
            results = []
            i = 0
            while i < len(words):
                matched = False
                for window in [3, 2, 1]:
                    if i + window <= len(words):
                        sub = ' '.join(words[i:i+window])
                        sub_resolved = self._resolve_single(sub)
                        if sub_resolved:
                            results.append(sub_resolved)
                            i += window
                            matched = True
                            break
                if not matched:
                    i += 1
            if results:
                return results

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


    def _is_likely_garbage(self, text):
        """Change 5: Post-resolution garbage filter.
        Returns True if a resolved phrase looks like noise."""
        words = text.lower().split()
        if len(words) > 5:
            known = sum(1 for w in words if w in self.master_words or w in self.keywords)
            return known / len(words) < 0.5
        return False


    def process_ocr(self, raw_ocr):

        # Initial cleanup

        # --- Improvement 2: OCR character confusion normalization ---
        # Must happen BEFORE .lower() so uppercase O is distinguishable from zero
        cleaned = re.sub(r'(?<=\d)O(?=\d|\b|\()', '0', raw_ocr)  # letter-O after digit → zero
        cleaned = re.sub(r'(?<=\d)l(?=\d)', '1', cleaned)          # lowercase-L between digits → one

        cleaned = cleaned.lower()

        cleaned = self._split_camelcase(cleaned)


        # Remove common section headers

        cleaned = re.sub(r'\b(ingredients|noos|masala|tastemaker)\b', '', cleaned, flags=re.IGNORECASE)

        # --- Change 1: Allergen/disclaimer line filtering ---
        cleaned = self._allergen_pattern.sub('', cleaned)

       

        # Normalize separators - keep & as separator too

        cleaned = re.sub(r'[\n;•·*|@]', ',', cleaned)

        cleaned = cleaned.replace('[', '(').replace(']', ')')
        cleaned = cleaned.replace(' & ', ', ')  # Convert & to comma

        # --- INS Recall Fix: Rejoin 'INS, digits' patterns before splitting ---
        # Handles cases like 'INS, 330' or 'INS , 503(ii)' that get split by comma
        # --- Improvement 1: Added snd, ns to prefix list ---
        cleaned = re.sub(
            r'\b(ins|INS|Ins|sni|SNI|SND|snd|fins|Fins|1ns|lns|ns|NS|e|E)\s*,\s*(\d{3,4})',
            r'\1 \2', cleaned, flags=re.IGNORECASE
        )

       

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
                    # --- Change 5: Garbage filter ---
                    if key not in seen and not self._is_likely_garbage(r):
                        seen.add(key)
                        final_list.append(r)
                continue

            key = resolved.lower()

            # --- Change 5: Garbage filter ---
            if self._is_likely_garbage(resolved):
                continue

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



    hardcoded_ocr = """Whole Grains 24%, (Millets 16.0%, (Samal Flakes, Jowar Flakes), Rolled Oats, Brown Rice, Flakes), Honey, Oats Powder, Almond Butter 11.6%, Seeds 10.5 %, (Sunflower, Chia), Dark Chocolate, Paste 7.5% (Sugar, Edible Vegetable Fat), Cocoa Solids, Soy Lecithin &, Natural Vanilia), Fructo-, oligosacchrides, Date Paste, Date, Syrup, Cocoa Powder, Natural, Flavors (Chocolate, Rosemary, Extract), Gum Acacla."""



    print("\n" + "="*30)

    print("RAW OCR INPUT:")

    print(hardcoded_ocr)

    print("="*30)



    structured_output = processor.process_ocr(hardcoded_ocr)



    print("\nCLEANED STRUCTURED OUTPUT:")

    print(json.dumps(structured_output, indent=4))

    print(f"\nTotal ingredients found: {len(structured_output)}")