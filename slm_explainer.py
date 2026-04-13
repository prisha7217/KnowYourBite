import requests

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
OLLAMA_MODEL = "llama3.2"
OLLAMA_URL = "http://localhost:11434/api/generate"

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None


# ---------------------------------------------------------
# INTERNET CONTEXT (SAFE + CLEAN)
# ---------------------------------------------------------
def get_internet_context(additives: list) -> str:
    if not additives or not DDGS:
        return ""

    try:
        query = "dietary origin and health concerns of food additives: " + ", ".join(map(str, additives))
        results = DDGS().text(query, max_results=2)

        if not results:
            return ""

        context_lines = []
        for r in results:
            body = r.get("body", "").strip()
            if body:
                context_lines.append(body)

        # Keep context short → VERY IMPORTANT for SLM
        return "\n".join(context_lines[:2])

    except Exception as e:
        print("WARN: Web Search Failed:", e)
        return ""


# ---------------------------------------------------------
# MAIN EXPLAIN FUNCTION
# ---------------------------------------------------------
def explain(regulatory_result: dict, rag_context: str = "") -> dict:

    additives = regulatory_result.get("meta", {}).get("detected_additives", [])

    # Ensure additives is clean
    additives = [str(a).strip() for a in additives if a]

    internet_context = get_internet_context(additives)

    prompt = f"""
You are a food ingredient analysis assistant.

Your task is to explain EACH additive individually in a clear, detailed, and human-friendly way.

INPUT:
Additives: {additives}

Regulatory Context:
{rag_context}

Additional Context:
{internet_context}

OUTPUT:

Write a separate paragraph for EACH additive.

Each paragraph should:
- Focus on ONLY ONE additive
- Explain what it is and why it is used
- Mention its likely origin (plant, synthetic, animal, or mixed if known)
- Describe any dietary or health concerns
- Mention uncertainty if the origin or effects are not clearly defined

IMPORTANT RULES:

1. PARAGRAPH SEPARATION:
- Each additive MUST have its own paragraph
- Leave ONE blank line between paragraphs
- Do NOT merge multiple additives into one paragraph

2. CONTENT DEPTH:
- Each paragraph should be 3–5 sentences
- Be detailed but easy to understand

3. SOURCE CONTROL:
- Use ONLY the provided context
- Do NOT hallucinate unknown origins

4. UNCERTAINTY:
- If something is unclear, explicitly say so

5. STYLE:
- Natural, human-readable explanation
- No bullet points
- No headings
- No structured labels
- Just clean paragraphs

EXAMPLE STYLE:

Citric acid (INS 330) is commonly used as an acidity regulator to enhance flavor and preserve food. It is typically produced through fermentation of plant-based sugars, making it generally suitable for most diets. It is widely regarded as safe, although excessive consumption may contribute to dental enamel erosion. There is little uncertainty regarding its origin, though production methods may vary slightly.

Xanthan gum (INS 415) is a stabilizer and thickening agent used to improve texture in processed foods. It is produced through microbial fermentation, often using plant-derived sugars. While considered safe for most people, it may cause mild digestive discomfort in sensitive individuals. The exact fermentation substrates are not always specified, which introduces minor uncertainty.
"""

    try:
        print(f"Calling Ollama ({OLLAMA_MODEL})...")

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,   # 🔥 VERY IMPORTANT (reduces hallucination)
                    "top_p": 0.9
                }
            },
            timeout=120
        )

        response.raise_for_status()

        text = response.json().get("response", "").strip()

        # Cleanup: remove any accidental headings
        for bad in ["OUTPUT:", "Output:", "Answer:"]:
            if bad in text:
                text = text.split(bad)[-1].strip()

        # Final fallback safety
        if not text:
            text = "Unable to generate explanation due to insufficient data."

    except Exception as e:
        print("Ollama failed (is it running?):", e)
        text = "Analysis unavailable. Ensure Ollama is running and model is installed."

    return {
        "slm_raw_output": text,
        "slm_considered_additives": additives
    }