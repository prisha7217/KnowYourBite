# slm_explainer.py
# ---------------------------------------------------------
# LOCAL SLM EXPLAINER (CPU SAFE, STABLE, UI-FRIENDLY)
# ---------------------------------------------------------

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# ---------------------------------------------------------
# LOAD MODEL (CPU SAFE)
# ---------------------------------------------------------
MODEL_NAME = "microsoft/phi-2"

print("Loading SLM model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32  # CPU safe
)

model.eval()
print("SLM model loaded")

# ---------------------------------------------------------
# MAIN EXPLAIN FUNCTION
# ---------------------------------------------------------
def explain(regulatory_result: dict) -> dict:
    """
    Takes regulatory engine output and returns:
    - clean 3-line dietary explanation
    - additives considered by the SLM
    """

    additives = regulatory_result.get("meta", {}).get("detected_additives", [])

    prompt = f"""
You are a food label assistant.

Based ONLY on the additives below, answer in EXACTLY 3 short lines.

Additives: {additives}

Format strictly as:
Classification: <Vegetarian / Non-vegetarian / Conditionally vegetarian>
Reason: <one short reason>
Concern: <one short dietary concern or None>

Rules:
- Do NOT explain your thinking
- Do NOT add extra text
- If unsure, say "Cannot be determined"
"""

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt")

    # Generate
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120,      # enough for 3 lines
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id
        )

    # Decode
    text = tokenizer.decode(output[0], skip_special_tokens=True)

    # ---------------------------------------------------------
    # POST-PROCESSING (CRITICAL)
    # ---------------------------------------------------------

    # Remove prompt echo
    if text.startswith(prompt):
        text = text[len(prompt):]

    # Clean + hard trim to 3 lines
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    clean_text = "\n".join(lines[:3])

    return {
        "slm_raw_output": clean_text,
        "slm_considered_additives": additives
    }