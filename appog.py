from flask import Flask, request, jsonify, render_template_string
from regulatory_engine import RegulatoryDataHandler, RegulatoryEngine
import os
from slm_explainer import explain
from ml_health_scorer import infer_risk_score
from rag_engine import retrieve_context

app = Flask(__name__)

# ---------------------------------------------------------
# INITIALIZE ENGINE (ONCE)
# ---------------------------------------------------------
DATA_DIR = os.path.join(os.getcwd(), "data")

# 1. Deterministic Regulatory Engine
handler = RegulatoryDataHandler(
    f"{DATA_DIR}/Fssai_table_expanded.csv",
    f"{DATA_DIR}/foodcategory_compressed_keyword.csv",
    f"{DATA_DIR}/ins_codes_functional_class_dataset.csv"
)
agent = RegulatoryEngine(handler)

# ---------------------------------------------------------
# SIMPLE DEMO UI
# ---------------------------------------------------------

HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>KnowYourBite – ML & RAG Enhanced Lookup</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      padding: 20px;
      max-width: 1200px;
      margin: 0 auto;
      background: #f5f5f5;
    }

    .container {
      background: white;
      padding: 20px;
      border-radius: 8px;
      box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }

    textarea, input {
      width: 100%;
      padding: 8px;
      margin-top: 10px;
      border: 1px solid #ddd;
      border-radius: 4px;
    }

    button {
      margin-top: 15px;
      padding: 10px 20px;
      background: #0066cc;
      color: white;
      border: none;
      border-radius: 4px;
      cursor: pointer;
    }

    button:hover {
      background: #0052a3;
    }

    .output {
      margin-top: 30px;
    }

    .section {
      margin: 20px 0;
      padding: 15px;
      background: #f9f9f9;
      border-left: 4px solid #0066cc;
      border-radius: 4px;
    }

    .section-title {
      font-size: 18px;
      font-weight: bold;
      color: #0066cc;
      margin-bottom: 10px;
    }

    .meta-item {
      background: white;
      padding: 10px;
      border-radius: 4px;
      margin-bottom: 5px;
      border: 1px solid #eee;
    }

    .meta-label {
      font-weight: bold;
      color: #555;
    }

    .additive-card {
      background: white;
      padding: 15px;
      margin: 10px 0;
      border: 1px solid #ddd;
      border-radius: 4px;
    }

    .ins-header {
      font-weight: bold;
      font-size: 16px;
      color: #333;
    }

    .status-badge {
      display: inline-block;
      padding: 4px 8px;
      border-radius: 4px;
      font-size: 14px;
      font-weight: bold;
      margin-top: 10px;
    }
    
    .tier-0 { background: #d4edda; color: #155724; } /* Low */
    .tier-1 { background: #fff3cd; color: #856404; } /* Medium */
    .tier-2 { background: #f8d7da; color: #721c24; } /* High */

    .loading {
      text-align: center;
      color: #666;
    }

    .rag-box {
      font-family: monospace;
      font-size: 12px;
      background: #eee;
      padding: 10px;
      border-radius: 4px;
      white-space: pre-wrap;
      max-height: 200px;
      overflow-y: auto;
    }
  </style>
</head>

<body>
<div class="container">
  <h1>KnowYourBite (RAG + ML Enhanced)</h1>
  <p style="color:#666;">
    Analyzes ingredients using ML Health Risk Scoring and RAG Regulatory Context.
  </p>

  <label><b>Product Name</b></label>
  <input id="product_name" placeholder="e.g. Strawberry Milk Shake" />

  <label><b>Ingredients List</b></label>
  <textarea id="ingredients" rows="5"
    placeholder="e.g. Milk, Sugar, Emulsifier (INS 471)"></textarea>

  <button onclick="analyze()">Check Product</button>

  <div id="output" class="output"></div>
</div>

<script>
function analyze() {
  const output = document.getElementById("output");
  output.innerHTML = '<div class="loading">Running ML Inference and RAG Search...</div>';

  fetch("/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ingredients: document.getElementById("ingredients").value,
      product_name: document.getElementById("product_name").value
    })
  })
  .then(res => res.json())
  .then(data => {
    output.innerHTML = formatResult(data);
  })
  .catch(err => {
    output.innerHTML = "<div style='color:red'>" + err + "</div>";
  });
}

function formatResult(data) {
  let html = "";

  /* ---------- ML HEALTH RISK SCORE ---------- */
  if (data.health_risk) {
    html += "<div class='section' style='border-left-color: #28a745;'>";
    html += "<div class='section-title'>ML Health Risk Score</div>";
    
    const tier = data.health_risk.tier_id;
    const score = data.health_risk.estimated_score;
    const label = data.health_risk.tier_label;
    
    html += `<div class='status-badge tier-${tier}'>`;
    html += `Risk Tier: ${label} (Score: ${score}/100)</div>`;
    
    if (data.health_risk.is_ml_prediction) {
      html += " <small style='color:green;'>✓ Random Forest Prediction</small>";
    }
    html += "</div>";
  }

  /* ---------- RAG CONTEXT ---------- */
  if (data.rag_context) {
    html += "<div class='section' style='border-left-color: #f6a821;'>";
    html += "<div class='section-title'>RAG Retrieved Regulatory Context</div>";
    html += "<div class='rag-box'>" + data.rag_context + "</div>";
    html += "</div>";
  }

  /* ---------- CONTEXT / DETERMINISTIC ---------- */
  if (data.meta) {
    html += "<div class='section'>";
    html += "<div class='section-title'>Deterministic Categories</div>";
    html += "<div class='meta-item'><span class='meta-label'>Contexts:</span> "
         + (data.meta.context_categories || []).join(", ") + "</div>";
    html += "<div class='meta-item'><span class='meta-label'>Detected Additives (INS):</span> "
         + (data.meta.detected_additives || []).join(", ") + "</div>";
    html += "</div>";
  }

  /* ---------- REGULATORY RESULTS ---------- */
  if (data.regulatory_analysis) {
    html += "<div class='section'>";
    html += "<div class='section-title'>FSSAI Additive Limits</div>";

    for (let ins in data.regulatory_analysis) {
      const info = data.regulatory_analysis[ins];
      html += "<div class='additive-card'>";
      html += "<div><span class='ins-header'>INS " + ins + "</span></div>";
      html += "<div>Plausible Limits: <b>" + info.plausible_max_levels + "</b></div>";
      html += "<div><i>" + info.explanation + "</i></div>";
      html += "</div>";
    }

    html += "</div>";
  }

  /* ---------- AI / SLM EXPLANATION (RAG ENHANCED) ---------- */
  if (data.slm_explanation) {
    html += "<div class='section' style='border-left-color: #6f42c1;'>";
    html += "<div class='section-title'>SLM Explanation (RAG-Grounded)</div>";
    html += "<div style='background:white;padding:12px;border-radius:6px;line-height:1.6'>";
    html += data.slm_explanation.replace(/\\n/g, "<br>");
    html += "</div></div>";
  }

  return html;
}
</script>
</body>
</html>
"""

# ---------------------------------------------------------
# ROUTES
# ---------------------------------------------------------
@app.route("/")
def home():
    return render_template_string(HTML)


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(force=True)

    ingredients = data.get("ingredients", "").strip()
    product_name = data.get("product_name", "").strip()

    if not ingredients:
        return jsonify({"error": "Ingredients are required"}), 400

    # 1. Deterministic Analysis (Legacy)
    result = agent.analyze(
        ingredients_text=ingredients,
        product_name=product_name
    )
    
    contexts = result.get("meta", {}).get("context_categories", [])
    primary_category = contexts[0] if contexts else "UNKNOWN"
    additives = result.get("meta", {}).get("detected_additives", [])

    # 2. RAG Regulatory Context Retrieval
    print("Retrieving RAG Context...")
    try:
        rag_context = retrieve_context(product_name, ingredients)
        result["rag_context"] = rag_context
    except Exception as e:
        print("RAG Retrieval Failed:", e)
        rag_context = ""
    
    # 3. ML Health Risk Scoring
    print("Running ML Inference...")
    try:
        risk_score = infer_risk_score(additives, primary_category)
        result["health_risk"] = risk_score
    except Exception as e:
        print("ML Inference Failed:", e)

    # 4. SLM EXPLANATION (RAG-GROUNDED)
    try:
        print("Calling CPU SLM...")
        slm_result = explain(result, rag_context)
        result["slm_explanation"] = slm_result["slm_raw_output"]
    except Exception as e:
        print("SLM failed:", e)
        result["slm_explanation"] = None

    return jsonify(result)

# ---------------------------------------------------------
# RUN APP
# ---------------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)