from flask import Flask, request, jsonify, render_template_string
from regulatory_engine import RegulatoryDataHandler, RegulatoryEngine
import os
from slm_explainer import explain

app = Flask(__name__)

# ---------------------------------------------------------
# INITIALIZE ENGINE (ONCE)
# ---------------------------------------------------------
DATA_DIR = os.getcwd()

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
  <title>KnowYourBite – Contextual Regulatory Lookup</title>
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
      font-size: 12px;
      margin-left: 10px;
    }

    .status-ok {
      background: #d4edda;
      color: #155724;
    }

    .status-warn {
      background: #fff3cd;
      color: #856404;
    }

    .loading {
      text-align: center;
      color: #666;
    }
  </style>
</head>

<body>
<div class="container">
  <h1>KnowYourBite - Contextual Regulatory Lookup</h1>
  <p style="color:#666;">
    Checks detected additives against ingredient-derived contexts.
  </p>

  <label><b>Product Name</b></label>
  <input id="product_name" placeholder="e.g. Strawberry Milk Shake" />

  <label><b>Ingredients List</b></label>
  <textarea id="ingredients" rows="5"
    placeholder="e.g. Milk, Sugar, Emulsifier (INS 471)"></textarea>

  <button onclick="analyze()">Check Regulations</button>

  <div id="output" class="output"></div>
</div>

<script>
function analyze() {
  const output = document.getElementById("output");
  output.innerHTML = '<div class="loading">Searching Regulations...</div>';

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

  /* ---------- CONTEXT ---------- */
  if (data.meta) {
    html += "<div class='section'>";
    html += "<div class='section-title'>Analysis Context</div>";
    html += "<div class='meta-item'><span class='meta-label'>Contexts:</span> "
         + (data.meta.context_categories || []).join(", ") + "</div>";
    html += "<div class='meta-item'><span class='meta-label'>Detected Additives:</span> "
         + (data.meta.detected_additives || []).join(", ") + "</div>";
    html += "</div>";
  }

  /* ---------- REGULATORY RESULTS ---------- */
  if (data.regulatory_analysis) {
    html += "<div class='section'>";
    html += "<div class='section-title'>Regulatory Limits</div>";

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

  /* ---------- AI / SLM EXPLANATION ---------- */
  if (data.slm_explanation) {
    html += "<div class='section'>";
    html += "<div class='section-title'>AI Dietary & Regulatory Explanation</div>";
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

    # 1️⃣ Run deterministic regulatory engine
    result = agent.analyze(
        ingredients_text=ingredients,
        product_name=product_name
    )

    # 2️⃣ SLM EXPLANATION (FACT-GROUNDED, EXPLANATION ONLY)
    try:
        print("Calling SLM...")
        slm_result = explain(result)
        result["slm_explanation"] = slm_result["slm_raw_output"]
    except Exception as e:
        print("SLM failed:", e)
        result["slm_explanation"] = None

    # 3️⃣ Return final response
    return jsonify(result)

# ---------------------------------------------------------
# RUN APP
# ---------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)