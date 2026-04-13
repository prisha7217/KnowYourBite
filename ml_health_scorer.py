import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
MODEL_PATH = os.path.join(BASE_DIR, "storage", "health_risk_model.pkl")

# Known Additive Classifications (Heuristic)
BANNED_OR_CONCERNING = {'951', '950', '621', '110', '129', '102', '133', '211', '220', '250', '320', '321', '955', '954'}
ARTIFICIAL_COLORS_RANGE = range(100, 200)
PRESERVATIVES_RANGE = range(200, 300)
ANTIOXIDANTS_RANGE = range(300, 400)
SWEETENERS_RANGE = range(950, 970)

def is_in_range(ins, target_range):
    """Check if an INS number falls within a specific range (e.g. 100-199 for colors)."""
    try:
        # Strip letters e.g. '150d' -> '150'
        num = ''.join(filter(str.isdigit, str(ins)))
        if not num:
            return False
        return int(num) in target_range
    except:
        return False

def extract_features(additives, category_code):
    """
    Extracts ML features from a list of additives and the product's FSSAI category code.
    Returns a dictionary of features.
    """
    if isinstance(additives, str):
        # if reading from a saved CSV row where it might be a comma-separated string
        additives = [a.strip() for a in additives.split(',') if a.strip()]
    elif not isinstance(additives, (list, set)):
        additives = []

    num_additives = len(additives)
    
    num_colors = sum(1 for a in additives if is_in_range(a, ARTIFICIAL_COLORS_RANGE))
    num_preservatives = sum(1 for a in additives if is_in_range(a, PRESERVATIVES_RANGE))
    num_sweeteners = sum(1 for a in additives if is_in_range(a, SWEETENERS_RANGE))
    num_antioxidants = sum(1 for a in additives if is_in_range(a, ANTIOXIDANTS_RANGE))
    
    # Strip letters for concerning check
    num_concerning = sum(1 for a in additives if ''.join(filter(str.isdigit, str(a))) in BANNED_OR_CONCERNING)
    
    # Simple category risk based on processing level (Heuristic)
    # Roots: 1=Dairy, 4=Fruit/Veg, 14=Beverages, 15=Snacks, 5=Confectionery, 6=Cereal, 7=Bakery, 8=Meat
    cat_risk = 0
    cat_str = str(category_code)
    root = cat_str.split('.')[0] if cat_str else ""
    
    if root in ['4', '1', '9']: # Fresh fruit/veg, plain dairy, fish
        cat_risk = 1
    elif root in ['6', '7', '12']: # Cereals, Bakery, Sauces
        cat_risk = 3
    elif root in ['5', '14', '15', '8']: # Confectionery, Beverages, Snacks, Processed Meat
        cat_risk = 5
    else:
        cat_risk = 2 # Default

    return {
        'num_additives': num_additives,
        'num_colors': num_colors,
        'num_preservatives': num_preservatives,
        'num_sweeteners': num_sweeteners,
        'num_antioxidants': num_antioxidants,
        'num_concerning': num_concerning,
        'category_risk_level': cat_risk
    }

def calculate_heuristic_score(features):
    """
    Computes a 0-100 risk score based on heuristic rules.
    This serves as our 'ground truth' for training the ML model.
    """
    score = 0
    
    # 1. Volume of additives
    score += min(features['num_additives'] * 4, 20)
    
    # 2. Additive classes that are often debated
    score += min(features['num_colors'] * 10, 20)
    score += min(features['num_preservatives'] * 8, 16)
    score += min(features['num_sweeteners'] * 12, 24)
    
    # 3. Known highly concerning additives (e.g. Aspartame, MSG, certain dyes)
    score += min(features['num_concerning'] * 15, 30)
    
    # 4. Processing baseline from Category
    score += (features['category_risk_level'] * 4) # Up to 20
    
    # Cap at 100
    final_score = min(score, 100)
    
    # Convert to 3 tiers for classification label:
    # 0 = Low Risk (0-30)
    # 1 = Medium Risk (31-65)
    # 2 = High Risk (66-100)
    if final_score <= 30:
        tier = 0
    elif final_score <= 65:
        tier = 1
    else:
        tier = 2
        
    return final_score, tier

def generate_training_data():
    """
    Simulates a dataset of products by looking at the FSSAI allowed additives table.
    We group by Category_Code, and randomly sample subsets of allowed additives to simulate products.
    """
    print("Generating synthetic training data from FSSAI tables...")
    fssai_path = os.path.join(BASE_DIR, "data", "Fssai_table_expanded.csv")
    if not os.path.exists(fssai_path):
        print(f"Error: {fssai_path} not found.")
        return None

    # Load FSSAI table
    try:
        df = pd.read_csv(fssai_path, encoding='utf-8')
    except:
        df = pd.read_csv(fssai_path, encoding='latin1')

    # Normalize columns like the main engine
    df.columns = df.columns.str.strip().str.replace('ï»¿', '').str.replace('\ufeff', '')
    cols = []
    for c in df.columns:
        if "Category" in c and "Code" in c: cols.append("Category_Code")
        elif "INS" in c: cols.append("INSNumber")
        else: cols.append(c.strip())
    df.columns = cols

    if "Category_Code" not in df.columns or "INSNumber" not in df.columns:
        print("Missing required columns in Fssai_table_expanded.csv")
        return None

    # Group additives by category
    cat_additives = df.groupby("Category_Code")["INSNumber"].apply(lambda x: list(set(str(i).strip() for i in x if str(i) != 'nan'))).to_dict()

    training_records = []
    
    # Generate completely Synthetic Random Products to ensure wide distribution
    np.random.seed(42)
    categories = list(cat_additives.keys())
    
    # 1. Realistic products (samples from allowed lists)
    for cat, allowed in cat_additives.items():
        if not allowed: continue
        
        # Create 20 synthetic products for this category
        for _ in range(20):
            # Sample 0 to 8 additives
            num_to_pick = np.random.randint(0, min(9, len(allowed)+1))
            if num_to_pick > 0:
                picked = list(np.random.choice(allowed, num_to_pick, replace=False))
            else:
                picked = []
                
            features = extract_features(picked, cat)
            score, tier = calculate_heuristic_score(features)
            
            record = features.copy()
            record['Product_ID'] = f"prod_{len(training_records)}"
            record['Heuristic_Score'] = score
            record['Risk_Tier'] = tier
            record['Category_Code'] = cat
            record['Additives'] = ",".join(picked)
            training_records.append(record)
            
    # 2. Out-of-bounds / Risky products (injecting banned/concerning additives)
    all_ins = list(set([item for sublist in cat_additives.values() for item in sublist]))
    if not all_ins:
        all_ins = ['100', '150d', '951', '950', '621', '211', '110', '415', '320']
        
    for _ in range(500):
        cat = np.random.choice(categories) if categories else "15.0"
        num_to_pick = np.random.randint(3, 12)
        picked = list(np.random.choice(all_ins, num_to_pick, replace=True))
        
        features = extract_features(picked, cat)
        score, tier = calculate_heuristic_score(features)
        
        record = features.copy()
        record['Product_ID'] = f"prod_risk_{len(training_records)}"
        record['Heuristic_Score'] = score
        record['Risk_Tier'] = tier
        record['Category_Code'] = cat
        record['Additives'] = ",".join(picked)
        training_records.append(record)

    df_train = pd.DataFrame(training_records)
    print(f"Generated {len(df_train)} synthetic product records.")
    return df_train

def train_model():
    """Trains the Random Forest model and saves it."""
    df = generate_training_data()
    if df is None or len(df) == 0:
        print("Failed to generate training data.")
        return

    # Features (X) and Labels (y)
    feature_cols = [
        'num_additives', 'num_colors', 'num_preservatives', 
        'num_sweeteners', 'num_antioxidants', 'num_concerning', 
        'category_risk_level'
    ]
    
    X = df[feature_cols]
    y = df['Risk_Tier'] # Predict the Tier (0, 1, 2)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training Random Forest on {len(X_train)} samples...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, class_weight='balanced')
    clf.fit(X_train, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy on Test Set: {acc:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Low Risk', 'Medium Risk', 'High Risk']))
    
    # Save Model
    joblib.dump(clf, MODEL_PATH)
    print(f"Model successfully saved to {MODEL_PATH}")

def infer_risk_score(additives, category_code="UNKNOWN"):
    """
    Called by the backend to get a Health Risk Prediction for a single product.
    Returns a dict with tier and score estimation.
    """
    if not os.path.exists(MODEL_PATH):
        # Fallback to heuristic if model isn't built yet
        feat = extract_features(additives, category_code)
        score, tier = calculate_heuristic_score(feat)
        return {
            "tier_label": ["Low Risk", "Medium Risk", "High Risk"][tier],
            "tier_id": tier,
            "estimated_score": score,
            "is_ml_prediction": False
        }
        
    clf = joblib.load(MODEL_PATH)
    
    feat = extract_features(additives, category_code)
    
    feature_cols = [
        'num_additives', 'num_colors', 'num_preservatives', 
        'num_sweeteners', 'num_antioxidants', 'num_concerning', 
        'category_risk_level'
    ]
    
    # Create single-row dataframe for inference
    X_infer = pd.DataFrame([feat], columns=feature_cols)
    
    tier_pred = int(clf.predict(X_infer)[0])
    
    # Also get probabilities to estimate a continuous 0-100 score
    probs = clf.predict_proba(X_infer)[0] 
    
    # Score estimation:
    # 0 = 0-30
    # 1 = 30-65
    # 2 = 65-100
    # Expected value approach to blend the buckets:
    expected_score = (probs[0] * 15) + (probs[1] * 48) + (probs[2] * 82)
    
    return {
        "tier_label": ["Low Risk", "Medium Risk", "High Risk"][tier_pred],
        "tier_id": tier_pred,
        "estimated_score": round(expected_score),
        "is_ml_prediction": True
    }

if __name__ == "__main__":
    train_model()
