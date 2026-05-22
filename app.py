from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np

# ==========================================
# CREATE FLASK APP
# ==========================================
app = Flask(__name__)                    # ← This creates the Flask app

# ==========================================
# LOAD YOUR MODEL
# ==========================================
model = joblib.load("model.pkl")         # ← Your trained model
city_mean = joblib.load("city_mean.pkl") # ← City data
city_freq = joblib.load("city_freq.pkl") # ← City frequencies
features = joblib.load("features.pkl")   # ← Feature names
type_le = joblib.load("type_le.pkl")     # ← Type encoder

# Global mean for city encoding fallback

GLOBAL_CITY_MEAN = city_mean.mean()

# ==========================================
# FLASK ROUTES (5 Endpoints)
# ==========================================

# Route 1: Home Page
@app.route("/", methods=["GET"])
def home():
    """Open web form in browser"""
    return render_template("index.html")  # ← Shows the HTML form


# Route 2: Health Check
@app.route("/health", methods=["GET"])
def health():
    """Check if API is working"""
    return jsonify({
        "status": "ok",
        "model_loaded": True
    })


# Route 3: Single Prediction ⭐ MOST IMPORTANT
@app.route("/predict", methods=["POST"])
def predict():
    """Predict house price"""
    
    # 1. Get data from user
    data = request.get_json()
    print(f"User input: {data}")
    
    # 2. Validate input
    if not data or "area" not in data:
        return jsonify({"error": "Missing fields"}), 400
    
    # 3. Extract values
    area = float(data["area"])
    bedrooms = int(data["bedrooms"])
    bathrooms = int(data["bathrooms"])
    city = data["city"].lower()
    prop_type = data.get("type", "apartment")
    
    # 4. Build features for model
    total_rooms = bedrooms + bathrooms
    area_per_room = area / total_rooms
    area_per_bedroom = area / bedrooms
    bathroom_ratio = bathrooms / bedrooms

    log_area = np.log1p(area)
    log_rooms = np.log1p(total_rooms)
    log_area_per_room = np.log1p(area_per_room)

    city_te = city_mean.get(city, GLOBAL_CITY_MEAN)
    city_frequency = city_freq.get(city, 0)

    type_le_value = (
        type_le.transform([prop_type])[0]
        if prop_type in type_le.classes_
        else type_le.transform(["apartment"])[0]
)

    row = {

    "Area": area,
    "Bedrooms": bedrooms,
    "Bathrooms": bathrooms,
    "total_rooms": total_rooms,
    "area_per_room": area_per_room,
    "area_per_bedroom": area_per_bedroom,
    "bathroom_ratio": bathroom_ratio,
    "log_area": log_area,
    "log_rooms": log_rooms,
    "log_area_per_room": log_area_per_room,
    "Furnished": "no",
    "Level": "unknown",
    "Compound": "no",
    "Payment_Option": "cash",
    "Delivery_Term": "unknown",
    "is_furnished": 0,
    "is_finished": 1,
    "in_compound": 0,
    "city_te": city_te,
    "city_frequency": city_frequency,
    "type_le": type_le_value,
    "size_category": 1

    }

    X = pd.DataFrame([row])
    
    # 5. Make prediction
    pred_log = model.predict(X)[0]
    price_per_sqm = np.expm1(pred_log)
    total_price = price_per_sqm * area
    
    # 6. Return result
    return jsonify({
        "success": True,
        "price_per_sqm": round(price_per_sqm, 2),
        "total_price": round(total_price, 2),
        "currency": "EGP"
    })


# Route 4: Batch Predictions
@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """Predict multiple properties"""
    data = request.get_json()
    predictions_list = data["predictions"]
    
    results = []
    for item in predictions_list:
        # Predict each property
        X = pd.DataFrame([item])
        pred = model.predict(X)[0]
        results.append({"total_price": float(pred)})
    
    return jsonify({"results": results})


# Route 5: Model Info
@app.route("/info", methods=["GET"])
def info():
    """Get information about the model"""
    return jsonify({
        "features": features,
        "cities": 129
    })


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({"error": "Internal server error"}), 500


# ==========================================
# START THE SERVER
# ==========================================

if __name__ == "__main__":
    print("Starting Flask API...")
    print("Visit: http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)  # ← Starts server
