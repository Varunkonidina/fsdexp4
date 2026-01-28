from flask import Flask, request, jsonify
import pickle
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load model and metadata
with open('iris_logistic_regression.pkl', 'rb') as f:
    model = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

with open('target_names.pkl', 'rb') as f:
    target_names = pickle.load(f)

# Home route
@app.route('/')
def home():
    return jsonify({
        "message": "Iris Prediction API is running",
        "expected_features": feature_names
    })

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Validate input
        if "features" not in data:
            return jsonify({"error": "Missing 'features' key"}), 400

        features = np.array(data["features"]).reshape(1, -1)

        # Predict
        prediction = model.predict(features)[0]
        species = target_names[prediction]

        return jsonify({
            "input_features": data["features"],
            "predicted_class": int(prediction),
            "predicted_species": species
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Run the app
if __name__ == '__main__':
    app.run(debug=True)