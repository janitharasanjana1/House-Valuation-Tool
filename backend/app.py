from flask import Flask, request, jsonify
import pandas as pd
import joblib
from flask_cors import CORS  # Import CORS for handling cross-origin requests

# Initialize Flask app
app = Flask(__name__)

# Enable CORS to allow requests from your frontend
CORS(app)

# Load model and label encoder
best_rf = joblib.load('models/best_rf.pkl')
le = joblib.load('models/label_encoder.pkl')

def predict_price(data):
    """
    Predict house price based on provided features:
    land_size, house_size, beds, baths, location.
    """
    land_size = data['land_size']
    house_size = data['house_size']
    beds = data['beds']
    baths = data['baths']
    location_name = data['location']

    # Encode location (safely handle unknown locations)
    location_encoded = le.transform([location_name])[0] if location_name in le.classes_ else 0
    
    total_rooms = beds + baths
    house_density = house_size / land_size  # House density as a feature

    # Create DataFrame for prediction
    input_df = pd.DataFrame({
        'Land size': [land_size],
        'House size': [house_size],
        'Beds': [beds],
        'Baths': [baths],
        'Location_encoded': [location_encoded],
        'Total_rooms': [total_rooms],
        'House_density': [house_density]
    })

    # Predict price using the loaded Random Forest model
    price = best_rf.predict(input_df)[0]
    return price

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Parse the JSON data from the request
        data = request.get_json()

        # Check if data was provided
        if not data:
            return jsonify({"error": "No data provided"}), 400

        # Ensure required fields are present
        required_fields = ['land_size', 'house_size', 'beds', 'baths', 'location']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        # Predict the price
        price = predict_price(data)

        # Return the predicted price as a JSON response
        return jsonify({"predicted_price": price})

    except Exception as e:
        # Handle any unexpected errors and send them as a response
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Run the Flask app with debugging enabled (for development)
    app.run(debug=True)