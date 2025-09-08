from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and label encoder
best_rf = joblib.load('models/best_rf.pkl')
le = joblib.load('models/label_encoder.pkl')

def predict_price(data):
    """
    data: dict with keys -> land_size, house_size, beds, baths, location
    """
    land_size = data['land_size']
    house_size = data['house_size']
    beds = data['beds']
    baths = data['baths']
    location_name = data['location']

    # Encode location
    location_encoded = le.transform([location_name])[0] if location_name in le.classes_ else 0
    total_rooms = beds + baths
    house_density = house_size / land_size

    input_df = pd.DataFrame({
        'Land size':[land_size],
        'House size':[house_size],
        'Beds':[beds],
        'Baths':[baths],
        'Location_encoded':[location_encoded],
        'Total_rooms':[total_rooms],
        'House_density':[house_density]
    })

    price = best_rf.predict(input_df)[0]
    return price

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    price = predict_price(data)
    return jsonify({"predicted_price": price})

if __name__ == "__main__":
    app.run(debug=True)
