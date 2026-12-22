from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Create Flask application
app = Flask(__name__)
model = joblib.load("model.pkl")

# Define the URL of the home page
@app.route("/")
def home():
    return "ML prediction API is running perfectly"

# Create a prediction endpoint that accepts POST requests
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    hours = data["hours"]
    
    input_data = pd.DataFrame({
        "hours": [hours]
    })
    
    prediction = model.predict(input_data)
    
    # Convert the predicted marks into JSON format
    return jsonify({
        "prediction_marks": float(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)
