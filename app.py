from flask import Flask,request,jsonify
import joblib 
import pandas as pd

app=Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return "Ml prediction Api is running"

@app.route("/predict",methods=["POST"])

def predict():
    data=request.get_json()
    hours=data["hours"]

    input_data = pd.DataFrame({
        "hours" : [hours]
        })
    prediction=model.predict(input_data)
    return jsonify({
        "prediction_marks": float(prediction[0])
        })
    
if __name__ =="__main__":
    app.run(debug=True)