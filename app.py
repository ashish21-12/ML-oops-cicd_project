from flask import Flask,request,jsonify
import joblib 
import pandas as pd
# create flask application
app=Flask(__name__)

model = joblib.load("model.pkl")
# define the url of home page 
@app.route("/")
def home():
    return "Ml prediction Api is  running perfectly"

# @app.rout("/predict") create a prediction endpoint
# method =["post"] means this routs accepts post request

@app.route("/predict",methods=["POST"])

def predict():
    data=request.get_json()
    hours=data["hours"]

    input_data = pd.DataFrame({
        "hours" : [hours]
        })
    prediction=model.predict(input_data)
    
    # jsonify is convert the result or the predicted marks in json format
    return jsonify({
        "prediction_marks": float(prediction[0])
        })
    
if __name__ =="__main__":
    app.run(debug=True)