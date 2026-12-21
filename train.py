import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

df=pd.read_csv('data.csv')


x=df[['hours']]
y=df[['marks']]

model=LinearRegression()
model.fit(x,y)

joblib.dump(model,"model.pkl")
# A .pkl file is a binary file created by Python’s built-in pickle module to serialize (save) and deserialize (load)
# Python objects—like dictionaries, lists, DataFrames, or trained machine learning models—so you can reuse them later without recomputing.


print("Model trained Successfully!")