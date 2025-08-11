from flask import Flask,jsonify,request
import pandas as pd
from xgboost import XGBRegressor
import joblib


app=Flask(__name__)

data=pd.read_csv("house prive.csv.csv")
x=data[["bedrooms","bathrooms","sqft_living","sqft_lot","floors","waterfront","view","condition","sqft_above","sqft_basement","yr_built","yr_renovated"]]
y=data["price"]
model=XGBRegressor(objective='reg:squarederror')
model.fit(x,y)
joblib.dump(model,"price_analysis.pkl")


# @app.route('/',methods=["GET"])
# def vinni():
#     return "this is vinni"

@app.route('/predict',methods=["POST"])
def home():
     data=request.get_json()
     print(data["bedrooms"])
     print(data["bathrooms"])
     print(data["sqft_living"])
     print(data["sqft_lot"])
     print(data["floors"])
     print(data["waterfront"])
     print(data["view"])
     print(data["condition"])
     print(data["sqft_above"])
     print(data["sqft_basement"])
     print(data["yr_built"])
     print(data["yr_renovated"])
     model=joblib.load('price_analysis.pkl')
     result=model.predict([[data["bedrooms"],data["bathrooms"],data["sqft_living"],data["sqft_lot"],data["floors"],data["waterfront"],data["view"],data["condition"],data["sqft_above"],data["sqft_basement"],data["yr_built"],data["yr_renovated"]]])
     print(result)
     return jsonify ({"message":"collected data", "price": float(result[0])})
 


app.run(debug=True,host='localhost')