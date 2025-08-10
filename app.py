from flask import Flask,jsonify
from sklearn.cluster import KMeans
import pandas as pd
import joblib as jb

app=Flask(__name__)

data=pd.DataFrame([
    ["vardhan",30,550,5],
    ["raju", 6, 300, 0],
    ["anita", 15, 400, 2],
    ["rohit", 20, 450, 3],
    ["meena", 10, 350, 1],
    ["ajay", 25, 500, 4],
    ["sneha", 8, 320, 1],
    ["karan", 18, 420, 2],
    ["divya", 12, 390, 2],
    ["arjun", 22, 470, 3],
    ["priya", 5, 310, 0],
    ["nikhil", 14, 430, 1],
    ["kiran", 11, 360, 1],
    ["swati", 9, 340, 1],
    ["vijay", 19, 460, 2],
    ["deepa", 17, 410, 2],
    ["ramesh", 13, 380, 1],
    ["pooja", 21, 480, 3],
    ["harsha", 7, 310, 0],
    ["neha", 16, 405, 2],
    ["lokesh", 24, 495, 4],
    ["tina", 6, 295, 0],
    ["manoj", 23, 465, 3],
    ["isha", 14, 400, 2],
    ["kavya", 8, 330, 1],
    ["rahul", 26, 520, 5],
    ["sonali", 10, 350, 1],
    ["vivek", 28, 540, 5],
    ["ishaque", 13, 375, 1],
    ["shreya", 17, 415, 2],
    ["yash", 12, 390, 2],
    ["zara", 19, 455, 3],
    ["amit", 7, 310, 0],
    ["lavanya", 15, 405, 2],
    ["girish", 20, 460, 3],
    ["fatima", 9, 325, 1],
    ["ankit", 11, 365, 1],
    ["bhavna", 16, 410, 2],
    ["chetan", 22, 475, 3],
    ["rekha", 18, 425, 2],
    ["pankaj", 27, 530, 5],
    ["nisha", 5, 300, 0]],columns=["names","oders_per_month","avg_spend_order","couple_orders"])

x=data[["oders_per_month","avg_spend_order","couple_orders"]]
model=KMeans(n_clusters=2)

jb.dump(model,'kfc_customers.pkl')

@app.route('/predict',methods=["GET"])
def predict():
    model=jb.load('kfc_customers.pkl')
    data["clusters"]=model.fit_predict(x)
    loyal_customers=data[data["clusters"]==0]
    occasional_customers=data[data["clusters"]==1]
    count=data["clusters"].value_counts()
    return jsonify({"message": "here is the loyal and occasional customers","count":list(count),"loyal_customers":loyal_customers.to_dict(orient='records'),"occasional_customres":occasional_customers.to_dict(orient='records'),"labels":["loyal","occasional"]})

app.run(debug=True,host="localhost")

