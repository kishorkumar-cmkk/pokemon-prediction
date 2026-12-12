
from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/rf_model_compressed.pkl")
imputer = joblib.load("models/imputer.pkl")
le = joblib.load("models/label_encoder.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    hp = float(request.form["hp"])
    attack = float(request.form["attack"])
    defense = float(request.form["defense"])
    height = float(request.form["height"])
    weight = float(request.form["weight"])
    experience = float(request.form["experience"])

    data = np.array([[height, weight, experience,
                      hp, attack, defense]])

    data = imputer.transform(data)

    prediction = model.predict(data)

    result = le.inverse_transform(prediction)[0]

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
