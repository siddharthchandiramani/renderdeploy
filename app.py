from flask import Flask, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return "Flask app is running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = float(request.form["age"])
        bmi = float(request.form["bmi"])
        children = float(request.form["children"])

        male = float(request.form["male"])
        northeast = float(request.form["northeast"])
        northwest = float(request.form["northwest"])
        southeast = float(request.form["southeast"])
        smoker = float(request.form["smoker"])

        input_data = np.array([[
            age,
            bmi,
            children,
            male,
            northeast,
            northwest,
            southeast,
            smoker
        ]])

        prediction = model.predict(input_data)[0]

        # Return plain text
        return f"Prediction: {prediction}"

    except Exception as e:
        return f"Error: {e}", 400

if __name__ == "__main__":
    app.run(debug=True)
