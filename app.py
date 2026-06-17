from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model/model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    brand = int(request.form['brand'])
    ram = int(request.form['ram'])
    storage = int(request.form['storage'])
    processor = int(request.form['processor'])

    prediction = model.predict([[brand, ram, storage, processor]])

    return render_template("index.html",
        prediction_text=f"💰 Estimated Price: ₹{int(prediction[0])}"
    )

if __name__ == "__main__":
    app.run(debug=True)
    

