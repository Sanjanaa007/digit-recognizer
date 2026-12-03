from flask import Flask, request, jsonify, render_template
import numpy as np
import tensorflow as tf

app = Flask(__name__)
model = tf.keras.models.load_model("mnist_cnn.keras")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    px = np.array(request.json["pixels"], dtype="float32").reshape(1, 28, 28, 1)
    probs = model.predict(px, verbose=0)[0]
    return jsonify(digit=int(probs.argmax()), probs=probs.tolist())

if __name__ == "__main__":
    app.run(debug=False)