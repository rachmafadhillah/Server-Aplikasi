import os
import numpy as np
import logging
from flask import Flask, request
from flask_restful import Api, Resource
from flask_cors import CORS
from werkzeug.utils import secure_filename
from PIL import Image
from tensorflow.keras.models import load_model

# ===================== SETUP =====================
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__)
CORS(app)
api = Api(app)

UPLOAD_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===================== LOAD MODEL =====================
model = load_model("model_5_BO_ncalls20_PI.h5")

# Label kelas A-Z dan a-z
labels = (
    [chr(i) for i in range(ord('A'), ord('Z') + 1)] +
    [chr(i) for i in range(ord('a'), ord('z') + 1)]
)

# ===================== PREPROCESS =====================
def preprocess(img, input_size=(224, 224)):
    img = img.convert("RGB").resize(input_size)
    img_arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(img_arr, axis=0)

# ===================== PREDICTION =====================
def predict_image(img_path):
    try:
        with Image.open(img_path) as img:
            X = preprocess(img)

        preds = model.predict(X, verbose=0)[0]

        top_k = 3
        top_idx = np.argsort(preds)[-top_k:][::-1]

        results = [
            {
                "label": labels[i],
                "confidence": float(preds[i])
            }
            for i in top_idx
        ]

        logging.info(f"Top prediction: {results[0]}")
        return results

    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return None

# ===================== API RESOURCE =====================
class Predict(Resource):
    def post(self):
        if "file" not in request.files:
            return {"message": "No file uploaded"}, 400

        file = request.files["file"]

        if file.filename == "":
            return {"message": "Empty filename"}, 400

        filename = secure_filename(file.filename)
        img_path = os.path.join(UPLOAD_FOLDER, filename)

        try:
            file.save(img_path)
            logging.info(f"Image saved: {img_path}")

            predictions = predict_image(img_path)

            if predictions is None:
                return {"message": "Prediction failed"}, 500

            return {
                "status": "success",
                "predictions": predictions
            }, 200

        except Exception as e:
            logging.error(f"Server error: {e}")
            return {"message": str(e)}, 500

# ===================== ROUTE =====================
api.add_resource(Predict, "/predict")

# ===================== RUN =====================
if __name__ == "__main__":
    logging.info("Flask API running...")
    app.run(host="0.0.0.0", port=5000, debug=False)