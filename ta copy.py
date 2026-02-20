import os
import numpy as np
import logging
from flask import Flask, request, jsonify
from flask_restful import Api, Resource
from flask_cors import CORS
from PIL import Image
from tensorflow.keras.models import load_model

# Setup logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

app = Flask(__name__)
CORS(app)
api = Api(app)

# === 2️⃣ Load Model ===
model = load_model("model_6_BO_ncalls20_LCB.h5")

# Label kelas A-Z
labels = [chr(i) for i in range(ord('A'), ord('Z') + 1)]

# === 3️⃣ Preprocess function ===
def preprocess(img, input_size):
    nimg = img.convert('RGB').resize(input_size, resample=0)
    img_arr = np.array(nimg) / 255.0
    return img_arr

def reshape(imgs_arr):
    return np.stack(imgs_arr, axis=0)

# === 4️⃣ Prediction function ===
def predict_image(img_path):
    try:
        # Baca gambar
        im = Image.open(img_path)
        
        # Preprocess gambar
        X = preprocess(im, (224, 224))
        X = reshape([X])
        
        # Prediksi
        y = model.predict(X)

        # model.predict returns a batch; take first sample
        probs = np.array(y[0]).flatten()

        # Get top 3 predictions
        top_k = 3
        top_idx = np.argsort(probs)[-top_k:][::-1]
        top_predictions = [
            {"label": labels[int(i)], "confidence": float(probs[int(i)])}
            for i in top_idx
        ]

        # Log top prediction for quick debug
        logging.info(f"Top prediction: {top_predictions[0]}")

        return top_predictions
    except Exception as e:
        # Jika error, kembalikan None, None
        logging.error(f"Error in predict_image: {str(e)}")
        return None

# === 5️⃣ API Resource ===
class Predict(Resource):
    def post(self):
        if 'file' not in request.files:
            logging.warning("No file part in request")
            return jsonify({"message": "No file part"}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            logging.warning("No selected file")
            return jsonify({"message": "No selected file"}), 400
        
        try:
            # Simpan file sementara ke direktori 'static'
            img_path = f"static/{file.filename}"
            
            # Pastikan direktori 'static' ada
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            
            file.save(img_path)
            logging.info(f"Image saved at {img_path}")
            
            # Prediksi gambar (kembalikan top-3)
            predictions = predict_image(img_path)

            if predictions:
                # Mengembalikan hasil prediksi top-3 dalam format JSON
                logging.info(f"Prediction successful: {predictions}")
                return jsonify({
                    "predictions": predictions
                })
            else:
                logging.error("Prediction failed")
                return jsonify({"message": "Prediction failed"}), 500
        
        except Exception as e:
            logging.error(f"Error during file processing: {str(e)}")
            return jsonify({"message": str(e)}), 500

# === 6️⃣ Add Resource to API ===
api.add_resource(Predict, '/predict')

# === 7️⃣ Run the Flask app ===
if __name__ == '__main__':
    logging.info("Starting Flask server...")
    app.run(host='0.0.0.0', port=5000)