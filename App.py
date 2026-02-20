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
model = load_model("model_skenario2.h5")

# Label kelas A-Z
labels = [chr(i) for i in range(ord('A'), ord('Z') + 1)]

# === 3️⃣ Preprocess function ===
def preprocess(img, input_size):
    # Mengubah gambar menjadi grayscale (mode 'L')
    img = img.convert('L')  # 'L' adalah mode untuk gambar grayscale
    
    # Resize gambar ke ukuran yang sesuai dengan model (224x224)
    nimg = img.resize(input_size, resample=0) 
    
    # Mengonversi gambar ke array numpy dan menormalkan nilainya
    img_arr = np.array(nimg) / 255.0
    
    # Jika gambar grayscale, array akan memiliki 2 dimensi. Tambahkan dimensi tambahan untuk channel
    img_arr = np.expand_dims(img_arr, axis=-1)
    
    return img_arr

def reshape(imgs_arr):
    # Menggabungkan semua gambar ke dalam satu batch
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
        
        # Hasil output
        predicted_label = labels[np.argmax(y)]
        confidence = np.max(y)
        
        # Log the prediction and confidence level
        logging.info(f"Predicted label: {predicted_label}, Confidence: {confidence}")
        
        # Convert confidence to float to avoid JSON serialization issue
        return predicted_label, float(confidence)  # Convert confidence to float
    except Exception as e:
        # Jika error, kembalikan None, None
        logging.error(f"Error in predict_image: {str(e)}")
        return None, None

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
            
            # Prediksi gambar
            predicted_label, confidence = predict_image(img_path)
            
            if predicted_label and confidence is not None:
                # Mengembalikan hasil prediksi dalam format JSON
                logging.info(f"Prediction successful: {predicted_label} with confidence {confidence}")
                return jsonify({
                    "predicted_label": predicted_label,
                    "confidence": confidence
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
