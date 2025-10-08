from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import io
import os
import logging

# Initialize Flask app
app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)  # Allow all origins (can restrict later)

# ----------------- MODEL LOADING -----------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'dermenaop_model.h5')

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✅ Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    model = None

# Infer input size
try:
    input_shape = model.input_shape if model else (None, 224, 224, 3)
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    target_h, target_w = input_shape[1] or 224, input_shape[2] or 224
except Exception:
    target_h, target_w = 224, 224

# ----------------- BACKBONE DETECTION -----------------
def detect_backbone_and_preprocess_fn(m) -> callable:
    layer_names = [getattr(layer, 'name', '').lower() for layer in m.layers]
    joined = ' '.join(layer_names)
    try:
        if 'efficientnet' in joined:
            from tensorflow.keras.applications.efficientnet import preprocess_input as eff_pre
            print('Using EfficientNet preprocess_input')
            return eff_pre
        if 'mobilenet' in joined:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob_pre
            print('Using MobileNetV2 preprocess_input')
            return mob_pre
        if 'resnet' in joined:
            from tensorflow.keras.applications.resnet50 import preprocess_input as res_pre
            print('Using ResNet preprocess_input')
            return res_pre
        if 'vgg' in joined:
            from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_pre
            print('Using VGG preprocess_input')
            return vgg_pre
    except Exception as e:
        print('Backbone detection failed:', str(e))
    print('No known backbone detected, using 0-1 scaling')
    return None

preprocess_input_fn = detect_backbone_and_preprocess_fn(model)

# Optional override via environment variable
BACKBONE_OVERRIDE = os.environ.get('BACKBONE_OVERRIDE', '').lower().strip()
if BACKBONE_OVERRIDE in ('vgg19', 'vgg-19'):
    from tensorflow.keras.applications.vgg19 import preprocess_input as vgg19_pre
    preprocess_input_fn = vgg19_pre
    print('Override: Using VGG19 preprocess_input')
elif BACKBONE_OVERRIDE in ('vgg16', 'vgg-16'):
    from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_pre
    preprocess_input_fn = vgg16_pre
    print('Override: Using VGG16 preprocess_input')

# ----------------- CLASS NAMES -----------------
CLASS_NAMES = [
    'Actinic keratosis',
    'Atopic Dermatitis',
    'Benign keratosis',
    'Dermatofibroma',
    'Melanocytic nevus',
    'Melanoma',
    'Squamous cell carcinoma',
    'Tinea Ringworm Candidiasis',
    'Vascular lesion'
]

# ----------------- IMAGE PREPROCESS -----------------
def preprocess_image(img_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    image = ImageOps.exif_transpose(image)
    image = image.resize((target_w, target_h))
    array = np.array(image).astype('float32')
    if preprocess_input_fn is not None:
        array = preprocess_input_fn(array)
    else:
        array = array / 255.0
    array = np.expand_dims(array, axis=0)
    return array

# ----------------- ROUTES -----------------
@app.route('/')
def root():
    """Serve a test HTML page if exists, else return text"""
    index_file = os.path.join(app.static_folder, 'index.html')
    if os.path.exists(index_file):
        return send_from_directory(app.static_folder, 'index.html')
    return "Backend is running!", 200

@app.route('/api/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded on server'}), 500

    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        filename = secure_filename(file.filename)
        img_bytes = file.read()
        input_tensor = preprocess_image(img_bytes)
        preds = model.predict(input_tensor)
        logits = preds[0] if preds.ndim == 2 and preds.shape[0] == 1 else preds
        probs = tf.nn.softmax(logits).numpy().tolist()

        predicted_index = int(np.argmax(probs))
        predicted_label = CLASS_NAMES[predicted_index] if 0 <= predicted_index < len(CLASS_NAMES) else f'class_{predicted_index}'

        top3 = sorted([(i, p) for i, p in enumerate(probs)], key=lambda x: x[1], reverse=True)[:3]

        response = jsonify({
            'filename': filename,
            'predictedIndex': predicted_index,
            'predictedLabel': predicted_label,
            'probabilities': probs,
            'top3': [
                {'index': i, 'label': CLASS_NAMES[i] if 0 <= i < len(CLASS_NAMES) else f'class_{i}', 'prob': float(p)}
                for i, p in top3
            ],
            'labelCount': len(CLASS_NAMES),
            'modelOutputCount': len(probs)
        })
        response.headers['Content-Type'] = 'application/json'
        return response
    except Exception as e:
        logging.exception("Prediction error")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

# ----------------- RUN -----------------
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
