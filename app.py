from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import joblib
import cv2
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================================
# Load saved model artifacts
# ============================================
MODEL_PATH = 'brain_tumor_model.pkl'
SCALER_PATH = 'scaler.pkl'
ENCODER_PATH = 'label_encoder.pkl'

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
encoder = joblib.load(ENCODER_PATH)

# ============================================
# Image preprocessing & feature extraction
# (must match the training pipeline exactly)
# ============================================
IMG_SIZE = 128
RADIUS = 2
N_POINTS = 8 * RADIUS


def preprocess_image(image):
    """Resize and convert to grayscale."""
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


def extract_hog(image):
    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True
    )
    return features


def extract_lbp(image):
    lbp = local_binary_pattern(image, N_POINTS, RADIUS, method='uniform')
    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, N_POINTS + 3),
        range=(0, N_POINTS + 2)
    )
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist


def extract_glcm(image):
    glcm = graycomatrix(
        image,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True,
    )
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    asm = graycoprops(glcm, 'ASM')[0, 0]
    return np.array([
        contrast,
        dissimilarity,
        homogeneity,
        energy,
        correlation,
        asm,
    ])


def extract_features(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Could not read image.")
    gray = preprocess_image(image)
    hog_features = extract_hog(gray)
    lbp_features = extract_lbp(gray)
    glcm_features = extract_glcm(gray)
    features = np.concatenate([hog_features, lbp_features, glcm_features])
    return features


def predict_image(image_path):
    """Run full pipeline and return (predicted_class, confidence)."""
    features = extract_features(image_path)
    features = features.reshape(1, -1)
    features = scaler.transform(features)

    prediction = model.predict(features)[0]
    predicted_class = encoder.inverse_transform([prediction])[0]

    # Confidence from predict_proba when available
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(features)[0]
        confidence = float(np.max(proba) * 100)
    else:
        confidence = 100.0

    return predicted_class, confidence


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No file uploaded.'}), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'Please select an image.'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Unsupported file type.'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        prediction, confidence = predict_image(filepath)
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

    return render_template(
        'result.html',
        prediction=prediction,
        confidence=f"{confidence:.2f}%",
        image=filepath
    )


if __name__ == '__main__':
    app.run(debug=True)
