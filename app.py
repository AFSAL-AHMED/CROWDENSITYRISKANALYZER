# Flask Web Application for Crowd Density Prediction
# Simple frontend to upload images and get predictions

from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = None

def load_model():
    global model
    if model is None:
        model = tf.keras.models.load_model("crowd_density_model.h5")
    return model

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_density(image_path):
    model = load_model()
    
    # Load and preprocess image
    img = image.load_img(image_path, target_size=(64, 64))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0
    
    # Predict
    pred = model.predict(x)
    classes = ['HIGH', 'LOW', 'MEDIUM']
    
    predicted_class = classes[np.argmax(pred)]
    confidence = float(np.max(pred) * 100)
    
    # Get all probabilities
    probabilities = {
        'HIGH': float(pred[0][0] * 100),
        'LOW': float(pred[0][1] * 100),
        'MEDIUM': float(pred[0][2] * 100)
    }
    
    return predicted_class, confidence, probabilities

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Get prediction
        predicted_class, confidence, probabilities = predict_density(filepath)
        
        return jsonify({
            'success': True,
            'prediction': predicted_class,
            'confidence': round(confidence, 2),
            'probabilities': probabilities,
            'image_path': filepath
        })
    
    return jsonify({'error': 'Invalid file type. Use PNG or JPG.'})

if __name__ == '__main__':
    print("Starting Intelligent Crowd Density & Risk Analyzer using CNN & OpenCV...")
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True)
