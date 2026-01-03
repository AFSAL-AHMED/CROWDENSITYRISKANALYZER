# Test Script for Crowd Density Prediction
# Tests the trained model on a sample image

import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load the trained model
model = tf.keras.models.load_model("crowd_density_model.h5")

# Load test image
img = image.load_img("test.jpg", target_size=(64, 64))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0) / 255.0

# Predict
pred = model.predict(x)
classes = ['HIGH', 'LOW', 'MEDIUM']

predicted_class = classes[np.argmax(pred)]
confidence = np.max(pred) * 100

print("=" * 50)
print("CROWD DENSITY PREDICTION RESULT")
print("=" * 50)
print("Prediction:", predicted_class)
print("Confidence: {:.2f}%".format(confidence))
print("=" * 50)
print()
print("Detailed probabilities:")
for i, cls in enumerate(classes):
    print("  {}: {:.2f}%".format(cls, pred[0][i] * 100))
print("=" * 50)
