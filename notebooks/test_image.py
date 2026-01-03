# Quick test script for model prediction

import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("crowd_density_model.h5")

img = image.load_img("test.jpg", target_size=(64, 64))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0) / 255.0

pred = model.predict(x)
classes = ['LOW', 'MEDIUM', 'HIGH']

print("Crowd Density Prediction:", classes[np.argmax(pred)])
