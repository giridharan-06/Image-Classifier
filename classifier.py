import cv2
import numpy as np
import tensorflow as tf
from google.colab import files

# Upload an image
uploaded = files.upload()

# Get the uploaded image name
image_path = list(uploaded.keys())[0]

# Load the pre-trained MobileNetV2 model
model = tf.keras.applications.MobileNetV2(weights="imagenet")

# Read the image
img = cv2.imread(image_path)

if img is None:
    print("Image not found!")
    exit()

# Convert BGR to RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Resize image to 224x224
img = cv2.resize(img, (224, 224))

# Convert image to array
img = np.array(img)

# Expand dimensions
img = np.expand_dims(img, axis=0)

# Preprocess image
img = tf.keras.applications.mobilenet_v2.preprocess_input(img)

# Predict
predictions = model.predict(img)

# Decode predictions
results = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=3)[0]

print("\nTop Predictions:\n")

for i, result in enumerate(results):
    print(f"{i+1}. {result[1]} - {result[2]*100:.2f}%")