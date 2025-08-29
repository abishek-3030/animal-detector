import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model("animal_classifier.h5")

# Get class labels in same order as training
classes = list(model.class_names) if hasattr(model, "class_names") else ["cat", "chicken", "rat"]

# Capture image from webcam
cam = cv2.VideoCapture(0)
ret, frame = cam.read()
cam.release()

if not ret:
    raise RuntimeError("❌ Failed to capture image from webcam")

cv2.imwrite("captured.jpg", frame)

# Preprocess
img = image.load_img("captured.jpg", target_size=(224, 224))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0) / 255.0

# Predict
pred = model.predict(x)
animal = classes[np.argmax(pred)]
print(f"✅ Detected: {animal}")

# Take action
if animal.lower() == "rat":
    print("⚠ Alert! Rat detected. Triggering alarm...")
elif animal.lower() == "cat":
    print("🐱 Cat detected. Friendly animal.")
elif animal.lower() == "chicken":
    print("🐔 Chicken detected. Safe.")
