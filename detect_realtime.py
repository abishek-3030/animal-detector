import cv2
import numpy as np
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("animal_classifier.h5")

# Define classes (order must match your training dataset folder names)
classes = ["Cat", "Chicken", "Rat"]

# Start webcam
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    raise RuntimeError("❌ Could not access webcam")

while True:
    ret, frame = cam.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    # Preprocess frame
    img = cv2.resize(frame, (224, 224))
    x = np.expand_dims(img, axis=0).astype("float32") / 255.0

    # Predict
    pred = model.predict(x, verbose=0)
    animal = classes[np.argmax(pred)]

    # Display result on frame
    cv2.putText(frame, f"Detected: {animal}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Live Animal Detection", frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cam.release()
cv2.destroyAllWindows()
