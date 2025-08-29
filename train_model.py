import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Preprocessing
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = datagen.flow_from_directory(
    "dataset",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

val_data = datagen.flow_from_directory(
    "dataset",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)

# Load Pretrained Base
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3), 
    include_top=False, 
    weights="imagenet"
)
base_model.trainable = False

# Build Model
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(train_data.num_classes, activation="softmax")  # auto-detect class count
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# Train
history = model.fit(train_data, validation_data=val_data, epochs=5)

# Save Model (full model, not just weights)
model.save("animal_classifier.h5")
print("✅ Model saved as animal_classifier.h5")
