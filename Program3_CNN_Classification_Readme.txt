# PROGRAM 3
## Convolutional Neural Network (CNN) for Image Classification

# 1. AIM

To design and implement a Convolutional Neural Network (CNN) for classification of image datasets using TensorFlow and Keras.

# 2. OBJECTIVE

- Understand CNN architecture
- Perform image classification
- Train a CNN model using CIFAR-10 dataset
- Evaluate model accuracy
- Visualize training and validation accuracy

# 3. REQUIREMENTS

## Software Required

- Python 3.10+
- Jupyter Notebook / VS Code / Google Colab

## Python Libraries

- tensorflow
- keras
- matplotlib
- numpy

# 4. INSTALLATION STEPS

## STEP 1 — Create Project Folder

Create folder:

DLRL_LAB_PROGRAM_3

## STEP 2 — Open Terminal Inside Folder

### Windows

cd DLRL_LAB_PROGRAM_3

### Linux/Mac

cd DLRL_LAB_PROGRAM_3

## STEP 3 — Create Virtual Environment

python -m venv venv

Activate environment:

### Windows

venv\Scripts\activate

### Linux/Mac

source venv/bin/activate

## STEP 4 — Install Required Libraries

pip install tensorflow matplotlib numpy

## STEP 5 — Verify Installation

pip list

# 5. CREATE PROGRAM FILE

Create file:

program3_cnn_classification.py

# 6. COMPLETE CODE

```python
# =========================================================
# PROGRAM 3
# CNN for Image Classification using TensorFlow and Keras
# =========================================================

# Import Libraries
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# Step 1: Load CIFAR-10 Dataset
# =========================================================

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# =========================================================
# Step 2: Normalize Image Data
# =========================================================

x_train = x_train / 255.0
x_test = x_test / 255.0

# =========================================================
# Step 3: Convert Labels to Categorical
# =========================================================

y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# =========================================================
# Step 4: Display Dataset Shapes
# =========================================================

print("Training Images Shape:", x_train.shape)
print("Training Labels Shape:", y_train.shape)

print("Testing Images Shape:", x_test.shape)
print("Testing Labels Shape:", y_test.shape)

# =========================================================
# Step 5: Define CNN Model
# =========================================================

model = models.Sequential([

    # First Convolution Layer
    layers.Conv2D(
        32,
        (3, 3),
        activation='relu',
        input_shape=(32, 32, 3)
    ),

    # First Pooling Layer
    layers.MaxPooling2D((2, 2)),

    # Second Convolution Layer
    layers.Conv2D(
        64,
        (3, 3),
        activation='relu'
    ),

    # Second Pooling Layer
    layers.MaxPooling2D((2, 2)),

    # Third Convolution Layer
    layers.Conv2D(
        64,
        (3, 3),
        activation='relu'
    ),

    # Flatten Layer
    layers.Flatten(),

    # Fully Connected Layer
    layers.Dense(
        64,
        activation='relu'
    ),

    # Output Layer
    layers.Dense(
        10,
        activation='softmax'
    )
])

# =========================================================
# Step 6: Display Model Summary
# =========================================================

model.summary()

# =========================================================
# Step 7: Compile the Model
# =========================================================

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================================================
# Step 8: Train the Model
# =========================================================

history = model.fit(
    x_train,
    y_train_cat,
    epochs=10,
    batch_size=64,
    validation_data=(x_test, y_test_cat)
)

# =========================================================
# Step 9: Evaluate the Model
# =========================================================

test_loss, test_acc = model.evaluate(
    x_test,
    y_test_cat
)

print("\n==============================")
print(f"Test Accuracy: {test_acc:.4f}")
print("==============================")

# =========================================================
# Step 10: Plot Accuracy Graph
# =========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.title('Training and Validation Accuracy')

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# Step 11: Plot Loss Graph
# =========================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.title('Training and Validation Loss')

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# Step 12: Predict Sample Image
# =========================================================

class_names = [
    'Airplane',
    'Automobile',
    'Bird',
    'Cat',
    'Deer',
    'Dog',
    'Frog',
    'Horse',
    'Ship',
    'Truck'
]

sample_image = x_test[0]

prediction = model.predict(
    np.expand_dims(sample_image, axis=0)
)

predicted_class = np.argmax(prediction)

print("\nPredicted Class:")

print(class_names[predicted_class])

# Display image
plt.figure(figsize=(4,4))

plt.imshow(sample_image)

plt.title(f"Predicted: {class_names[predicted_class]}")

plt.axis('off')

plt.show()

# =========================================================
# END OF PROGRAM
# =========================================================
```

# 7. HOW TO RUN THE PROGRAM

## METHOD 1 — Using Terminal

python program3_cnn_classification.py

## METHOD 2 — Using Jupyter Notebook

jupyter notebook

Run cells using:

Shift + Enter

# 8. EXPECTED OUTPUT

Training Images Shape: (50000, 32, 32, 3)

Epoch 1/10
accuracy: 0.55
val_accuracy: 0.63

Epoch 10/10
accuracy: 0.78
val_accuracy: 0.70

Test Accuracy: 0.7031

Graphs for:
- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss

Predicted image class will also appear.

# 9. IMPORTANT CONCEPTS

## What is CNN?

CNN (Convolutional Neural Network) is a deep learning model mainly used for image processing tasks.

## What is Convolution Layer?

It extracts features from images using filters.

## What is Pooling Layer?

Pooling reduces image dimensions and computation.

## What is Flatten Layer?

Converts feature maps into a single vector.

## What is Softmax?

Softmax converts output into probability values.

# 10. COMMON ERRORS + FIXES

## ERROR 1

ModuleNotFoundError: No module named tensorflow

### Fix

pip install tensorflow

## ERROR 2

DLL load failed while importing tensorflow

### Fix

Use Python 3.10 or install compatible TensorFlow version.

## ERROR 3

CUDA/GPU errors

### Fix

Use CPU version or Google Colab.

# 11. VIVA QUESTIONS WITH ANSWERS

Q1. What is CNN?

CNN is a neural network mainly used for image classification.

Q2. What is convolution?

It applies filters to extract image features.

Q3. What is pooling?

Pooling reduces spatial dimensions.

Q4. Why ReLU is used?

It introduces non-linearity.

Q5. What is softmax activation?

It converts outputs into probabilities.

Q6. What dataset is used here?

CIFAR-10 dataset.

Q7. What is image normalization?

Scaling pixel values between 0 and 1.

# 12. CONCLUSION

Thus, the Convolutional Neural Network (CNN) was successfully implemented for image classification using the CIFAR-10 dataset and evaluated using accuracy metrics.
