# BONUS PROGRAM
## Implementation of LeNet-5 Architecture

# 1. AIM

To implement the LeNet-5 Convolutional Neural Network architecture for handwritten digit classification using the MNIST dataset.

# 2. OBJECTIVE

- Understand LeNet-5 architecture
- Learn CNN fundamentals
- Train a CNN model on MNIST dataset
- Perform handwritten digit classification
- Evaluate model accuracy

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

DLRL_BONUS_LENET5

## STEP 2 — Open Terminal Inside Folder

cd DLRL_BONUS_LENET5

## STEP 3 — Create Virtual Environment

python -m venv venv

Activate environment:

### Windows

venv\Scripts\activate

### Linux/Mac

source venv/bin/activate

## STEP 4 — Install Required Libraries

pip install tensorflow matplotlib numpy

# 5. CREATE PROGRAM FILE

Create file:

lenet5_architecture.py

# 6. COMPLETE CODE

```python
# =========================================================
# LeNet-5 Architecture Implementation
# =========================================================

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# Step 1: Build LeNet-5 Model
# =========================================================

def build_lenet5():

    model = models.Sequential()

    # Input Layer
    model.add(
        layers.Input(shape=(32, 32, 1))
    )

    # C1 Layer
    model.add(
        layers.Conv2D(
            filters=6,
            kernel_size=(5,5),
            activation='relu'
        )
    )

    # S2 Pooling
    model.add(
        layers.AveragePooling2D(
            pool_size=(2,2)
        )
    )

    # C3 Layer
    model.add(
        layers.Conv2D(
            filters=16,
            kernel_size=(5,5),
            activation='relu'
        )
    )

    # S4 Pooling
    model.add(
        layers.AveragePooling2D(
            pool_size=(2,2)
        )
    )

    # C5 Layer
    model.add(
        layers.Conv2D(
            filters=120,
            kernel_size=(5,5),
            activation='relu'
        )
    )

    # Flatten
    model.add(layers.Flatten())

    # Fully Connected Layers
    model.add(
        layers.Dense(
            120,
            activation='relu'
        )
    )

    model.add(
        layers.Dense(
            84,
            activation='relu'
        )
    )

    # Output Layer
    model.add(
        layers.Dense(
            10,
            activation='softmax'
        )
    )

    return model

# =========================================================
# Step 2: Build and Compile Model
# =========================================================

model = build_lenet5()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# =========================================================
# Step 3: Display Model Summary
# =========================================================

model.summary()

# =========================================================
# Step 4: Load MNIST Dataset
# =========================================================

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# =========================================================
# Step 5: Resize Images to 32x32
# =========================================================

x_train = tf.image.resize(
    x_train[..., tf.newaxis],
    (32, 32)
)

x_test = tf.image.resize(
    x_test[..., tf.newaxis],
    (32, 32)
)

# =========================================================
# Step 6: Normalize Data
# =========================================================

x_train = x_train / 255.0
x_test = x_test / 255.0

print("Training Shape:", x_train.shape)
print("Testing Shape:", x_test.shape)

# =========================================================
# Step 7: Train Model
# =========================================================

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_data=(x_test, y_test)
)

# =========================================================
# Step 8: Evaluate Model
# =========================================================

test_loss, test_acc = model.evaluate(
    x_test,
    y_test
)

print("\n==============================")
print("Test Accuracy:", test_acc)
print("==============================")

# =========================================================
# Step 9: Plot Accuracy Graph
# =========================================================

plt.figure(figsize=(8,5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title("LeNet-5 Accuracy")

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# END OF PROGRAM
# =========================================================
```

# 7. EXPECTED OUTPUT

Epoch 1/5
accuracy: 0.9189
val_accuracy: 0.9743

Epoch 5/5
accuracy: 0.9877
val_accuracy: 0.9860

Test Accuracy: 0.9860

# 8. IMPORTANT CONCEPTS

## What is LeNet-5?

LeNet-5 is one of the earliest CNN architectures developed by Yann LeCun.

## What dataset is used?

MNIST handwritten digit dataset.

## What are the layers in LeNet-5?

- Convolution Layers
- Average Pooling Layers
- Fully Connected Layers

# 9. VIVA QUESTIONS

Q1. Who developed LeNet-5?
Yann LeCun.

Q2. What is LeNet-5 used for?
Digit recognition.

Q3. Which dataset is used?
MNIST.

# 10. CONCLUSION

Thus, the LeNet-5 CNN architecture was successfully implemented for handwritten digit classification.
