# PROGRAM 4
## Autoencoder Network for Image Compression

# 1. AIM

To build and demonstrate an autoencoder neural network using convolutional layers for image compression on the MNIST dataset.

# 2. OBJECTIVE

- Understand autoencoder architecture
- Perform image compression and reconstruction
- Learn encoder and decoder concepts
- Train an autoencoder using TensorFlow and Keras
- Visualize reconstructed images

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

DLRL_LAB_PROGRAM_4

## STEP 2 — Open Terminal Inside Folder

### Windows

cd DLRL_LAB_PROGRAM_4

### Linux/Mac

cd DLRL_LAB_PROGRAM_4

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

program4_autoencoder.py

# 6. COMPLETE CODE

```python
# =========================================================
# PROGRAM 4
# Autoencoder for Image Compression using Keras
# =========================================================

# Import Libraries
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# Step 1: Load MNIST Dataset
# =========================================================

(x_train, _), (x_test, _) = mnist.load_data()

# =========================================================
# Step 2: Normalize Data
# =========================================================

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# =========================================================
# Step 3: Reshape Images
# =========================================================

x_train = x_train.reshape((len(x_train), 28, 28, 1))
x_test = x_test.reshape((len(x_test), 28, 28, 1))

print("Training Data Shape:", x_train.shape)
print("Testing Data Shape:", x_test.shape)

# =========================================================
# Step 4: Build Autoencoder Model
# =========================================================

input_img = tf.keras.Input(shape=(28, 28, 1))

# =========================================================
# Encoder
# =========================================================

x = layers.Conv2D(
    16,
    (3, 3),
    activation='relu',
    padding='same'
)(input_img)

x = layers.MaxPooling2D(
    (2, 2),
    padding='same'
)(x)

x = layers.Conv2D(
    8,
    (3, 3),
    activation='relu',
    padding='same'
)(x)

encoded = layers.MaxPooling2D(
    (2, 2),
    padding='same'
)(x)

# =========================================================
# Decoder
# =========================================================

x = layers.Conv2D(
    8,
    (3, 3),
    activation='relu',
    padding='same'
)(encoded)

x = layers.UpSampling2D((2, 2))(x)

x = layers.Conv2D(
    16,
    (3, 3),
    activation='relu',
    padding='same'
)(x)

x = layers.UpSampling2D((2, 2))(x)

decoded = layers.Conv2D(
    1,
    (3, 3),
    activation='sigmoid',
    padding='same'
)(x)

# =========================================================
# Create Autoencoder Model
# =========================================================

autoencoder = models.Model(input_img, decoded)

# =========================================================
# Compile Model
# =========================================================

autoencoder.compile(
    optimizer='adam',
    loss='binary_crossentropy'
)

# =========================================================
# Display Model Summary
# =========================================================

autoencoder.summary()

# =========================================================
# Step 5: Train Autoencoder
# =========================================================

history = autoencoder.fit(
    x_train,
    x_train,
    epochs=10,
    batch_size=128,
    shuffle=True,
    validation_data=(x_test, x_test)
)

# =========================================================
# Step 6: Predict Reconstructed Images
# =========================================================

decoded_imgs = autoencoder.predict(x_test)

# =========================================================
# Step 7: Plot Original and Reconstructed Images
# =========================================================

n = 10

plt.figure(figsize=(20, 4))

for i in range(n):

    # Original Image
    ax = plt.subplot(2, n, i + 1)

    plt.imshow(
        x_test[i].reshape(28, 28),
        cmap='gray'
    )

    plt.title("Original")

    plt.axis('off')

    # Reconstructed Image
    ax = plt.subplot(2, n, i + 1 + n)

    plt.imshow(
        decoded_imgs[i].reshape(28, 28),
        cmap='gray'
    )

    plt.title("Reconstructed")

    plt.axis('off')

plt.show()

# =========================================================
# Step 8: Plot Training Loss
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

plt.title('Autoencoder Loss')

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# END OF PROGRAM
# =========================================================
```

# 7. HOW TO RUN THE PROGRAM

## METHOD 1 — Using Terminal

python program4_autoencoder.py

## METHOD 2 — Using Jupyter Notebook

jupyter notebook

Run cells using:

Shift + Enter

# 8. EXPECTED OUTPUT

Training Data Shape: (60000, 28, 28, 1)

Epoch 1/10
loss: 0.1574
val_loss: 0.0928

Epoch 10/10
loss: 0.0734
val_loss: 0.0730

Output images:
- Original Images
- Reconstructed Images

Training and validation loss graph will appear.

# 9. IMPORTANT CONCEPTS

## What is Autoencoder?

An autoencoder is a neural network used for:
- Data compression
- Feature learning
- Noise reduction

## What is Encoder?

Encoder compresses input data into smaller representation.

## What is Decoder?

Decoder reconstructs original data from compressed representation.

## What is Image Compression?

Reducing image size while preserving important information.

## What is Reconstruction?

Generating original-like image from compressed features.

# 10. COMMON ERRORS + FIXES

## ERROR 1

ModuleNotFoundError: No module named tensorflow

### Fix

pip install tensorflow

## ERROR 2

Memory Error

### Fix

Reduce batch size:

batch_size=64

## ERROR 3

CUDA/GPU errors

### Fix

Use CPU mode or Google Colab.

# 11. VIVA QUESTIONS WITH ANSWERS

Q1. What is an autoencoder?

An autoencoder is a neural network used for data compression and reconstruction.

Q2. What are the two main parts of autoencoder?

1. Encoder
2. Decoder

Q3. What is latent representation?

Compressed representation of input data.

Q4. Why sigmoid activation is used in output layer?

To keep output pixel values between 0 and 1.

Q5. What dataset is used here?

MNIST handwritten digit dataset.

Q6. What is reconstruction loss?

Difference between original and reconstructed image.

Q7. What are applications of autoencoders?

- Image compression
- Denoising
- Feature extraction
- Anomaly detection

# 12. CONCLUSION

Thus, the autoencoder network was successfully implemented for image compression and reconstruction using the MNIST dataset.
