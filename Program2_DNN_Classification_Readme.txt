# PROGRAM 2
## Deep Neural Network for Classification Task

# 1. AIM

To design and implement a Deep Neural Network (DNN) for a classification task using NumPy.

# 2. OBJECTIVE

- Understand forward propagation
- Understand backward propagation
- Implement neural network using NumPy
- Train and evaluate a DNN model
- Plot training loss graph

# 3. REQUIREMENTS

## Software Required

- Python 3.10+
- Jupyter Notebook / VS Code / Google Colab

## Python Libraries

- numpy
- matplotlib
- scikit-learn

# 4. INSTALLATION STEPS

## STEP 1 — Create Project Folder

Create a folder:

DLRL_LAB_PROGRAM_2

## STEP 2 — Open Terminal Inside Folder

### Windows

cd DLRL_LAB_PROGRAM_2

### Linux/Mac

cd DLRL_LAB_PROGRAM_2

## STEP 3 — Create Virtual Environment

python -m venv venv

Activate environment:

### Windows

venv\Scripts\activate

### Linux/Mac

source venv/bin/activate

## STEP 4 — Install Required Libraries

pip install numpy matplotlib scikit-learn

## STEP 5 — Verify Installation

pip list

# 5. CREATE PROGRAM FILE

Create file:

program2_dnn_classification.py

# 6. COMPLETE CODE

```python
# =========================================================
# PROGRAM 2
# Deep Neural Network for Classification using NumPy
# =========================================================

# Import Libraries
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# =========================================================
# Step 1: Generate Dataset
# =========================================================

X, y = make_moons(
    n_samples=1000,
    noise=0.2,
    random_state=42
)

# =========================================================
# Step 2: Data Preprocessing
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

y = y.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# Step 3: Initialize Weights and Biases
# =========================================================

def init_weights(input_dim, hidden_dim, output_dim):

    W1 = np.random.randn(input_dim, hidden_dim) * 0.01
    b1 = np.zeros((1, hidden_dim))

    W2 = np.random.randn(hidden_dim, output_dim) * 0.01
    b2 = np.zeros((1, output_dim))

    return W1, b1, W2, b2

# =========================================================
# Step 4: Activation Functions
# =========================================================

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

# =========================================================
# Step 5: Forward Propagation
# =========================================================

def forward(X, W1, b1, W2, b2):

    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    return Z1, A1, Z2, A2

# =========================================================
# Step 6: Backward Propagation
# =========================================================

def backward(X, y, Z1, A1, Z2, A2, W2):

    m = X.shape[0]

    dZ2 = A2 - y
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * relu_derivative(Z1)

    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    return dW1, db1, dW2, db2

# =========================================================
# Step 7: Training Function
# =========================================================

def train(
    X,
    y,
    input_dim,
    hidden_dim,
    output_dim,
    epochs,
    learning_rate
):

    W1, b1, W2, b2 = init_weights(
        input_dim,
        hidden_dim,
        output_dim
    )

    losses = []

    for epoch in range(epochs):

        # Forward propagation
        Z1, A1, Z2, A2 = forward(X, W1, b1, W2, b2)

        # Binary Cross Entropy Loss
        loss = -np.mean(
            y * np.log(A2 + 1e-8) +
            (1 - y) * np.log(1 - A2 + 1e-8)
        )

        losses.append(loss)

        # Backward propagation
        dW1, db1, dW2, db2 = backward(
            X,
            y,
            Z1,
            A1,
            Z2,
            A2,
            W2
        )

        # Update weights
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        # Print loss every 100 epochs
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

    return W1, b1, W2, b2, losses

# =========================================================
# Step 8: Prediction Function
# =========================================================

def predict(X, W1, b1, W2, b2):

    _, _, _, A2 = forward(X, W1, b1, W2, b2)

    return (A2 > 0.5).astype(int)

# =========================================================
# Step 9: Train the Model
# =========================================================

input_dim = 2
hidden_dim = 10
output_dim = 1

W1, b1, W2, b2, losses = train(
    X_train,
    y_train,
    input_dim,
    hidden_dim,
    output_dim,
    epochs=1000,
    learning_rate=0.1
)

# =========================================================
# Step 10: Plot Training Loss
# =========================================================

plt.figure(figsize=(8, 5))

plt.plot(losses)

plt.title("Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")

plt.grid(True)

plt.show()

# =========================================================
# Step 11: Evaluate Model
# =========================================================

y_pred = predict(X_test, W1, b1, W2, b2)

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("==============================")

# =========================================================
# END OF PROGRAM
# =========================================================
```

# 7. HOW TO RUN THE PROGRAM

## METHOD 1 — Using Terminal

python program2_dnn_classification.py

## METHOD 2 — Using Jupyter Notebook

jupyter notebook

Run cells using:

Shift + Enter

# 8. EXPECTED OUTPUT

Epoch 0, Loss: 0.6932
Epoch 100, Loss: 0.2484
Epoch 200, Loss: 0.2052

Training Loss Graph will appear.

Test Accuracy: 97.50%

# 9. IMPORTANT CONCEPTS

## What is Deep Neural Network?

A Deep Neural Network (DNN) is a neural network having multiple layers.

Input Layer → Hidden Layer → Output Layer

## What is ReLU?

ReLU (Rectified Linear Unit):

f(x) = max(0, x)

Used for introducing non-linearity.

## What is Sigmoid Function?

Sigmoid converts values between 0 and 1.

Used for binary classification.

## What is Forward Propagation?

Data moves from input layer to output layer.

## What is Backward Propagation?

Weights are updated using error gradients.

# 10. COMMON ERRORS + FIXES

## ERROR 1

ModuleNotFoundError: No module named sklearn

### Fix

pip install scikit-learn

## ERROR 2

ModuleNotFoundError: No module named matplotlib

### Fix

pip install matplotlib

## ERROR 3

Overflow encountered in exp

### Fix

Reduce learning rate.

# 11. VIVA QUESTIONS WITH ANSWERS

Q1. What is a neural network?

A neural network is a computational model inspired by the human brain.

Q2. What is backpropagation?

It is a process of updating weights using gradients.

Q3. What is activation function?

It introduces non-linearity into the neural network.

Q4. Why ReLU is used?

It is computationally efficient and reduces vanishing gradient problem.

Q5. What is sigmoid used for?

Binary classification problems.

Q6. What is epoch?

One complete pass through the training dataset.

Q7. What is loss function?

It measures prediction error.

# 12. CONCLUSION

Thus, the Deep Neural Network for classification was successfully implemented using NumPy and evaluated using accuracy metrics.
