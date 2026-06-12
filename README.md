# Project 1: Linear Regression with TensorFlow 2

Welcome to the first project of the **100 Projects in 100 Days** journey! In this project, we implement a fundamental Machine Learning model: **Linear Regression**, using TensorFlow 2's Keras API.

---

## 🎯 Goal
Build a single-neuron neural network to learn the linear mapping:
$$y = 3x + 2$$
from a synthetic dataset with added Gaussian noise. We verify the model's accuracy by checking its learned weights ($w \approx 3, b \approx 2$) and running inference for an unseen input ($x = 10$).

---

## 📖 Background & Mathematical Formulation

### Linear Regression
Linear regression models the relationship between a dependent scalar variable $y$ and an independent variable $x$. The hypothesis function is defined as:
$$\hat{y} = w \cdot x + b$$
where:
*   $w$ is the **Weight** (slope).
*   $b$ is the **Bias** (y-intercept).
*   $\hat{y}$ is the model's prediction.

### Loss Function
To train our model, we minimize the difference between predictions $\hat{y}$ and actual labels $y$ using the **Mean Squared Error (MSE)** loss:
$$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$

### Optimization (Stochastic Gradient Descent)
We update the parameters $w$ and $b$ using gradient descent with a learning rate $\eta$:
$$w \leftarrow w - \eta \frac{\partial \text{Loss}}{\partial w}$$
$$b \leftarrow b - \eta \frac{\partial \text{Loss}}{\partial b}$$

---

## 🛠️ Implementation Details

*   **Framework**: TensorFlow 2 (Keras API)
*   **Dataset**: 100 synthetic points with $x \in [-2, 4]$ and $y = 3x + 2 + \mathcal{N}(0, 0.2)$.
*   **Model Architecture**: A Sequential model consisting of a single `Dense` layer with `units=1` and `input_shape=[1]`.
*   **Optimizer**: SGD (Stochastic Gradient Descent) with a learning rate of $0.05$.
*   **Epochs**: 150
*   **Batch Size**: 16

---

## ⚙️ Running the Project

To run this project, execute the Python script from the workspace directory:

```bash
# Navigate to the workspace and execute main.py
python 01_linear_regression/main.py
```

### Dependencies
Make sure you have the required dependencies installed:
```bash
pip install tensorflow numpy matplotlib
```

---

## 📊 Results & Visualization

Upon completion of training, the model outputs the final learned parameters and saves a high-quality visualization to `regression_results.png`.

The visualization contains:
1.  **Training Loss Curve**: Illustrates the convergence of Mean Squared Error (MSE) loss over 150 epochs.
2.  **Model Fit Comparison**: Scatter plot showing the noisy synthetic data points, the true relationship line ($y = 3x + 2$), and the model's learned regression line.

### Generated Visualization
![Regression Results](regression_results.png)
