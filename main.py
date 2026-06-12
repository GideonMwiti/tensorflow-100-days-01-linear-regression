import os
# Suppress TensorFlow logging to keep output clean
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

def main():
    print("====================================================")
    print("Project 1: Linear Regression with TensorFlow 2")
    print("Goal: Learn the relationship y = 3x + 2")
    print("====================================================\n")

    # 1. Generate synthetic dataset with noise: y = 3x + 2 + noise
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # 100 random float values in range [-2, 4]
    X = np.random.uniform(-2, 4, 100)
    noise = np.random.normal(0, 0.2, 100)  # Standard deviation of 0.2
    Y = 3 * X + 2 + noise

    print(f"Generated {len(X)} synthetic data points.")
    print(f"X range: [{X.min():.2f}, {X.max():.2f}]")
    print(f"True function: y = 3x + 2\n")

    # 2. Build the Linear Regression Model
    # A single unit Dense layer acts as a linear model: y = w*x + b
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,)),
        tf.keras.layers.Dense(units=1)
    ])

    # 3. Compile the Model
    # We use Stochastic Gradient Descent (SGD) optimizer and Mean Squared Error (MSE) loss
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.05)
    model.compile(optimizer=optimizer, loss='mean_squared_error')

    # Custom callback to print progress during training
    class EpochLogCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            epoch_num = epoch + 1
            if epoch_num % 25 == 0 or epoch_num == 1:
                weights = self.model.layers[0].get_weights()
                w = weights[0][0][0]
                b = weights[1][0]
                print(f"Epoch {epoch_num:3d}/150 - loss: {logs['loss']:.4f} - Learned Weight (w): {w:.4f} - Learned Bias (b): {b:.4f}")

    # 4. Train the Model
    print("Starting model training...")
    history = model.fit(
        X, Y, 
        epochs=150, 
        batch_size=16, 
        verbose=0, 
        callbacks=[EpochLogCallback()]
    )
    print("Training completed.\n")

    # 5. Extract Final Weights and Evaluate
    weights = model.layers[0].get_weights()
    w_final = weights[0][0][0]
    b_final = weights[1][0]

    print("--- Final Parameters ---")
    print(f"True weight: 3.0000, Learned weight: {w_final:.4f}")
    print(f"True bias:   2.0000, Learned bias:   {b_final:.4f}\n")

    # 6. Predict for a new value (x = 10.0)
    x_test = np.array([10.0])
    y_pred = model.predict(x_test, verbose=0)[0][0]
    y_true = 3.0 * 10.0 + 2.0
    print("--- Model Inference ---")
    print(f"Prediction for x = 10.0: {y_pred:.4f}")
    print(f"True target value:       {y_true:.4f}")
    print(f"Absolute Error:          {abs(y_pred - y_true):.4f}\n")

    # 7. Visualization
    print("Generating and saving results visualization...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Loss Curve
    ax1.plot(history.history['loss'], label='MSE Loss', color='#1a73e8', linewidth=2.5)
    ax1.set_title('Training Loss Curve', fontsize=14, fontweight='bold', pad=10)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (MSE)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(fontsize=11)

    # Plot 2: Regression fit
    ax2.scatter(X, Y, label='Synthetic Data (y = 3x + 2 + noise)', color='#e8f0fe', edgecolor='#1a73e8', alpha=0.7, s=40)
    
    # Generate points to draw lines
    x_range = np.linspace(-2, 4, 100)
    ax2.plot(x_range, 3 * x_range + 2, label='True Line (y = 3x + 2)', color='#e37400', linestyle='--', linewidth=2)
    ax2.plot(x_range, w_final * x_range + b_final, label=f'Learned Line (y = {w_final:.2f}x + {b_final:.2f})', color='#12b5cb', linewidth=2.5)
    
    ax2.set_title('Model Fit Comparison', fontsize=14, fontweight='bold', pad=10)
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel('y', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    
    # Save path relative to the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'regression_results.png')
    plt.savefig(plot_path, dpi=150)
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
