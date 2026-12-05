import tensorflow as tf
import numpy as np

print("TensorFlow Version:", tf.__version__)

# Training data
x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([2, 4, 6, 8, 10, 12], dtype=float)

# Create model
model = tf.keras.Sequential([
    tf.keras.Input(shape=(1,)),
    tf.keras.layers.Dense(1)
])

# Compile model
model.compile(optimizer='sgd', loss='mean_squared_error')

# Train model
model.fit(x, y, epochs=500, verbose=0)

# Prediction
result = model.predict(np.array([7.0]), verbose=0)

print("Prediction for 7:", result[0][0])