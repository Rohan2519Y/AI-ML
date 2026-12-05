import tensorflow as tf
import pandas as pd
import numpy as np
import os

data = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sonar.csv'), header=None)

X = tf.constant(data.iloc[:, 0:60].values.astype(np.float32))
Y = data.iloc[:, 60].values
Y = tf.constant(np.where(Y == 'R', 0, 1).astype(np.float32))

W = tf.Variable(tf.random.normal([60], dtype=tf.float32))
B = tf.Variable(0.0)
LR = 0.01

for epoch in range(1000):
    with tf.GradientTape() as tape:
        Z = tf.reduce_sum(X * W, axis = 1) + B
        y_pred = tf.sigmoid(Z)
        loss = tf.reduce_mean(Y * tf.math.log(1 - y_pred + 1e-7) + (1 - Y) * tf.math.log(1 - y_pred + 1e-7))
        DW, DB = tape.gradient(loss, [W, B])
        W.assign_sub(LR * DW)
        B.assign_sub(LR * DB)

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {loss.numpy()}")
            predictions = tf.where(y_pred > 0.5, 1, 0)
            accuracy = tf.reduce_mean(tf.cast(predictions == tf.cast(Y, tf.int32), tf.float32))
            print("\nAccuracy :", accuracy.numpy())