import numpy as np
import os
import tensorflow as tf
import cv2

rose_path = '/mnt/d/Code/AI-ML/TensorFlow/flowers/rose'
tulip_path = '/mnt/d/Code/AI-ML/TensorFlow/flowers/tulip'

X = []
Y = []

for file in os.listdir(rose_path):
    img_path = rose_path + '/' + file
    img = cv2.imread(img_path)
    img = cv2.resize(img, (50, 50))
    img = img.flatten()
    img = img / 255.0

    X.append(img)
    Y.append(0)

for file in os.listdir(tulip_path):
    img_path = tulip_path + '/' + file
    img = cv2.imread(img_path)
    img = cv2.resize(img, (50, 50))
    img = img.flatten()
    img = img / 255.0

    X.append(img)
    Y.append(1)

X = tf.constant(np.array(X, dtype = np.float32))
Y = tf.constant(np.array(Y, dtype = np.float32))

input_size = 50 * 50 * 3

W = tf.Variable(tf.random.normal([input_size], dtype = tf.float32))
B = tf.Variable(0.0)
LR = 0.01

for epoch in range(100):
    with tf.GradientTape() as tape:
        y_pred = tf.sigmoid(tf.reduce_sum(X * W, axis = 1) + B)
        loss = -tf.reduce_mean(Y * tf.math.log(y_pred + 1e-7) + (1 - Y) * tf.math.log(1 - y_pred + 1e-7))

    DW, DB = tape.gradient(loss, [W, B])
    W.assign_sub(LR * DW)
    B.assign_sub(LR * DB)

    print("Epoch : ", epoch, "\nLoss : ", loss.numpy())

prediction = tf.where(y_pred > 0.5, 1, 0)
accuracy = tf.reduce_mean(tf.cast(prediction == tf.cast(Y, tf.int32), tf.float32))
print("Accuracy : ", accuracy.numpy())

test_img = cv2.imread("/mnt/d/Code/AI-ML/TensorFlow/flowers/mtulip.jpg")
test_img = cv2.resize(test_img, (50, 50))
test_img = test_img.flatten()
test_img = test_img / 255.0
test_img = tf.constant(test_img, dtype = tf.float32)

z_test = tf.reduce_sum(test_img * W) + B
prediction = tf.sigmoid(z_test)
print("Prediction : ", prediction.numpy())

if prediction.numpy() > 0.5:
    print("Tulip")
else:
    print('Rose')