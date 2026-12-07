
import numpy as np
import cv2
import os
import tensorflow as tf
from sklearn.model_selection import train_test_split

rose_path = '/mnt/d/Code/AI-ML/TensorFlow/flowers/rose'
tulip_path = '/mnt/d/Code/AI-ML/TensorFlow/flowers/tulip'

X = []
Y = []

print("Image loading started......")

for file in os.listdir(rose_path):
    img = cv2.imread(rose_path + '/' + file)
    img = cv2.cvtColor(cv2.resize(img, (50, 50)), cv2.COLOR_BGR2RGB)
    X.append((img / 255.0).flatten())
    Y.append(0)

for file in os.listdir(tulip_path):
    img = cv2.imread(tulip_path + '/' + file)
    img = cv2.cvtColor(cv2.resize(img, (50, 50)), cv2.COLOR_BGR2RGB)
    X.append((img / 255.0).flatten())
    Y.append(1)

print("Image loading Ended......")

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.float32)

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(7500,)),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, Y_train, epochs=100, verbose=1)

loss, accuracy = model.evaluate(X_test, Y_test)

print("Accuracy : ", accuracy)
print("Loss : ", loss)

# test_img = cv2.imread("/mnt/d/Code/AI-ML/TensorFlow/flowers/mtulip.jpg")
test_img = cv2.imread("/mnt/d/Code/AI-ML/TensorFlow/flowers/rose1.png")
test_img = cv2.cvtColor(cv2.resize(test_img, (50, 50)), cv2.COLOR_BGR2RGB)
test_img = np.array([test_img.flatten() / 255.0], dtype=np.float32)

prediction = model.predict(test_img)

print("Prediction Value : ", prediction[0][0])

if prediction[0][0] > 0.5:
    print("Tulip")
else:
    print("Rose")