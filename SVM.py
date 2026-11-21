import numpy as np
import matplotlib.pyplot as plt

class SVM:
    def __init__(self):
        self.W = np.zeros(2)
        self.b = 0

    def fit(self, X, Y, lr = 0.01):
        for i in range(len(X)):
            score = np.dot(self.W, X[i]) + self.b
            if Y[i] * score < 1:
                self.W = self.W + lr * Y[i] * X[i]
                self.b = self.b + lr * Y[i]

    def predict(self, X):
        score = np.dot(self.W, X) + self.b
        if score >= 1:
            return 'Dog'
        elif score <= -1:
            return 'Cat'
        else:
            return 'Center'

    def plot(self, X, Y):
        plt.scatter(X[Y == -1, 0], X[Y == -1, 1], color = 'blue', marker = 's', label = 'Cat')
        plt.scatter(X[Y == 1, 0], X[Y == 1, 1], color = 'red', marker = 's', label = 'Dog')
        plt.title("SVM: Cat vs Dog")
        plt.xlim(0, 30)
        plt.ylim(0, 75)
        plt.legend()
        plt.grid(True)
        plt.show()

X = np.array([
    [2, 20],
    [3, 25],
    [4, 30],
    [15, 50],
    [20, 60],
    [25, 70]
])

Y = np.array([-1, -1, -1, 1, 1, 1])

model = SVM()
model.fit(X, Y, 0.01)

new_animal = np.array([5, 25])

print('Prediction: ', model.predict(new_animal))
print('Weights: ', model.W)
print('Bias: ', model.b)

model.plot(X, Y)