import numpy as np

class MSE:
    def __init__(self):
        self.y = None
        self.y_hat = None

    def compute_loss(self, y, y_hat):
        return np.mean(np.square(y - y_hat), keepdims=True)

    def backward(self):
        return -2*(self.y - self.y_hat) / self.y.size

    def __call__(self, *args, **kwds):
        self.y = args[0]
        self.y_hat = args[1]
        return self.compute_loss(self.y, self.y_hat)

class MAE:
    def __init__(self):
        self.y = 0
        self.y_hat = 0

    def compute_loss(self, y, y_hat):
        return np.mean((y - y_hat))

    def __call__(self, *args, **kwds):
        self.y = args[0]
        self.y_hat = args[1]
        return self.compute_loss(self.y, self.y_hat)