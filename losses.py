import numpy as np

class MSE:
    def __init__(self):
        pass

    def compute_loss(self, y, y_hat):
        return np.mean(np.square(y - y_hat))

    def __call__(self, *args, **kwds):
        return self.compute_loss(args[0], args[1])

class MAE:
    def __init__(self):
        pass

    def compute_loss(self, y, y_hat):
        return np.mean((y - y_hat))

    def __call__(self, *args, **kwds):
        return self.compute_loss(args[0], args[1])