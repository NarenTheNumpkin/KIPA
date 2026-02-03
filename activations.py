import numpy as np

class Sigmoid:
    def __init__(self):
        self.out = 0
    
    def forward(self, x):
        self.out = 1/(1+np.exp(x))
        return self.out
    
    def backward(self, delta):
        return delta*(self.out * (1 - self.out))
    
    def __call__(self, *args, **kwds):
        return self.forward(args[0])
    
    def __repr__(self):
        return (
            f"Sigmoid()"
        )
    
class ReLU:
    def __init__(self):
        self.out = 0

    def forward(self, x):
        return np.maximum(0, x)
    
    def backward(self, x):
        return (x if x > 0 else 0)
    
    def __call__(self, *args, **kwds):
        return self.forward(args[0])
    
    def __repr__(self):
        return (
            f"ReLU()"
        )

class Softmax:
    def __init__(self):
        self.out = 0

    def forward(self, x):
        return (np.exp(x) / np.sum(np.exp(x)))

    def __call__(self, *args, **kwds):
        return self.forward(args[0])
    
    def __repr__(self):
        return (
            f"Softmax()"
        )