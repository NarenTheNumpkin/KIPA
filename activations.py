import numpy as np

class Sigmoid:
    def __init__(self):
        pass
    
    def forward(self, x):
        return 1/(1+np.exp(x))
    
    def __call__(self, *args, **kwds):
        return self.forward(args[0])
    
class ReLU:
    def __init__(self):
        pass

    def forward(self, x):
        return np.maximum(0, x)
    
    def __call__(self, *args, **kwds):
        return self.forward(args[0])

class Softmax:
    def __init__(self):
        pass

    def forward(self, x):
        return (np.exp(x) / np.sum(np.exp(x)))

    def __call__(self, *args, **kwds):
        return self.forward(args[0])