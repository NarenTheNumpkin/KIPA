import numpy as np
    
class LinearLayer:
    def __init__(self, in_: int, out_: int):
        self.weight = np.random.normal(loc=0.0, scale=1.0, size=(out_,in_))
        self.bias = np.random.normal(loc=0.0, scale=1.0, size=(1, out_))
    
    def forward(self, x):
        w_T = np.transpose(self.weight)
        return np.dot(x, w_T) + self.bias
    
    def __call__(self, *args, **kwds):
        return self.forward(args[0])
