import numpy as np
    
class LinearLayer:
    def __init__(self, in_: int, out_: int):
        self.in_ = in_
        self.out_ = out_
        self.weights = np.random.normal(loc=0.0, scale=1.0, size=(out_,in_))
        self.bias = np.random.normal(loc=0.0, scale=1.0, size=(1, out_))
        self.x = 0
    
    def forward(self, x):
        self.x = x
        w_T = np.transpose(self.weights)
        self.a = np.dot(x, w_T) + self.bias
        return self.a

    def backward(self, delta):
        self.dl_dw = np.dot(delta.T, self.x)
        delta_back = np.dot(delta, self.weights)
        return delta_back 

    def __call__(self, *args, **kwds):
        return self.forward(args[0])
    
    def __repr__(self):
        return(
            f"LinearLayer({self.in_}, {self.out_})"
        )
