import numpy as np

class Neuron():
    def __init__(self):
        self.grad = 0

    def foward(self, x):
        pass
    
class LinearLayer:
    def __init__(self, in_: int, out_: int):
        self.neurons = [Neuron() for i in range(out_)]
        self.weight = np.random.normal(loc=0.0, scale=1.0, size=(out_,in_))
        self.bias = np.random.normal(loc=0.0, scale=1.0, size=(1, out_))
    
    def forward(self, x):
        w_T = np.transpose(self.weight)
        return np.dot(x, w_T) + self.bias
    
    def __call__(self, *args, **kwds):
        return self.forward(args[0])
    
ll = LinearLayer(4, 3)
x = np.array([[1, 2, 3, 4]])
res = ll(x)
print(res)