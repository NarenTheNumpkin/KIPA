import numpy as np
from activations import Sigmoid
from neuron import LinearLayer
from util import Sequential

sequential = Sequential(
    [
        LinearLayer(4, 3),
        LinearLayer(3, 1),
        Sigmoid()
    ]
)

x = np.array([[1, 2, 3, 4]])
print(sequential(x))