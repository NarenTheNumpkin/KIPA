import numpy as np
from activations import Sigmoid
from layer import LinearLayer
from util import Sequential
from losses import MSE

sequential = Sequential(
    [
        LinearLayer(4, 3),
        LinearLayer(3, 1),
        Sigmoid()
    ]
)

loss_fn = MSE()
target = np.array([9.0])

x = np.array([[1, 2, 3, 4]])
pred = sequential(x)
loss = loss_fn(target, pred)
sequential.backward(loss_fn.backward())
