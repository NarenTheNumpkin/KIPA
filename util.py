class Sequential:
    def __init__(self, layers: list):
        self.sequence = layers

    def __call__(self, *args, **kwds):
        x = args[0]
        for layer in self.sequence:
            x = layer(x)
        return x
    
    def __iter__(self):
        for layer in self.sequence:
            yield layer

    def __repr__(self):
        return (
            "Sequential(\n  " + "\n  ".join(str(layer) for layer in self.sequence) + "\n)"
            )

    def backward(self, grad):
        for layer in reversed(self.sequence):
            grad = layer.backward(grad)