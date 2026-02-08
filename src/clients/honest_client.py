# src/clients/honest_client.py
import numpy as np
from typing import Tuple

def local_train(model, X, y, local_epochs=1, batch_size=32, lr=0.1, reg=0.0, seed=0):
    """
    Perform simple SGD on the client's local data and return model update (delta params).
    model: instance of LogisticRegressionNumPy
    Returns: delta_vector = local_params - global_params
    """
    rng = np.random.RandomState(seed)
    n = X.shape[0]
    # get initial params
    v0 = model.get_params_vector()
    for epoch in range(local_epochs):
        # simple epoch: shuffle and do mini-batch SGD
        perm = rng.permutation(n)
        X_shuf = X[perm]
        y_shuf = y[perm]
        for i in range(0, n, batch_size):
            xb = X_shuf[i:i+batch_size]
            yb = y_shuf[i:i+batch_size]
            _, grad_w, grad_b = model.loss_and_grad(xb, yb, reg=reg)
            # gradient step
            model.w -= lr * grad_w
            model.b -= lr * grad_b
    v1 = model.get_params_vector()
    delta = v1 - v0
    return delta
