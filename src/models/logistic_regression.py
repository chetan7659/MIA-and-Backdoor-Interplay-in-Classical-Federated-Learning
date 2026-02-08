# src/models/logistic_regression.py
import numpy as np

class LogisticRegressionNumPy:
    """
    Simple logistic regression implemented with NumPy.
    Binary classification: labels in {0,1}
    Model parameter is weight vector w (shape d,) and bias b (scalar).
    """
    def __init__(self, input_dim, seed=0):
        rng = np.random.RandomState(seed)
        self.w = rng.normal(scale=0.01, size=(input_dim,))
        self.b = 0.0

    def predict_proba(self, X):
        z = X.dot(self.w) + self.b
        # numerically stable sigmoid
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def get_params_vector(self):
        """Return parameters concatenated as a single vector for convenience."""
        return np.concatenate([self.w, np.array([self.b])])

    def set_params_vector(self, v):
        self.w = v[:-1].copy()
        self.b = float(v[-1])

    def loss_and_grad(self, X, y, reg=0.0):
        """
        Returns (loss, grad_w, grad_b) for logistic loss with L2 reg.
        """
        n = X.shape[0]
        p = self.predict_proba(X)
        # Clip p for numerical stability
        eps = 1e-12
        p = np.clip(p, eps, 1 - eps)
        loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * reg * np.sum(self.w ** 2)
        # gradients
        error = p - y  # shape (n,)
        grad_w = X.T.dot(error) / n + reg * self.w
        grad_b = np.mean(error)
        return loss, grad_w, grad_b
