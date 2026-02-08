# src/clients/dataset_loader.py
import numpy as np
from sklearn.datasets import make_classification
from typing import List, Dict

def make_partitioned_data(num_clients=10, samples_per_client=200, n_features=20, n_informative=10, non_iid=False, seed=0):
    """
    Create a synthetic binary classification dataset and partition it across clients.

    Returns: dict mapping client_id -> {"X": ndarray, "y": ndarray}
    """
    rng = np.random.RandomState(seed)
    total = num_clients * samples_per_client
    X, y = make_classification(n_samples=total, n_features=n_features, n_informative=n_informative,
                               n_redundant=0, n_classes=2, random_state=seed)

    # shuffle
    perm = rng.permutation(total)
    X = X[perm]
    y = y[perm]

    partitions = {}
    if not non_iid:
        # simple equal consecutive split
        for i in range(num_clients):
            start = i * samples_per_client
            end = start + samples_per_client
            partitions[i] = {"X": X[start:end], "y": y[start:end]}
    else:
        # non-iid: give each client majority of one class
        # for each client, sample with class bias
        for i in range(num_clients):
            # sample with bias p for class 1
            p = 0.2 + 0.6 * (i / max(1, num_clients - 1))  # varying bias for diversity
            idxs = rng.choice(total, size=samples_per_client, replace=False)
            Xi = X[idxs]
            yi = y[idxs].copy()
            # flip some labels to impose bias
            flip_mask = rng.rand(samples_per_client) < p
            yi[flip_mask] = 1
            partitions[i] = {"X": Xi, "y": yi}
    return partitions
