import numpy as np
from qaia.data import Case


def demo_case(n, k, batch, rng):
    A = np.zeros((n-k, k), dtype=np.uint8)
    for row in A:
        row[rng.choice(k, size=min(6, k), replace=False)] = 1
    H = np.concatenate((A, np.eye(n-k, dtype=np.uint8)), axis=1)
    u = rng.integers(0, 2, (batch, k), dtype=np.uint8)
    parity = (u.astype(np.int32) @ A.T.astype(np.int32)) % 2
    bits = np.concatenate((u, parity.astype(np.uint8)), axis=1)
    sigma = .8
    received = 1-2*bits.astype(np.float32) + rng.normal(0, sigma, bits.shape)
    llr = (2*received/sigma**2).astype(np.float32)
    return Case("BPSK test fixture", H, llr, bits)
