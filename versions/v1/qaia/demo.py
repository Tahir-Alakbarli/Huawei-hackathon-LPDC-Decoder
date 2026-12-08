from pathlib import Path
import numpy as np
from .data import Case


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
    return Case("BPSK software demo", H, llr, bits)


def make_demo(args):
    if not 0 < args.k < args.n:
        raise ValueError("Demo needs 0 < K < N")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for name, batch in (("train", 256), ("val", 128)):
        case = demo_case(args.n, args.k, batch, rng)  # new H for validation
        np.savez_compressed(out/f"{name}.npz", H=case.H,
                            soft_information=case.llr, bits=case.bits)
    print(f"Created {out}/train.npz and {out}/val.npz (synthetic BPSK demo only)")
