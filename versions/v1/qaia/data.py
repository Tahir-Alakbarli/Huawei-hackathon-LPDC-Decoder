from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np


def binary_array(value, name):
    a = np.asarray(value)
    if not np.isin(a, [0, 1]).all():
        raise ValueError(f"{name} must contain only 0 and 1")
    return a.astype(np.uint8)


@dataclass
class Case:
    name: str
    H: np.ndarray
    llr: np.ndarray
    bits: np.ndarray | None = None

    def __post_init__(self):
        self.H = binary_array(self.H, "H")
        if self.H.ndim != 2:
            raise ValueError("H must have shape [N-K,N]")
        self.m, self.n = self.H.shape
        self.k = self.n - self.m
        if not 0 < self.k < self.n:
            raise ValueError("Expected 0 < K < N, with M=N-K")
        self.llr = np.asarray(self.llr, dtype=np.float32)
        if (self.llr.ndim != 2 or self.llr.shape[1] != self.n
                or len(self.llr) == 0 or not np.isfinite(self.llr).all()):
            raise ValueError("soft_information must be finite, with shape [B,N]")
        if self.bits is not None:
            self.bits = binary_array(self.bits, "bits")
            if self.bits.shape not in [(len(self.llr), self.k),
                                      (len(self.llr), self.n)]:
                raise ValueError("bits must have shape [B,K] or [B,N]")
            if self.bits.shape[1] == self.n:
                for row in self.H:
                    syndrome = self.bits[:, np.flatnonzero(row)].sum(axis=1) % 2
                    if syndrome.any():
                        raise ValueError("Full transmitted codewords must satisfy H*c=0 (mod 2)")


def read_rows(stream, count, width, name, binary=False, keep=True):
    result = np.empty((count, width), dtype=np.uint8 if binary else np.float32) if keep else None
    for i in range(count):
        row = np.fromstring(stream.readline(), sep=" ", dtype=np.float64)
        if row.size != width or not np.isfinite(row).all():
            raise ValueError(f"Invalid {name} row {i+1}; expected {width} finite numbers")
        if binary:
            row = binary_array(row, name)
        if keep:
            result[i] = row
    return result


def read_text_case(stream, name):
    header = stream.readline().split()
    if len(header) != 4:
        raise ValueError("First line must be N K B SNR")
    n, k, batch = map(int, header[:3])
    snr = float(header[3])
    if not (0 < k < n and batch > 0 and math.isfinite(snr)):
        raise ValueError("Invalid N, K, B or SNR")
    H = read_rows(stream, n-k, n, "H", binary=True)
    llr = read_rows(stream, batch, n, "LLR")
    # G is consumed and checked, but this decoder uses H instead.
    read_rows(stream, k, n, "G", binary=True, keep=False)
    if stream.read().strip():
        raise ValueError("Unexpected data after G; one input file must contain one case")
    return Case(name, H, llr)


def load_case(path, labels=False):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if not {"H", "soft_information"}.issubset(data.files):
                raise ValueError("NPZ requires H and soft_information keys")
            truth = data["bits"] if labels and "bits" in data.files else None
            case = Case(path.name, data["H"], data["soft_information"], truth)
    else:
        with path.open(encoding="utf-8") as stream:
            case = read_text_case(stream, path.name)
        if labels:
            
            answer_path = path.with_suffix(".a")
            if not answer_path.is_file():
                answer_path = path.with_suffix(".ans")
            if not answer_path.is_file():
                raise ValueError(f"Missing transmitted bits: expected {path.with_suffix('.a')} or {answer_path}")
            with answer_path.open(encoding="utf-8") as stream:
                truth = np.fromstring(stream.read(), sep=" ", dtype=np.float64)
            width, remainder = divmod(truth.size, len(case.llr))
            if remainder or width not in (case.k, case.n):
                raise ValueError(f"{answer_path} must contain exactly B*K or B*N binary values")
            case = Case(case.name, case.H, case.llr, truth.reshape(-1, width))
    if labels and case.bits is None:
        raise ValueError(f"{path}: training/evaluation requires known transmitted bits")
    return case
