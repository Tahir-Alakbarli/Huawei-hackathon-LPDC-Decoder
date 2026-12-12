import argparse
import math
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import torch

from qaia.checkpoint import load_model
from qaia.data import load_case
from qaia.inference import predictions
from qaia.runtime import PreparedCase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='submission.cpp')
    parser.add_argument('--model', default='decoder_final.pt')
    parser.add_argument('--data', nargs='+', required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = load_model(args.model, torch.device('cpu'))
    total, worst_seconds = 0., 0.
    with tempfile.TemporaryDirectory() as folder:
        binary = str(Path(folder)/'decoder')
        subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra',
                        args.source, '-o', binary], check=True)
        for name in args.data:
            case = load_case(name, labels=True)
            started = time.perf_counter()
            with open(name,'rb') as data:
                result = subprocess.run([binary], stdin=data, capture_output=True,
                                        check=True, timeout=120)
            seconds = time.perf_counter()-started
            worst_seconds = max(worst_seconds, seconds)
            bits = np.fromstring(result.stdout.decode('ascii'),sep=' ',dtype=np.uint8)
            if bits.size != len(case.llr)*case.n:
                raise ValueError(f'{name}: C++ returned {bits.size} bits, expected {len(case.llr)*case.n}')
            cpp = bits.reshape(len(case.llr),case.n)
            py = predictions(model, PreparedCase.make(case,torch.device('cpu')),
                             torch.device('cpu'), batch_size=16)
            mismatches = np.count_nonzero(cpp != py)
            if mismatches:
                raise ValueError(f'{name}: C++ differs from PyTorch at {mismatches} bits')
            ber = np.mean(cpp[:,:case.k] != case.bits[:,:case.k])
            score = -10*math.log10(max(float(ber),1e-10))
            total += score
            print(f'{name}: BER={ber:.7f} score={score:.4f} C++_seconds={seconds:.3f} exact_match=yes',flush=True)
    print(f'Score sum over supplied cases: {total:.6f}; slowest C++ case: {worst_seconds:.3f}s')


if __name__ == '__main__':
    main()
