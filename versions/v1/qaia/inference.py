import math
import sys
import numpy as np
import torch

from .runtime import PreparedCase


@torch.inference_mode()
def predictions(model, prepared, device, batch_size=64):
    model.eval()
    case = prepared.case
    output = np.empty((len(case.llr), case.n), dtype=np.uint8)
    for start in range(0, len(case.llr), batch_size):
        stop = min(start+batch_size, len(case.llr))
        r = prepared.llr[start:stop].to(device)
        output[start:stop] = (model(r, prepared.graph) < 0).to(torch.uint8).cpu().numpy()
    return output


def measure(model, prepared_cases, device, batch_size=64, verbose=True):
    score, tie_break = 0., 0.
    for prepared in prepared_cases:
        case = prepared.case
        if case.bits is None:
            raise ValueError("Evaluation requires known transmitted bits")
        decoded = predictions(model, prepared, device, batch_size)
        truth = case.bits[:, :case.k]
        ber = float(np.mean(decoded[:, :case.k] != truth))
        raw_ber = float(np.mean((case.llr[:, :case.k] < 0) != truth))
        with torch.inference_mode():
            invalid = 0
            for start in range(0, len(decoded), batch_size):
                bits = torch.as_tensor(decoded[start:start+batch_size], dtype=torch.float32, device=device)
                products = prepared.graph.products(1-2*bits)
                invalid += int((products < 0).any(-1).sum().item())
        contribution = -10*math.log10(max(ber, 1e-10))
        score += contribution
        tie_break += float(np.mean(decoded != case.bits)) if case.bits.shape[1] == case.n else ber
        if verbose:
            print(f"{case.name}: N={case.n}, K={case.k}, raw_BER={raw_ber:.6g}, "
                  f"decoded_BER={ber:.6g}, parity_valid={100*(1-invalid/len(decoded)):.2f}%, "
                  f"score_part={contribution:.4f}", file=sys.stderr)
    return score, tie_break
