from dataclasses import dataclass
import torch

from .data import Case
from .graph import Checks


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu or install CUDA-enabled PyTorch")
    return torch.device(name)


@dataclass
class PreparedCase:
    case: Case
    graph: Checks
    llr: torch.Tensor
    targets: torch.Tensor | None

    @classmethod
    def make(cls, case, device, cache_device=False):
       
        location = device if cache_device else torch.device("cpu")
        llr = torch.from_numpy(case.llr).to(location)
        targets = None if case.bits is None else torch.as_tensor(
            case.bits[:, :case.k], dtype=torch.float32, device=location)
        return cls(case, Checks(case.H).to(device), llr, targets)

    def batch(self, indices, device):
        index = torch.as_tensor(indices, dtype=torch.long, device=self.llr.device)
        return (self.llr.index_select(0, index).to(device),
                self.targets.index_select(0, index).to(device))
