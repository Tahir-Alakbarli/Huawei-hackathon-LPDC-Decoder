from pathlib import Path
import json
import torch
from .model import UnfoldedDSB, UnfoldedCIM


def save_model(model, path, score):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "steps": model.steps,
                "algorithm": "cim" if isinstance(model, UnfoldedCIM) else "dsb",
                "restarts": getattr(model, "restarts", 1),
                "selection_weight": getattr(model, "selection_weight", 1.),
                "validation_score": score,
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, path)


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1:
        raise ValueError("Unsupported model file format")
    algorithm = state.get("algorithm", "dsb")
    if algorithm not in ("dsb", "cim"):
        raise ValueError(f"Unknown QAIA algorithm: {algorithm}")
    model = (UnfoldedCIM if algorithm == "cim" else UnfoldedDSB)(state["steps"])
    model.load_state_dict(state["state_dict"])
    if algorithm == "cim":
        model.restarts = state.get("restarts", 1)
        model.selection_weight = state.get("selection_weight", 1.)
    return model.to(device).eval()


def export_parameters(args):
    model = load_model(args.model, torch.device("cpu"))
    dt, p, xi, lam = model.schedules()
    cim = isinstance(model, UnfoldedCIM)
    payload = {"format_version": 1, "algorithm": "higher_order_SimCIM" if cim else "higher_order_dSB",
               "integrator": "saturated_first_order" if cim else "momentum_then_position_then_inelastic_wall",
               "steps": model.steps, "llr_normalization": "per_word_mean_absolute_clamp_1e-8",
               "initial_position": "0.8*tanh(init_gain*normalized_llr)",
               "initial_momentum": 0, "init_gain": (2*model.raw_init.sigmoid()).item() if cim else model.raw_init.sigmoid().item(),
               "restarts": getattr(model, "restarts", 1),
               "selection_weight": getattr(model, "selection_weight", 1.),
               "sign_zero": 1, "dt": dt.tolist(), "p": p.tolist(),
               "xi": xi.tolist(), "lambda": lam.tolist()}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {path.stat().st_size} bytes to {path}")
