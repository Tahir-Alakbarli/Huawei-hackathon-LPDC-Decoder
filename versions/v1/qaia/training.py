from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import save_model, load_model
from .data import Case, load_case
from .inference import measure
from .model import UnfoldedDSB, UnfoldedCIM
from .runtime import choose_device, PreparedCase


def split_cases(args, rng):
    cases = [load_case(path, labels=True) for path in args.data]
    if args.val_data:
        training_paths = {str(Path(p).resolve()) for p in args.data}
        validation_paths = {str(Path(p).resolve()) for p in args.val_data}
        if training_paths & validation_paths:
            raise ValueError("Training and validation paths must be different")
        return cases, [load_case(p, labels=True) for p in args.val_data]
    training, validation = [], []
    for case in cases:
        if len(case.llr) < 2:
            raise ValueError("Automatic validation split needs >=2 rows per case")
        order = rng.permutation(len(case.llr))
        count = max(1, int(len(order)*.2))
        for destination, index in ((validation, order[:count]), (training, order[count:])):
            destination.append(Case(case.name, case.H, case.llr[index], case.bits[index]))
    print("Using a seeded 80/20 row split. Separate validation matrices are preferable.", file=sys.stderr)
    return training, validation


def training(args):
    device = choose_device(args.device)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    train_cases, validation_cases = split_cases(args, rng)
    
    cases = [PreparedCase.make(c, device, args.cache_device) for c in train_cases]
    validation = [PreparedCase.make(c, device, args.cache_device) for c in validation_cases]
    model = (UnfoldedCIM(args.steps) if args.algorithm == "cim" else UnfoldedDSB(args.steps)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"device={device}, steps={model.steps}, trainable_parameters="
          f"{sum(p.numel() for p in model.parameters())}", file=sys.stderr)
    score, tie = measure(model, validation, device, args.batch_size)
    best = (score, -tie)
    save_model(model, args.out, score)
    for epoch in range(1, args.epochs+1):
        model.train()
        total, batches = torch.zeros((), device=device), 0
        start_time = time.perf_counter()
        for case_id in rng.permutation(len(cases)):
            prepared = cases[case_id]
            order = rng.permutation(len(prepared.case.llr))
            for start in range(0, len(order), args.batch_size):
                r, target = prepared.batch(order[start:start+args.batch_size], device)
                optimizer.zero_grad(set_to_none=True)
                positions = model(r, prepared.graph)
                loss = F.binary_cross_entropy_with_logits(-4*positions[:, :prepared.case.k], target)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += loss.detach()
                batches += 1
        score, tie = measure(model, validation, device, args.batch_size, verbose=False)
        improved = (score, -tie) > best
        if improved:
            best = (score, -tie)
            save_model(model, args.out, score)
        print(f"epoch={epoch:03d} loss={total.item()/batches:.6f} validation_score={score:.4f} "
              f"seconds={time.perf_counter()-start_time:.1f}{' saved' if improved else ''}", file=sys.stderr)
    print(f"Best checkpoint: {args.out}, validation score={best[0]:.4f}", file=sys.stderr)
    measure(load_model(args.out, device), validation, device, args.batch_size)
