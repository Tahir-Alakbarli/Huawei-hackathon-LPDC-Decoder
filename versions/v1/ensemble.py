import argparse
import torch
from qaia.checkpoint import load_model, save_model
from qaia.cli import add_runtime, execute
from qaia.data import load_case
from qaia.inference import measure
from qaia.model import UnfoldedCIM
from qaia.runtime import PreparedCase, choose_device


def configure(args):
    device = choose_device(args.device)
    model = load_model(args.model, device)
    if not isinstance(model, UnfoldedCIM):
        raise ValueError("Six starts require a trained SimCIM checkpoint")
    model.restarts = 6
    model.selection_weight = 1.
    score = 0.
    if args.val_data:
        cases = [PreparedCase.make(load_case(path, labels=True), device) for path in args.val_data]
        score, _ = measure(model, cases, device, args.batch_size)
        print(f"Held-out score: {score:.6f}")
    save_model(model, args.out, score)
    print(f"Saved six-start checkpoint to {args.out}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', default='decoder_final.pt')
    parser.add_argument('--val-data', nargs='*')
    add_runtime(parser)
    execute(parser, configure)
