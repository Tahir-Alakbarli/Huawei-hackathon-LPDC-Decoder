import argparse

from qaia.checkpoint import load_model
from qaia.cli import add_runtime, execute
from qaia.data import load_case
from qaia.inference import measure
from qaia.runtime import PreparedCase, choose_device


def evaluate(args):
    device = choose_device(args.device)
    model = load_model(args.model, device)
    cases = [PreparedCase.make(load_case(p, labels=True), device) for p in args.data]
    score, _ = measure(model, cases, device, args.batch_size)
    print(f"Sum of score contributions for supplied cases: {score:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", nargs="+", required=True)
    add_runtime(parser, batch_size=64)
    execute(parser, evaluate)
