import argparse
import sys
import numpy as np

from qaia.checkpoint import load_model
from qaia.cli import add_runtime, execute
from qaia.data import load_case, read_text_case
from qaia.inference import predictions
from qaia.runtime import PreparedCase, choose_device


def decode(args):
    device = choose_device(args.device)
    model = load_model(args.model, device)
    case = read_text_case(sys.stdin, "stdin") if args.input == "-" else load_case(args.input, labels=False)
    prepared = PreparedCase.make(case, device)
    bits = predictions(model, prepared, device, args.batch_size)
    np.savetxt(sys.stdout if args.output == "-" else args.output, bits, fmt="%d")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", default="-", help="Input .in/.npz, or - for stdin")
    parser.add_argument("--output", default="-", help="Decoded bits, or - for stdout")
    add_runtime(parser, batch_size=64)
    execute(parser, decode)
