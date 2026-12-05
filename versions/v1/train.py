import argparse
from qaia.cli import add_runtime, execute
from qaia.training import training

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--val-data", nargs="+")
    parser.add_argument("--out", default="decoder.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--algorithm", choices=("dsb", "cim"), default="dsb")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cache-device", action="store_true",
                        help="Keep all training/validation tensors on the selected device")
    add_runtime(parser)
    execute(parser, training)
