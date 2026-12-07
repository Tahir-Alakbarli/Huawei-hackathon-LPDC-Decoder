import sys
import torch


def add_runtime(parser, batch_size=16):
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--threads", type=int, default=4)


def execute(parser, handler):
    args = parser.parse_args()
    if getattr(args, "threads", 1) < 1 or getattr(args, "batch_size", 1) < 1:
        parser.error("threads and batch-size must be positive")
    if getattr(args, "epochs", 1) < 1 or getattr(args, "lr", 1.) <= 0:
        parser.error("epochs and lr must be positive")
    torch.set_num_threads(getattr(args, "threads", 4))
    try:
        handler(args)
    except (ValueError, OSError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
