import argparse
from qaia.cli import execute
from qaia.checkpoint import export_parameters

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default="parameters.json")
    execute(parser, export_parameters)
