import argparse
import json
import math
from pathlib import Path


def build(parameters, output):
    params = json.loads(Path(parameters).read_text(encoding="utf-8"))
    if params.get("algorithm") not in ("higher_order_dSB", "higher_order_SimCIM"):
        raise ValueError("Expected an exported dSB or SimCIM model")
    steps = params["steps"]
    if not isinstance(steps, int) or not 1 <= steps <= 50:
        raise ValueError("QAIA steps must be 1..50")
    restarts = params.get("restarts", 1)
    if restarts not in (1, 6) or (restarts == 6 and params["algorithm"] != "higher_order_SimCIM"):
        raise ValueError("This C++ template supports one run or six SimCIM starts")

    def number(value):
        if not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError("Parameters must be finite numeric values")
        # C++ float literals round to the same binary32 as export's source.
        result = format(float(value), ".9g")
        if "." not in result and "e" not in result:
            result += ".0"
        return result

    replace = {"@@STEPS@@": str(steps), "@@CIM@@": "true" if params["algorithm"] == "higher_order_SimCIM" else "false",
               "@@INIT@@": number(params["init_gain"]), "@@RESTARTS@@": str(restarts),
               "@@SELECTION_WEIGHT@@": number(params.get("selection_weight", 1.))}
    for key, placeholder in (("dt", "@@DT@@"), ("p", "@@P@@"),
                             ("xi", "@@XI@@"), ("lambda", "@@LAM@@")):
        values = params[key]
        if len(values) != steps:
            raise ValueError(f"{key} should have {steps} values")
        replace[placeholder] = ",".join(number(v) + "f" for v in values)
    text = (Path(__file__).parent / "submission" / "template.cpp").read_text(encoding="utf-8")
    for key, value in replace.items():
        text = text.replace(key, value)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if path.stat().st_size >= 512 * 1024:
        raise ValueError("Submission exceeds 512 KiB")
    print(f"Generated {path} ({path.stat().st_size} bytes); submit this .cpp file")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parameters', required=True)
    parser.add_argument('--output', default='submission.cpp')
    args = parser.parse_args()
    build(args.parameters, args.output)
