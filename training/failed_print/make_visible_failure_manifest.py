"""Derive a reviewed binary failure target without treating unknowns as healthy.

The source manifest and output live outside Git. A positive spaghetti or
detachment label means visible failure. A negative requires both labels to be
explicitly negative; otherwise the row is omitted from this experiment.
"""

import argparse
import json
from pathlib import Path


def derive(row):
    labels = row["labels"]
    values = (labels["spaghetti"], labels["detachment"])
    if 1 in values:
        return 1
    if values == (0, 0):
        return 0
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    counts = {0: 0, 1: 0, None: 0}
    output = []
    for line in Path(args.source).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        target = derive(row)
        counts[target] += 1
        if target is None:
            continue
        row["labels"]["visible_failure"] = target
        row["review"] = (row.get("review", "") + "; visible_failure derived from reviewed "
                         "spaghetti/detachment labels").strip("; ")
        output.append(json.dumps(row, sort_keys=True))
    Path(args.output).write_text("\n".join(output) + "\n")
    print(json.dumps({"included": len(output), "positive": counts[1],
                      "negative": counts[0], "unknown_excluded": counts[None]}))


if __name__ == "__main__":
    main()
