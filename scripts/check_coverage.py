"""Enforce per-module coverage gates recorded in the v0.2/v0.3 PRDs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

THRESHOLDS = {
    "src/tinyllm/data_cache.py": 90.0,
    "src/tinyllm/checkpoint.py": 90.0,
    "src/tinyllm/compare.py": 90.0,
    "src/tinyllm/experiment.py": 90.0,
    "src/tinyllm/model/gpt.py": 90.0,
    "src/tinyllm/model/norm.py": 90.0,
    "src/tinyllm/model/position.py": 90.0,
}


def main() -> None:
    report_path = Path(sys.argv[1] if len(sys.argv) > 1 else "coverage.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    for module, threshold in THRESHOLDS.items():
        try:
            percentage = float(report["files"][module]["summary"]["percent_covered"])
        except KeyError:
            failures.append(f"{module}: missing from coverage report")
            continue
        print(f"{module}: {percentage:.2f}% (required {threshold:.2f}%)")
        if percentage < threshold:
            failures.append(
                f"{module}: {percentage:.2f}% is below required {threshold:.2f}%"
            )
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
