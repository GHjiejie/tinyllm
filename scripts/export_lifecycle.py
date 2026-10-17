"""Export the local lifecycle as a portable, read-only dashboard snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyllm.lifecycle import collect_lifecycle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.project_root / "web/public/data/lifecycle.json"
    snapshot = collect_lifecycle(args.project_root, source="recorded-snapshot")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Exported {len(snapshot['stages'])} stages, {len(snapshot['runs'])} runs: "
        f"{output} ({output.stat().st_size:,} bytes)"
    )
    for warning in snapshot["warnings"]:
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
