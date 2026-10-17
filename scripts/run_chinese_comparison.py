"""Train equal-budget small/large Chinese corpus runs through the dashboard API."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def api(base: str, path: str, payload: dict | None = None) -> Any:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    request = urllib.request.Request(
        base + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


def run_comparison(base: str, max_steps: int) -> dict:
    small = (ROOT / "data/sample.txt").read_text(encoding="utf-8")
    large = (ROOT / "data/hongloumeng.txt").read_text(encoding="utf-8")
    # Neither validation suffix participates in the shared vocabulary reference.
    reference = small[: int(len(small) * 0.9)] + "\n\n" + large[: int(len(large) * 0.9)]
    fitted_reference = reference[: int(len(reference) * 0.9)]
    vocab = len(set(fitted_reference)) + 3
    base_parameters = 1_074_688 + 256 * vocab
    # Keep four 256-wide layers and size the MLP for the expanded embedding table.
    d_ff = round((3_279_872 - base_parameters) / 2052 / 16) * 16
    if not 32 <= d_ff <= 2048:
        raise ValueError("Vocabulary cannot fit the requested model budget")
    parameters = base_parameters + 2052 * d_ff
    directory = ROOT / "artifacts/chinese-comparison"
    directory.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {
        "modelParameters": parameters,
        "vocabSize": vocab,
        "dFf": d_ff,
        "smallCharacters": len(small),
        "largeCharacters": len(large),
        "corpusGrowth": len(large) / len(small),
        "tokenBudgetPerRun": max_steps * 8 * 64,
        "tokenizerReferenceSha256": hashlib.sha256(reference.encode()).hexdigest(),
        "tokenizerReferencePolicy": (
            "Concatenate only the 90% training prefix of each corpus; "
            "tokenizer fits the first 90% of that reference. No validation text."
        ),
        "source": "https://www.gutenberg.org/ebooks/24264",
        "runs": {},
    }
    destination = directory / "experiment.json"

    def save() -> None:
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(destination)

    common = {
        "nLayers": 4,
        "dModel": 256,
        "nHeads": 4,
        "dFf": d_ff,
        "contextLength": 64,
        "batchSize": 8,
        "maxSteps": max_steps,
        "learningRate": 0.001,
        "minLearningRate": 0.0001,
        "dropout": 0.1,
        "weightDecay": 0.1,
        "gradientClip": 1.0,
        "warmupSteps": min(100, max_steps - 1),
        "evalInterval": min(250, max_steps),
        "seed": 1337,
        "device": "auto",
        "previewPrompt": "清晨，",
        "previewTokens": 64,
        "tokenizerCorpusText": reference,
    }
    print(
        json.dumps(
            {k: v for k, v in metadata.items() if k != "runs"}, ensure_ascii=False
        ),
        flush=True,
    )
    save()
    for key, name, text, source in [
        (
            "small",
            f"小语料控制 · 328万 · {max_steps}步",
            small,
            "TinyLLM原创合成样例；MIT；data/sample.txt",
        ),
        (
            "large",
            f"中文语料《红楼梦》· 328万 · {max_steps}步",
            large,
            "曹雪芹《紅樓夢》；Project Gutenberg #24264；18世纪原文；https://www.gutenberg.org/ebooks/24264",
        ),
    ]:
        request = {**common, "name": name, "corpusText": text, "corpusSource": source}
        run = api(base, "/runs", request)["run"]
        metadata["runs"][key] = {"id": run["id"], "name": name, "status": run["status"]}
        save()
        print(f"{key}: {run['id']} started", flush=True)
        previous_step = -250
        while True:
            run = api(base, f"/runs/{run['id']}")["run"]
            if run["step"] - previous_step >= 250 or run["status"] in {
                "completed",
                "stopped",
                "failed",
            }:
                print(f"{key}: {run['status']} {run['step']}/{max_steps}", flush=True)
                previous_step = run["step"]
            if run["status"] in {"completed", "stopped", "failed"}:
                metadata["runs"][key].update(
                    status=run["status"], step=run["step"], parameters=run["parameters"]
                )
                save()
                if run["status"] != "completed":
                    raise RuntimeError(
                        f"Run did not complete: {run.get('error') or run['status']}"
                    )
                break
            time.sleep(2)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:5181/api")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate the matched final checkpoints and publish evidence to the page",
    )
    args = parser.parse_args()
    if not 2 <= args.max_steps <= 10000:
        parser.error("--max-steps must be between 2 and 10000")
    result = run_comparison(args.api, args.max_steps)
    if args.evaluate:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/evaluate_chinese_comparison.py"),
                "--small-run-id",
                result["runs"]["small"]["id"],
                "--large-run-id",
                result["runs"]["large"]["id"],
            ],
            check=True,
        )
        shutil.copyfile(
            ROOT / "artifacts/chinese-comparison/report.json",
            ROOT / "web/public/data/chinese-evaluation.json",
        )
