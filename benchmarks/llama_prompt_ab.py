"""Prompt-reading speed of several llama.cpp builds, in alternating order.

Each build is a folder holding its own ``llama-bench``. Every round runs all the
builds, reversing the order each time, so drift does not favour one of them.
Example: ``--build original=A --build patched=B --model q4_0.gguf --output x.json``
"""

import argparse
import json
import statistics as st
import subprocess
from pathlib import Path


def named(text):
    name, _, folder = text.partition("=")
    if not folder:
        raise argparse.ArgumentTypeError("expected NAME=FOLDER")
    return name, Path(folder)


def read_prompt(folder, model, tokens, repetitions):
    """Tokens per second, one value per repetition."""
    command = [str(folder / "llama-bench"), "-m", str(model), "-p", str(tokens)]
    command += ["-n", "0", "-r", str(repetitions), "-ngl", "99", "-o", "json"]
    done = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode:
        raise SystemExit(done.stderr[-2000:])
    row = json.loads(done.stdout[done.stdout.index("[") :])[0]
    facts = ("build_number", "backends", "gpu_info", "n_threads", "n_ubatch")
    return row["samples_ts"], {key: row.get(key) for key in facts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=named, action="append", required=True)
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for model in args.model:
        samples = {name: [] for name, _ in args.build}
        facts = {}
        for turn in range(args.rounds):
            for name, folder in args.build[:: -1 if turn % 2 else 1]:
                values, facts[name] = read_prompt(
                    folder, model, args.tokens, args.repetitions
                )
                samples[name] += values
        for name, values in samples.items():
            print(
                f"{model.name} {name:10} median {st.median(values):6.1f} "
                f"({min(values):.1f}-{max(values):.1f}) tokens/s",
                flush=True,
            )
        results.append(
            {"model": model.name, "tokens_per_second": samples, "builds": facts}
        )
    report = {"prompt_tokens": args.tokens, "results": results}
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
