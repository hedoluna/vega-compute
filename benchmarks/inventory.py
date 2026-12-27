"""Conta file Python tracciati che usano librerie di calcolo. Nessuna esecuzione dei progetti."""

import argparse
import re
import subprocess
from collections import Counter
from pathlib import Path


def inventory(root):
    pattern = r"^[[:space:]]*(from|import)[[:space:]]+(numpy|cv2|torch|docuvision|onnxruntime|scipy|numba|pandas)([.[:space:]]|$)"
    for repo in sorted(root.iterdir()):
        if not (repo / ".git").exists():
            continue
        result = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "grep",
                "-I",
                "-E",
                "-o",
                pattern,
                "--",
                "*.py",
                ":(exclude)**/tests/**",
                ":(exclude)**/site-packages/**",
            ],
            capture_output=True,
            check=False,
            encoding="utf8",
            errors="replace",
        )
        if result.returncode > 1:
            print(repo.name, "errore git", result.stderr)
            continue
        matches = set()
        for line in result.stdout.splitlines():
            match = re.match(r"(.+):\s*(?:from|import)\s+(\w+)", line)
            if match:
                matches.add(match.groups())
        if matches:
            print(repo.name, dict(sorted(Counter(m for _, m in matches).items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    inventory(parser.parse_args().root)
