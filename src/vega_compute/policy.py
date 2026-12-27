"""Machine-local thread policy: calibrated values over safe defaults.

The calibration command (``python -m vega_compute.calibrate``) measures this
machine and writes a policy file; the kernels read it when no explicit thread
count is given. Without a file the safe defaults apply, so the library keeps
working out of the box. The file location is ``%USERPROFILE%\\.vega_compute\\
policy.json`` (or ``$HOME/.vega_compute/policy.json``), overridable with the
``VEGA_COMPUTE_POLICY`` environment variable.
"""

import json
import os
from pathlib import Path

DEFAULTS = {"stencil_2d": 16, "chain_1d": 6}
ENVIRONMENT_VARIABLE = "VEGA_COMPUTE_POLICY"


def path() -> Path:
    """Location of the policy file: the environment variable wins."""
    custom = os.environ.get(ENVIRONMENT_VARIABLE)
    if custom:
        return Path(custom)
    return Path.home() / ".vega_compute" / "policy.json"


def load(path_override: Path | str | None = None) -> dict[str, int]:
    """Merged policies: defaults first, calibrated values on top."""
    policies = dict(DEFAULTS)
    target = Path(path_override) if path_override else path()
    if not target.is_file():
        return policies
    try:
        document = json.loads(target.read_text(encoding="utf8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid policy JSON in {target}: {exc}") from exc
    if not isinstance(document, dict) or not isinstance(
        document.get("policies", {}), dict
    ):
        raise TypeError(
            f"Policy file {target} must contain an object with a 'policies' object"
        )
    for name, value in document.get("policies", {}).items():
        if type(value) is not int or value < 1:
            raise ValueError(
                f"Policy {name!r} must be a positive integer, got {value!r}"
            )
        policies[name] = value
    return policies


def threads_for(name: str, path_override: Path | str | None = None) -> int:
    """Thread count for a named policy, defaults included."""
    policies = load(path_override)
    if name not in policies:
        raise ValueError(f"Unknown policy {name!r}; known: {sorted(policies)}")
    return policies[name]
