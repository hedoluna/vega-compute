"""Compare warm timings from two Vega Compute JSON reports, offline."""

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from . import analysis


def _text(value):
    return isinstance(value, str) and value.isprintable() and bool(value.strip())


def _known(value):
    return _text(value) and value.strip().lower() != "unknown"


def _count(value):
    return type(value) is int and value > 0


@dataclass(frozen=True)
class _Run:
    samples: list[int]
    protocol: str | None
    workload_id: str | None
    order: tuple[str, ...]
    period: int
    position: int


def _runs(report):
    if not isinstance(report, dict) or not isinstance(report.get("cases"), list):
        raise TypeError("Expected a report object with a cases array")
    seen = set()
    runs = {}
    for case in report["cases"]:
        if not isinstance(case, dict):
            raise TypeError("Expected a case object")
        key = case.get("workload"), case.get("shape"), case.get("steps")
        if not (_text(key[0]) and _text(key[1]) and _count(key[2])):
            raise ValueError("Expected workload, shape and a positive step count")
        if key in seen:
            raise ValueError("Found duplicate workload, shape and step count")
        seen.add(key)
        protocol = case.get("protocol_id")
        if "protocol_id" in case and not (
            isinstance(protocol, str) and re.fullmatch("[0-9a-f]{64}", protocol)
        ):
            raise ValueError("Invalid protocol_id")
        rotated = case.get("rotated", True)
        runners = case.get("runners")
        if type(rotated) is not bool or not isinstance(runners, dict) or not runners:
            raise ValueError("Expected non-empty runners and a boolean rotation flag")
        order = tuple(runners)
        count = None
        for i, (name, runner) in enumerate(runners.items()):
            if not _text(name) or not isinstance(runner, dict):
                raise ValueError("Expected a named runner object")
            samples = runner.get("samples_ns")
            if (
                not isinstance(samples, list)
                or not samples
                or not all(type(x) is int and 0 <= x < 2**63 for x in samples)
            ):
                raise ValueError(
                    "Expected samples_ns with non-negative integer timings"
                )
            if rotated and count is not None and count != len(samples):
                raise ValueError("Unequal sample counts in a rotation")
            count = len(samples)
            runs[*key, name] = _Run(
                samples,
                protocol,
                case.get("workload_id"),
                order,
                len(order) if rotated else 1,
                i if rotated else 0,
            )
    return runs


def _ac(power):
    if isinstance(power, dict) and type(power.get("ac_line")) is bool:
        return power["ac_line"]
    return None


def _environment(report):
    diagnosis = report.get("diagnosis", {})
    if not isinstance(diagnosis, dict):
        raise TypeError("Expected diagnosis to be an object")
    fields = (
        "cpu",
        "logical_cpus",
        "os",
        "python",
        "gpu",
        "driver",
        "vulkan_available",
        "jit_available",
        "thread_limit",
    )
    env = {key: diagnosis.get(key) for key in fields}
    env["mode"] = report.get("mode")
    env["ac_start"] = _ac(diagnosis.get("power"))
    env["ac_end"] = _ac(report.get("power_end"))
    env["policies"] = report.get("policies")
    issues = []
    if not (env["ac_start"] and env["ac_end"]):
        issues.append("AC power not confirmed at both endpoints")
    if not _count(env["logical_cpus"]) or not all(
        _known(env[k]) for k in ("cpu", "os", "python")
    ):
        issues.append("incomplete CPU, OS or Python identity")
    if env["mode"] not in ("quick", "full", "benchmark"):
        issues.append("unknown report mode")
    if env["mode"] != "benchmark" and not all(
        type(env[k]) is bool for k in ("vulkan_available", "jit_available")
    ):
        issues.append("missing backend availability")
    if env["vulkan_available"] and not (_known(env["gpu"]) and _known(env["driver"])):
        issues.append("incomplete GPU or driver identity")
    if env["jit_available"] and not _count(env["thread_limit"]):
        issues.append("missing thread limit")
    policies = env["policies"]
    if not isinstance(policies, dict) or not all(
        _text(k) and _count(v) for k, v in policies.items()
    ):
        issues.append("missing or invalid thread policies")
    packages = diagnosis.get("packages", {})
    if not isinstance(packages, dict):
        raise TypeError("Expected packages to be an object")
    for name, info in packages.items():
        if not _text(name) or not isinstance(info, dict):
            raise ValueError("Expected named package metadata")
        status, version = info.get("status"), info.get("version")
        env[f"packages.{name}"] = {"status": status, "version": version}
        if status not in ("available", "missing", "broken") or (
            status == "available" and not _known(version)
        ):
            issues.append("incomplete package metadata")
    numpy_package = env.get("packages.numpy")
    if (
        not isinstance(numpy_package, dict)
        or numpy_package.get("status") != "available"
    ):
        issues.append("missing NumPy identity")
    return env, issues


def _incompatible(old, new, compatible, benchmark):
    if not old or not new:
        return ["after only" if new else "before only"]
    reasons = []
    if not compatible:
        reasons.append("incompatible environment")
    if not old.protocol or not new.protocol:
        reasons.append("legacy case without protocol_id")
    elif (
        old.protocol != new.protocol
        or old.order != new.order
        or old.period != new.period
    ):
        reasons.append("different measurement protocols")
    if benchmark and (not _text(old.workload_id) or old.workload_id != new.workload_id):
        reasons.append("missing or different workload_id")
    return reasons


def _row(key, old, new, compatible, benchmark, threshold):
    workload, shape, steps, backend = key
    reasons = _incompatible(old, new, compatible, benchmark)
    if reasons:
        before = median(old.samples) if old else None
        after = median(new.samples) if new else None
    else:
        left = analysis.describe(old.samples, period=old.period, position=old.position)
        right = analysis.describe(new.samples, period=new.period, position=new.position)
        before, after = left["p50_ns"], right["p50_ns"]
        for label, stats in (("before", left), ("after", right)):
            if not stats["reliable"]:
                reasons.append(f"{label}: {', '.join(stats['flags'])}")
    change = 100 * (after - before) / before if before and after is not None else None
    row = {
        "workload": workload,
        "shape": shape,
        "steps": steps,
        "backend": backend,
        "before_ns": before,
        "after_ns": after,
        "change_pct": change,
        "ci95_pct": None,
        "status": "inconclusive",
        "reasons": reasons,
    }
    if reasons or change is None:
        return row
    low, high = row["ci95_pct"] = analysis.independent_change_ci(
        old.samples, new.samples
    )
    if threshold is None:
        row["status"] = "comparable"
    elif low >= threshold and change >= threshold:
        row["status"] = "regression"
    elif high < threshold and change < threshold:
        row["status"] = "pass"
    else:
        reasons.append("95% interval straddles the regression threshold")
    return row


def compare(
    before: dict, after: dict, *, fail_on_regression: float | None = None
) -> dict:
    """Align raw warm observations. Positive percentage changes mean slower.

    A gate passes only with complete comparable evidence below the threshold.
    Any confirmed regression takes precedence over other inconclusive rows.
    The Vega version can change: the software under test is not a control.
    """
    threshold = fail_on_regression
    if threshold is not None and not (
        type(threshold) in (float, int) and math.isfinite(threshold) and threshold > 0
    ):
        raise ValueError("The regression percentage must be finite and positive")
    old, new = _runs(before), _runs(after)
    left, left_issues = _environment(before)
    right, right_issues = _environment(after)
    changes = {
        key: {"before": left.get(key), "after": right.get(key)}
        for key in sorted(left.keys() | right.keys())
        if left.get(key) != right.get(key)
    }
    issues = [f"before: {msg}" for msg in left_issues]
    issues.extend(f"after: {msg}" for msg in right_issues)
    compatible = not changes and not issues
    benchmark = "benchmark" in (left["mode"], right["mode"])
    rows = [
        _row(key, old.get(key), new.get(key), compatible, benchmark, threshold)
        for key in sorted(old.keys() | new.keys())
    ]
    statuses = {row["status"] for row in rows}
    if "regression" in statuses:
        status = "regression"
    elif not rows or "inconclusive" in statuses:
        status = "inconclusive"
    else:
        status = "comparable" if threshold is None else "pass"
    return {
        "status": status,
        "threshold_pct": threshold,
        "versions": [before.get("version"), after.get("version")],
        "environment_changes": changes,
        "environment_issues": issues,
        "rows": rows,
    }


def format_diff(result: dict) -> str:
    """Show exploratory comparisons even when they cannot support a CI gate."""
    lines = ["Warm medians (ns), before -> after; positive changes mean slower."]
    old, new = result["versions"]
    if old != new:
        lines.append(f"Vega Compute: {old!r} -> {new!r}")
    for key, pair in result["environment_changes"].items():
        lines.append(f"{key}: {pair['before']!r} -> {pair['after']!r}")
    lines.extend(result["environment_issues"])
    for row in result["rows"]:
        delta = row["change_pct"]
        summary = (
            f"{row['workload']} {row['shape']} {row['steps']} step(s) {row['backend']}: "
            f"{row['before_ns'] if row['before_ns'] is not None else '-'} -> "
            f"{row['after_ns'] if row['after_ns'] is not None else '-'}"
        )
        if delta is not None:
            summary += f" ({delta:+.2f}%)"
        if row["ci95_pct"] is not None:
            low, high = row["ci95_pct"]
            summary += f" 95% CI [{low:+.2f}%, {high:+.2f}%]"
        lines.append("; ".join([summary, row["status"], *row["reasons"]]))
    if not result["rows"]:
        lines.append("No measurements to compare.")
    if result["threshold_pct"] is not None:
        lines.append(f"Regression threshold: {result['threshold_pct']:g}%")
    lines.append(f"Result: {result['status']}")
    return "\n".join(lines)


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Found duplicate JSON key")
        obj[key] = value
    return obj


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite number in report")
    return number


def _load(path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique,
        parse_constant=_finite,
        parse_float=_finite,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Exit 0 for inspection or a passing gate, 1 for a confirmed regression, "
            "2 for invalid input or an inconclusive gate. Use the same dedicated "
            "host on AC: matching diagnostics cannot prove host identity or isolation."
        ),
    )
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--json", action="store_true", help="Print a JSON comparison")
    parser.add_argument(
        "--fail-on-regression",
        type=float,
        metavar="PERCENT",
        help="Gate on a slowdown of at least PERCENT (independent 95%% bootstrap CI)",
    )
    args = parser.parse_args(argv)
    try:
        result = compare(
            _load(args.before),
            _load(args.after),
            fail_on_regression=args.fail_on_regression,
        )
    except (OSError, TypeError, ValueError, RecursionError) as exc:
        message = (exc.strerror or str(exc)) if isinstance(exc, OSError) else str(exc)
        if args.json:
            print(json.dumps({"status": "error", "error": message}))
            return 2
        parser.error(message)
    print(json.dumps(result, allow_nan=False) if args.json else format_diff(result))
    if args.fail_on_regression is None:
        return 0
    return {"pass": 0, "regression": 1, "inconclusive": 2}[result["status"]]
