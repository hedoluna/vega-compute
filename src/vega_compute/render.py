"""Offline presentations of a Vega Compute machine report."""

import re
from collections import defaultdict
from html import escape
from textwrap import indent

_TITLE = "Vega Compute machine report"
_COLUMNS = ("Backend", "Median (ms)", "Spread", "Reps", "First (ms)")
_GUIDE = (
    "Compare CPU and GPU backends within the same table. Median is the typical "
    "time across timed runs after warmup (Reps). Lower is faster. Spread is the "
    "median absolute deviation as a percentage of the median. First is the "
    "observation before warmup, not a process cold start. A dash (—) means "
    "it was not recorded."
)


def _summary(data):
    return f"{data['mode']} run · v{data['version']} · {data['generated']}"


def _count(n, unit):
    return f"{n} {unit}" if n == 1 else f"{n} {unit}s"


def _policy(policies):
    if not policies:
        return "No thread policy available."
    return (
        f"1D chain: {_count(policies['chain_1d'], 'thread')} · "
        f"2D stencil: {_count(policies['stencil_2d'], 'thread')}"
    )


def _tables(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["workload"], row["shape"], row["steps"]].append(row)
    for (workload, shape, steps), group in groups.items():
        yield f"{workload} · {shape} · {_count(steps, 'step')}", group


def _cells(row):
    first = row["first_ms"]
    return (
        f"{row['median_ms']:.4g}",
        f"{row['spread_pct']:.3g}%",
        str(row["reps"]),
        "—" if first is None else f"{first:.4g}",
    )


def _evidence(row):
    stats = row.get("stats")
    if not stats:
        return ""
    low, high = stats["ci95_ns"]
    flags = ", ".join(stats["flags"])
    state = f"inconclusive ({flags})" if flags else "stable"
    text = (
        f"{row['backend']}: {state}. Median 95% CI {low / 1e6:.4g}–{high / 1e6:.4g} ms; "
        f"P90/P95 {stats['p90_ns'] / 1e6:.4g}/{stats['p95_ns'] / 1e6:.4g} ms"
    )
    for label, key in (("drift", "drift_pct"), ("position spread", "order_effect_pct")):
        if stats[key] is not None:
            text += f"; {label} {stats[key]:.2f}%"
    pair = row.get("paired")
    if pair and pair["ci95"] is not None:
        lo, hi = pair["ci95"]
        verdict = "confirmed" if pair["confirmed"] else "not confirmed"
        text += (
            f"; vs {row['reference']}: {pair['wins']}/{row['reps']} wins, "
            f"{pair['speedup']:.3g}x (95% CI {lo:.3g}–{hi:.3g}), advantage {verdict}"
        )
    return text


def _inline(text):
    """Keep machine-provided labels on one line and out of Markdown syntax."""
    line = escape(" ".join(text.splitlines()), quote=False)
    return re.sub(r"([\\|`*_~\[\]])", r"\\\1", line)


def markdown(data: dict) -> str:
    """Return a Markdown report with one comparison table per workload case."""
    lines = [f"# {_TITLE}", "", _inline(_summary(data))]

    def bullets(title, items):
        if items:
            lines.extend(["", f"## {title}", ""])
            lines.extend(f"- {_inline(item)}" for item in items)

    bullets("Recommendations", data["recommendations"])
    lines.extend(["", "## CPU threads", "", _policy(data["policies"])])
    lines.extend(
        ["", "## Measurements", "", _GUIDE if data["rows"] else "No measurements."]
    )
    for title, rows in _tables(data["rows"]):
        lines.extend(["", f"### {_inline(title)}", ""])
        lines.append("| " + " | ".join(_COLUMNS) + " |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for row in rows:
            cells = (_inline(row["backend"]), *_cells(row))
            lines.append("| " + " | ".join(cells) + " |")
        if rows[0].get("stats"):
            lines.append("")
            lines.extend(f"- {_inline(_evidence(row))}" for row in rows)
    bullets("Notes", data["notes"])
    lines.extend(["", "## Diagnostics", "", indent(data["diagnosis_text"], "    ")])
    return "\n".join(lines) + "\n"


_STYLE = """
body { margin: auto; max-width: 56rem; padding: 2rem 5%; color: #17283b;
       font: 1rem/1.55 system-ui, sans-serif; overflow-wrap: anywhere }
h1, h2, caption { line-height: 1.25; text-wrap: balance }
h1 { margin: 0; font-size: 2rem }
header { border-top: .35rem solid #087066; padding-top: 1rem; color: #104c50 }
h2 { margin: 2rem 0 .5rem; font-size: 1.3rem }
p, ul { margin: .5rem 0 }
ul { padding-left: 1.4rem }
li::marker { color: #087066 }
div { overflow-x: auto; margin: 1.5rem 0; break-inside: avoid }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums }
caption { font-size: 1.1rem; font-weight: bold; text-align: left; padding-bottom: .6rem }
th, td { padding: .5rem .75rem; border-bottom: 1px solid #d6e0e6; text-align: right }
th:first-child { text-align: left }
thead { background: #104c50; color: white; white-space: nowrap }
tr:nth-child(even), pre { background: #f0f5f7 }
pre { padding: 1rem; white-space: pre-wrap }
@media (max-width: 36rem) {
    table { font-size: .8rem; table-layout: fixed }
    th, td { padding: .5rem .18rem }
    thead { white-space: normal; overflow-wrap: normal }
    th:first-child { width: 29% }
    th:nth-child(4) { width: 10% }
}
@media print { body { padding: 0 } thead { color: black; background: white } }
"""


def html(data: dict) -> str:
    """Return a self-contained HTML document, without scripts or remote assets."""
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_TITLE}</title><style>{_STYLE}</style></head><body><main>",
        f"<header><h1>{_TITLE}</h1><p>{escape(_summary(data))}</p></header>",
    ]

    def bullets(title, items):
        if items:
            parts.append(f"<h2>{title}</h2><ul>")
            parts.extend(f"<li>{escape(item)}</li>" for item in items)
            parts.append("</ul>")

    bullets("Recommendations", data["recommendations"])
    parts.append(f"<h2>CPU threads</h2><p>{escape(_policy(data['policies']))}</p>")
    parts.append("<h2>Measurements</h2>")
    parts.append(f"<p>{_GUIDE}</p>" if data["rows"] else "<p>No measurements.</p>")
    for title, rows in _tables(data["rows"]):
        parts.append(f'<div tabindex="0"><table><caption>{escape(title)}</caption>')
        parts.append("<thead><tr>")
        parts.extend(f'<th scope="col">{column}</th>' for column in _COLUMNS)
        parts.append("</tr></thead><tbody>")
        for row in rows:
            parts.append(f'<tr><th scope="row">{escape(row["backend"])}</th>')
            parts.extend(f"<td>{escape(value)}</td>" for value in _cells(row))
            parts.append("</tr>")
        parts.append("</tbody></table>")
        if rows[0].get("stats"):
            parts.append(
                "<details><summary>Uncertainty and paired comparisons</summary><ul>"
            )
            parts.extend(f"<li>{escape(_evidence(row))}</li>" for row in rows)
            parts.append("</ul></details>")
        parts.append("</div>")
    bullets("Notes", data["notes"])
    parts.append(f"<h2>Diagnostics</h2><pre>{escape(data['diagnosis_text'])}</pre>")
    parts.append("</main></body></html>")
    return "\n".join(parts) + "\n"
