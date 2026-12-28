"""Readable machine reports, including partial runs and untrusted labels."""

import pytest

from vega_compute import render


@pytest.fixture
def report():
    row = {
        "workload": "Stencil",
        "shape": "512x512",
        "steps": 4,
        "backend": "NumPy",
        "median_ms": 1.234,
        "spread_pct": 2.5,
        "reps": 7,
        "first_ms": None,
    }
    return {
        "mode": "full",
        "generated": "2026-12-28T07:00:00Z",
        "version": "1.2.3",
        "diagnosis_text": "CPU: ready\n  Vulkan: ready",
        "policies": {"chain_1d": 6, "stencil_2d": 12},
        "rows": [
            row,
            dict(row, backend="Single pass", steps=1),
            dict(row, backend="Large grid", shape="2048x2048"),
            dict(row, backend="Other kernel", workload="Slope"),
            dict(row, backend="Vulkan", first_ms=49.25, median_ms=0.00042),
        ],
        "recommendations": ["Keep the CPU baseline."],
        "notes": ["Optional comparison skipped."],
        "internal": "not for display",
    }


@pytest.mark.parametrize("format_report", [render.markdown, render.html])
def test_group_by_workload_shape_and_steps(report, format_report):
    text = format_report(report)
    assert text.count("512x512") == 3
    assert text.count("Stencil") == 3
    assert text.index("NumPy") < text.index("Vulkan") < text.index("Single pass")
    assert "1 step" in text and "4 steps" in text
    assert "2048x2048" in text and "Slope" in text
    for detail in ("1.234", "2.5%", "49.25", "0.00042", "—"):
        assert detail in text
    assert "median absolute deviation" in text
    assert "before warmup" in text and "not a process cold start" in text
    assert "6 threads" in text and "12 threads" in text
    assert "full" in text.lower() and report["generated"] in text
    assert report["version"] in text
    assert report["recommendations"][0] in text and report["notes"][0] in text
    assert "not for display" not in text


@pytest.mark.parametrize("format_report", [render.markdown, render.html])
def test_partial_report_keeps_diagnostics_without_empty_tables(report, format_report):
    report.update(mode="quick", rows=[], policies={}, recommendations=[])
    text = format_report(report)
    assert "quick" in text.lower()
    assert "No measurements" in text and "No thread policy" in text
    assert "CPU: ready" in text and "Optional comparison skipped." in text
    assert "Median (ms)" not in text and "Recommendations" not in text


def test_html_is_self_contained_and_treats_report_strings_as_text(report):
    attack = '</pre><script>alert("unsafe")</script>'
    report["diagnosis_text"] += "\n" + attack
    report["rows"][0].update(backend=attack, workload=attack, shape=attack)
    report.update(version=attack, recommendations=[attack], notes=[attack])
    page = render.html(report)
    assert "<script" not in page and "<link" not in page
    assert "<pre>CPU: ready\n  Vulkan: ready\n&lt;/pre&gt;" in page
    assert page.count("&lt;script&gt;") == 7
    assert page.count("<caption>") == 5
    assert '<th scope="row">Vulkan' in page
    assert '<th scope="col">Median (ms)' in page


def test_markdown_preserves_literal_diagnostics_and_table_boundaries(report):
    report["diagnosis_text"] = "CPU\n```\n  detail"
    report["rows"][0]["backend"] = "GPU | A\n<B>"
    report["notes"] = ["<img src=x> [link](https://example.org)"]
    text = render.markdown(report)
    assert "    CPU\n    ```\n      detail" in text
    assert r"GPU \| A &lt;B&gt;" in text
    assert "<img" not in text and "[link](" not in text
