"""Every Python block in the user documentation runs."""

import re
import textwrap
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    "README.md",
    "docs/QUICK_REFERENCE.md",
    "docs/comparisons.md",
    "docs/index.rst",
    "docs/usage.rst",
    "docs/builders.rst",
    "docs/windows.rst",
    "docs/testing.rst",
    "docs/multivariate.rst",
    "docs/learning.rst",
    "docs/visualization.rst",
    "docs/scale.rst",
    "docs/workflows.rst",
    "docs/equations.rst",
    "docs/energy.rst",
    "docs/adoption.rst",
    *(str(p.relative_to(ROOT)) for p in sorted((ROOT / "docs/methods").glob("*.rst"))),
]


def blocks(page: str) -> list[tuple[int, str]]:
    text = (ROOT / page).read_text(encoding="utf-8")
    pattern = (
        r"^```python\n((?s:.*?))^```"
        if page.endswith(".md")
        else r"^\.\. code-block:: python\n((?:[ \t]*\n|[ \t]+.*\n?)+)"
    )
    return [
        (text[: m.start()].count("\n") + 1, textwrap.dedent(m[1]))
        for m in re.finditer(pattern, text, re.M)
    ]


@pytest.mark.parametrize("page", PAGES)
def test_blocks_run_in_order(page, monkeypatch, tmp_path):
    """Blocks of a page share names, as a reader would type them one after another."""
    pytest.importorskip("statsmodels")
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=600))
    names = {
        "np": np,
        "pd": pd,
        "x": x,
        "y": np.roll(x, 2) + rng.normal(size=600),
        "panel": rng.normal(size=(4, 600)),
        # Stands in for the ERCOT file, which the pages read from the web
        "load": pd.DataFrame(
            {"values": x.round(1), "date": pd.date_range("2025", periods=600, freq="h")}
        ),
    }
    if page == "docs/QUICK_REFERENCE.md":
        names["X_panel"] = rng.normal(size=(20, 200))
        names["labels"] = np.arange(20) % 2
    for line, code in blocks(page):
        if "http" in code:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exec(compile(code, f"{page}:{line}", "exec"), names)
        except Exception as err:
            pytest.fail(f"{page}:{line} {type(err).__name__}: {err}")
