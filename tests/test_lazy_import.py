"""Importing ts2net is quick, and every advertised name resolves."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import ts2net


@pytest.mark.parametrize("name", ts2net.__all__)
def test_name_resolves(name):
    assert getattr(ts2net, name) is not None


def test_unknown_name():
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        _ = ts2net.nope


def test_heavy_packages_wait_until_used():
    code = (
        "import sys, ts2net;"
        "heavy = {'matplotlib', 'sklearn', 'statsmodels', 'plotly', 'polars'};"
        "print(sorted(heavy & set(sys.modules)));"
        "ts2net.stats.visibility_test;"
        "print(ts2net.ccm.__name__, callable(ts2net.ccm))"
    )
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True
    )
    assert out.stdout.split("\n")[:2] == ["[]", "ccm True"], out.stderr


def test_type_checkers_see_the_same_names():
    tree = ast.parse(Path(ts2net.__file__).read_text(encoding="utf-8"))
    block = next(
        node
        for node in tree.body
        if isinstance(node, ast.If) and getattr(node.test, "id", "") == "TYPE_CHECKING"
    )
    declared: dict[str, set[str]] = {}
    for node in block.body:
        names = {alias.name for alias in node.names}
        declared.setdefault(node.module, set()).update(names)
    assert declared == {m: set(names) for m, names in ts2net._EXPORTS.items()}


@pytest.mark.parametrize("option", ["executor", "device"])
@pytest.mark.parametrize("method", ["correlation", "dtw"])
def test_removed_options_are_not_ignored(option, method):
    import numpy as np

    from ts2net.multivariate import ts_dist

    panel = np.random.default_rng(0).random((4, 30))
    with pytest.raises(TypeError):
        ts_dist(panel, method=method, **{option: "gpu"})
