#!/usr/bin/env python3
"""Read-only ts2net calls used by the owner agent. Does not write files."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

METHODS = ("hvg", "nvg", "recurrence", "transition")
MAX_POINTS = 4096


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        item = value.item()
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def summary(arguments: dict) -> dict:
    method = str(arguments.get("method") or "").lower()
    if method not in METHODS:
        raise SystemExit(f"method must be one of {', '.join(METHODS)}")
    raw = arguments.get("values")
    if not isinstance(raw, list) or len(raw) < 3:
        raise SystemExit("values must be a list of at least 3 numbers")
    if len(raw) > MAX_POINTS:
        raise SystemExit(f"values is limited to {MAX_POINTS} points")
    try:
        series = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"values must be numeric: {exc}") from exc
    if not np.isfinite(series).all():
        raise SystemExit("values must be finite numbers")
    from ts2net import build_network

    graph = build_network(series, method)
    stats = graph.stats()
    return jsonable(
        {
            "method": method,
            "n_nodes": int(graph.n_nodes),
            "n_edges": int(graph.n_edges),
            "stats": stats,
        }
    )


def run(arguments: dict) -> dict:
    path = arguments.get("path")
    if not isinstance(path, str) or not path:
        raise SystemExit("path is required")
    binary = REPO / ".venv" / "bin" / "ts2net"
    if not binary.is_file():
        raise SystemExit("dependency unavailable: ts2net")
    command = [str(binary), "run", path]
    validate_only = bool(arguments.get("validate_only"))
    if validate_only:
        command.append("--validate-only")
    completed = subprocess.run(
        command, cwd=REPO, check=False, capture_output=True, text=True
    )
    if completed.returncode != 0:
        detail = (
            completed.stderr or completed.stdout or f"exit {completed.returncode}"
        ).strip()
        raise SystemExit(detail)
    if validate_only:
        scripts = REPO / "scripts"
        if str(scripts) not in sys.path:
            sys.path.insert(0, str(scripts))
        from run_from_config import load_config

        cfg = load_config(path)
        enabled = [
            name
            for name, spec in cfg["graphs"].items()
            if isinstance(spec, dict) and spec.get("enabled")
        ]
        windows = cfg.get("windows") or {}
        return {
            "valid": True,
            "dataset": (cfg.get("dataset") or {}).get("name"),
            "graphs": enabled,
            "windows": {
                "enabled": bool(windows.get("enabled")),
                "size": windows.get("size"),
                "step": windows.get("step"),
            },
            "output": (cfg.get("output") or {}).get("path"),
        }
    return {"ran": True, "config": path}


def validate_config(arguments: dict) -> dict:
    path = arguments.get("path")
    if not isinstance(path, str) or not path:
        raise SystemExit("path is required")
    from ts2net.config import PipelineConfig

    config = PipelineConfig.from_yaml(path)
    enabled = [
        name
        for name in ("hvg", "nvg", "recurrence", "transition")
        if getattr(config.graphs, name).enabled
    ]
    return {
        "dataset": config.dataset.name,
        "graphs": enabled,
        "windows": {
            "enabled": bool(config.windows.enabled),
            "size": config.windows.size,
            "step": config.windows.step,
        },
        "output": config.output.path,
    }


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: tools.py summary|validate-config [json]", file=sys.stderr)
        return 2
    arguments = json.loads(argv[2]) if len(argv) > 2 else {}
    if argv[1] == "summary":
        payload = summary(arguments)
    elif argv[1] == "validate-config":
        payload = validate_config(arguments)
    elif argv[1] == "run":
        payload = run(arguments)
    else:
        print(f"unknown tool {argv[1]}", file=sys.stderr)
        return 2
    json.dump(payload, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv))
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            raise SystemExit(1) from exc
        raise
