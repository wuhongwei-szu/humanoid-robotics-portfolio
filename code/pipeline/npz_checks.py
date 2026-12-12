"""Shared input checks and JSON output for the two offline G1 validators."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def array(data, name, shape, *, flag=False):
    """Require numeric data on a nonempty grid. None denotes a variable axis."""
    if name not in data.files:
        raise ValueError(f"missing array {name}")
    a = data[name]
    if (
        not isinstance(a, np.ndarray)
        or a.ndim != len(shape)
        or not a.size
        or any(dim is not None and size != dim for dim, size in zip(shape, a.shape))
    ):
        raise ValueError(f"{name} must be nonempty with shape {shape}")
    if flag:
        if a.dtype.kind not in "biuf" or not ((a == 0) | (a == 1)).all():
            raise ValueError(f"{name} must contain only 0 or 1")
    elif a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return a


def check_file(path: Path, inspect, out: Path | None = None) -> int:
    """Read an archive once and return the same JSON and exit status on both CLIs."""
    if out and out.exists() and path.exists() and path.samefile(out):
        print(json.dumps({"pass": False, "error": "output would overwrite the input archive"}))
        return 1
    try:
        archive = np.load(path, allow_pickle=False)
        if isinstance(archive, np.ndarray):
            raise TypeError("expected an NPZ archive")
        with archive as data, np.errstate(over="raise", invalid="raise"):
            if len(data.files) != len(set(data.files)):
                raise ValueError("duplicate names in NPZ archive")
            report = inspect(data)
            text = json.dumps(report, indent=2, allow_nan=False)
    except (
        BadZipFile,
        EOFError,
        OSError,
        FloatingPointError,
        TypeError,
        ValueError,
        zlib.error,
    ) as exc:
        report = {"pass": False, "error": str(exc)}
        text = json.dumps(report, indent=2)
    if out:
        try:
            out.write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(json.dumps({"pass": False, "error": str(exc)}))
            return 1
    print(text)
    return 0 if report["pass"] else 1
