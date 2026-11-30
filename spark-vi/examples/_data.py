"""Shared helpers for the examples' public datasets: a download cache.

Datasets are downloaded on first use into a cache directory and read from there
afterwards; nothing is committed to the repository. The directory is
`$SPARK_VI_DATA` if set, else `~/.cache/spark-vi`.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
from pathlib import Path


def cache_dir(*parts: str) -> Path:
    """The cache directory (created if needed), or a subdirectory of it."""
    root = Path(os.environ.get("SPARK_VI_DATA", Path.home() / ".cache" / "spark-vi"))
    d = root.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(url: str, dest: Path, *, timeout: float = 120.0) -> Path:
    """Download `url` to `dest` unless it is already there. Written through a temp
    file and renamed, so an interrupted download leaves no partial file."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "spark-vi-examples"})
    with urllib.request.urlopen(req, timeout=timeout) as r, tempfile.NamedTemporaryFile(
            dir=dest.parent, delete=False) as tmp:
        shutil.copyfileobj(r, tmp)
    os.replace(tmp.name, dest)
    return dest
