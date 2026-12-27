"""Subprocess adapter for invoking the compiled image-similarity CLI."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def default_binary_path(repo_root: Path | None = None) -> Path:
    """Returns the resolved path to the release image-similarity binary."""
    root = (repo_root or Path(__file__).resolve().parent.parent).resolve()
    release_bin = root / "target" / "release" / "image-similarity"
    if release_bin.exists():
        return release_bin
    return root / "target" / "debug" / "image-similarity"


class ImageSimilarityClient:
    """Thin JSON-over-stdio wrapper around the compiled Rust binary."""

    def __init__(self, binary_path: str | Path | None = None, timeout_s: float = 120.0) -> None:
        self.binary_path = Path(binary_path).resolve() if binary_path else default_binary_path()
        self.timeout_s = timeout_s

    def _call(self, mode: str, payload: dict[str, Any]) -> dict[str, Any]:
        if mode not in {"index", "query", "bench"}:
            raise ValueError(f"Unsupported CLI mode: {mode}")
        if not self.binary_path.is_file():
            raise FileNotFoundError(f"Binary not found: {self.binary_path}")
        proc = subprocess.run(
            [str(self.binary_path), "--mode", mode],
            input=json.dumps(payload, allow_nan=False),
            text=True,
            capture_output=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"image-similarity {mode} failed: {detail}")
        return json.loads(proc.stdout)

    def index(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Builds an index from JSON items and returns metadata."""
        return self._call("index", payload)

    def query(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Builds an index and evaluates a batch of queries."""
        return self._call("query", payload)

    def bench(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Runs the built-in recall and throughput benchmark."""
        return self._call("bench", payload)
