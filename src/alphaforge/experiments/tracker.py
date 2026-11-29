"""One JSON file per experiment, with enough in it to know what produced the numbers."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

RESULTS = Path("results")


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _plain(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(f"{float(v):.6g}")
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


class Run:
    def __init__(self, config: Path | None, name: str | None = None, results: Path | None = None):
        self.path = Path(config) if config else None
        self.config = tomllib.loads(self.path.read_text()) if self.path else {}
        self.name = name or (self.path.stem if self.path else "run")
        self.results = results or RESULTS
        self.metrics: dict[str, Any] = {}
        self.data: dict[str, str] = {}
        self.started = time.time()

    def use_day(self, day: str, root: Path = Path("data")) -> None:
        m = json.loads((root / "events" / day / "manifest.json").read_text())
        self.data[f"itch/{m['date']}"] = m["source"]["sha256"]
        for f, v in m["outputs"].items():
            self.data[f"events/{day}/{f}"] = v["sha256"]

    def log(self, **metrics: Any) -> None:
        self.metrics.update(metrics)

    def save(self) -> Path:
        src = hashlib.sha256()
        for f in sorted(Path(__file__).parents[1].rglob("*.py")):
            src.update(f.read_bytes())
        out = {
            "name": self.name,
            "config": self.config,
            "config_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()
            if self.path
            else None,
            "data_sha256": self.data,
            "source_sha256": src.hexdigest(),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "--", "src", "cpp", "configs")),
            "seconds": round(time.time() - self.started, 1),
            "platform": f"{platform.system()}-{platform.machine()}",
            "python": platform.python_version(),
            "packages": {
                k: metadata.version(k) for k in ("numpy", "scipy", "scikit-learn", "torch", "cvxpy")
            },
            "metrics": self.metrics,
        }
        self.results.mkdir(parents=True, exist_ok=True)
        path = self.results / f"{self.name}.json"
        path.write_text(json.dumps(_plain(out), indent=1) + "\n")
        return path


def load(name: str, results: Path | None = None) -> dict[str, Any]:
    return json.loads(((results or RESULTS) / f"{name}.json").read_text())
