from __future__ import annotations

import importlib
import os
from pathlib import Path

from alphaforge.experiments.tracker import Run

KINDS = {
    "cont_ofi": "replication:cont_ofi",
    "queue_imbalance": "replication:queue_imbalance",
    "baselines": "baselines:baselines",
    "volatility": "baselines:volatility",
    "deep": "deep:deep",
    "fi2010": "deep:fi2010_experiment",
    "latency": "latency:latency",
    "ablation": "latency:ablation",
    "policies": "policies:policies",
    "controls": "controls:controls",
    "holdout": "controls:holdout",
    "market_making": "mm:market_making",
    "portfolio": "portfolio:portfolio_experiment",
}


def run_config(path: str | Path) -> Path:
    # Order-dependent float sums make multithreaded results drift in the last digits.
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    run = Run(Path(path))
    module, fn = KINDS[run.config["kind"]].split(":")
    getattr(importlib.import_module(f"alphaforge.experiments.{module}"), fn)(run)
    out = run.save()
    print(f"{out} ({run.metrics.get('headline', '')})")
    return out
