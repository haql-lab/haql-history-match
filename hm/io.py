"""Config and target data I/O for history matching."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import yaml
import csv


@dataclass
class HistoryMatchConfig:
    target: Dict[str, float] = field(default_factory=lambda: {
        "p_inj_psi": 4801.0,
        "p_prod_psi": 3840.0,
        "sg_prod": 8.6,
    })
    param_ranges: List[dict] = field(default_factory=lambda: [
        {"name": "porosity", "min": 0.10, "max": 0.35},
        {"name": "permeability", "min": 50, "max": 500},
    ])
    optimizer: str = "pso"
    swarm_size: int = 12
    iterations: int = 10
    epochs_per_eval: int = 30
    interior_per_eval: int = 150
    weights: Dict[str, float] = field(default_factory=lambda: {
        "p_inj": 1.0, "p_prod": 1.0, "sg": 0.5,
    })

    @classmethod
    def from_yaml(cls, path: str) -> "HistoryMatchConfig":
        with open(path) as f:
            raw = yaml.safe_load(f)
        c = cls()
        if "target" in raw:
            c.target.update(raw["target"])
        if "param_ranges" in raw:
            c.param_ranges = raw["param_ranges"]
        if "optimizer" in raw:
            c.optimizer = raw["optimizer"]
        if "swarm_size" in raw:
            c.swarm_size = raw["swarm_size"]
        if "iterations" in raw:
            c.iterations = raw["iterations"]
        if "epochs_per_eval" in raw:
            c.epochs_per_eval = raw["epochs_per_eval"]
        if "interior_per_eval" in raw:
            c.interior_per_eval = raw["interior_per_eval"]
        if "weights" in raw:
            c.weights.update(raw["weights"])
        return c


def load_target(path: str) -> Dict[str, float]:
    """Load target well data from CSV."""
    data = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row.get("key", "").strip()
            val = float(row.get("value", 0))
            data[key] = val
    return data


def write_results(result, path: str):
    """Write history matching results to CSV."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["param", "value"])
        for k, v in result.best_params.items():
            w.writerow([k, v])
        w.writerow([])
        w.writerow(["best_score", result.best_score])
        w.writerow(["evaluations", result.evaluations])