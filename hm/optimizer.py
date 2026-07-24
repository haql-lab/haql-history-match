"""Parameter sweep optimizer for history matching."""
import random
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class ParamRange:
    name: str
    min_val: float
    max_val: float

    def sample(self) -> float:
        return random.uniform(self.min_val, self.max_val)


@dataclass
class Particle:
    position: Dict[str, float]
    velocity: Dict[str, float]
    best_position: Dict[str, float]
    best_score: float = float("inf")

    @property
    def value(self) -> Dict[str, float]:
        return self.position


@dataclass
class SearchResult:
    best_params: Dict[str, float]
    best_score: float
    history: List[Tuple[Dict[str, float], float]] = field(default_factory=list)
    evaluations: int = 0


class PSOSearch:
    """Particle swarm optimizer for history matching."""

    def __init__(self,
                 param_ranges: List[ParamRange],
                 swarm_size: int = 20,
                 inertia: float = 0.7,
                 c1: float = 1.5,
                 c2: float = 1.5):
        self.param_ranges = param_ranges
        self.swarm_size = swarm_size
        self.inertia = inertia
        self.c1 = c1
        self.c2 = c2

    def search(self,
               evaluate: Callable[[Dict[str, float]], float],
               iterations: int = 15,
               verbose: bool = True) -> SearchResult:
        n = len(self.param_ranges)
        pnames = [p.name for p in self.param_ranges]

        # Initialize swarm
        swarm = []
        for _ in range(self.swarm_size):
            pos = {p.name: p.sample() for p in self.param_ranges}
            vel = {p.name: random.uniform(-1, 1) * (p.max_val - p.min_val) * 0.1
                   for p in self.param_ranges}
            swarm.append(Particle(position=pos, velocity=vel, best_position=dict(pos)))

        gbest_pos = None
        gbest_score = float("inf")
        history = []

        for it in range(iterations):
            for p in swarm:
                score = evaluate(p.position)
                if score < p.best_score:
                    p.best_score = score
                    p.best_position = dict(p.position)
                if score < gbest_score:
                    gbest_score = score
                    gbest_pos = dict(p.position)

                history.append((dict(p.position), score))

            # Update velocities and positions
            for p in swarm:
                for name in pnames:
                    r1, r2 = random.random(), random.random()
                    vel_cognitive = self.c1 * r1 * (p.best_position[name] - p.position[name])
                    vel_social = self.c2 * r2 * (gbest_pos[name] - p.position[name])
                    p.velocity[name] = (
                        self.inertia * p.velocity[name] + vel_cognitive + vel_social
                    )
                    p.position[name] += p.velocity[name]
                    # Clamp
                    pr = next(r for r in self.param_ranges if r.name == name)
                    p.position[name] = max(pr.min_val, min(pr.max_val, p.position[name]))

            if verbose:
                print(f"  Gen {it + 1}/{iterations}  best = {gbest_score:.2f}  "
                      f"at {gbest_pos}")

        return SearchResult(
            best_params=gbest_pos,
            best_score=gbest_score,
            history=history,
            evaluations=len(history),
        )


def search_grid(
    param_ranges: List[ParamRange],
    evaluate: Callable[[Dict[str, float]], float],
    steps: int = 5,
    verbose: bool = True,
) -> SearchResult:
    """Exhaustive grid search over parameter ranges."""
    import itertools
    import numpy as np

    dims = []
    for pr in param_ranges:
        dims.append(np.linspace(pr.min_val, pr.max_val, steps))

    best_score = float("inf")
    best_params = {}
    history = []
    total = steps ** len(param_ranges)

    for idx, values in enumerate(itertools.product(*dims)):
        params = {pr.name: float(v) for pr, v in zip(param_ranges, values)}
        score = evaluate(params)
        history.append((dict(params), score))
        if score < best_score:
            best_score = score
            best_params = dict(params)
        if verbose and (idx + 1) % max(1, total // 10) == 0:
            print(f"  Grid {idx + 1}/{total}  best = {best_score:.2f}")

    return SearchResult(
        best_params=best_params,
        best_score=best_score,
        history=history,
        evaluations=len(history),
    )