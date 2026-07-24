#!/usr/bin/env python3
"""haql History Matching Assistant — CLI entry point."""
import argparse
import sys
import time
from pathlib import Path

from hm.engine import HaqlEngine
from hm.misfit import compute_misfit
from hm.optimizer import PSOSearch, search_grid, ParamRange
from hm.io import HistoryMatchConfig, load_target, write_results


def main():
    parser = argparse.ArgumentParser(
        description="haql History Matching Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --config config.yaml
  %(prog)s --target targets.csv --porosity 0.10-0.35 --perm 50-500
  %(prog)s --grid --porosity 0.15-0.30 --perm 100-400 --steps 6
        """,
    )
    parser.add_argument("--config", "-c", help="YAML config file")
    parser.add_argument("--target", "-t", help="Target data CSV (key,value)")
    parser.add_argument("--porosity", help="Porosity range (min-max)")
    parser.add_argument("--perm", "--permeability", help="Permeability range (min-max)")
    parser.add_argument("--p-init", help="Initial pressure range (min-max)")
    parser.add_argument("--epochs", type=int, default=30, help="Epochs per evaluation")
    parser.add_argument("--interior", type=int, default=150, help="Interior points per eval")
    parser.add_argument("--iterations", type=int, default=10, help="PSO iterations")
    parser.add_argument("--swarm", type=int, default=12, help="PSO swarm size")
    parser.add_argument("--grid", action="store_true", help="Use grid search (not PSO)")
    parser.add_argument("--steps", type=int, default=5, help="Grid steps per dimension")
    parser.add_argument("--output", "-o", default="hm_results.csv", help="Output CSV path")
    args = parser.parse_args()

    # Load config
    if args.config:
        cfg = HistoryMatchConfig.from_yaml(args.config)
    else:
        cfg = HistoryMatchConfig()

    # Override from CLI
    if args.target:
        cfg.target.update(load_target(args.target))
    if args.epochs:
        cfg.epochs_per_eval = args.epochs
    if args.interior:
        cfg.interior_per_eval = args.interior
    if args.iterations:
        cfg.iterations = args.iterations
    if args.swarm:
        cfg.swarm_size = args.swarm

    # Build param ranges from CLI or config
    param_ranges = []
    seen_names = set()
    for pr in cfg.param_ranges:
        param_ranges.append(ParamRange(name=pr["name"], min_val=pr["min"], max_val=pr["max"]))
        seen_names.add(pr["name"])

    # CLI overrides for ranges
    cli_ranges = {
        "porosity": args.porosity,
        "permeability": args.perm,
        "p_init": args.p_init,
    }
    for name, val in cli_ranges.items():
        if val:
            parts = val.split("-")
            if len(parts) == 2:
                pr = ParamRange(name=name, min_val=float(parts[0]), max_val=float(parts[1]))
                if name in seen_names:
                    param_ranges = [pr if p.name == name else p for p in param_ranges]
                else:
                    param_ranges.append(pr)
                seen_names.add(name)

    engine = HaqlEngine()

    def evaluate(params: dict) -> float:
        kwargs = {}
        if "porosity" in params:
            kwargs["porosity"] = params["porosity"]
        if "permeability" in params:
            kwargs["permeability"] = params["permeability"]
        if "p_init" in params:
            kwargs["p_init"] = params["p_init"]

        # Pass observed targets as IDW constraints
        if "p_inj_psi" in cfg.target:
            kwargs["target_inj_psi"] = cfg.target["p_inj_psi"]
        if "p_prod_psi" in cfg.target:
            kwargs["target_prod_psi"] = cfg.target["p_prod_psi"]
        if "sg_prod" in cfg.target:
            kwargs["target_sg"] = cfg.target["sg_prod"]

        result = engine.run(
            epochs=cfg.epochs_per_eval,
            interior=cfg.interior_per_eval,
            **kwargs,
        )
        # Use PINN total loss as misfit (lower = better physics closure)
        return result.get("total_loss", 99999.0)

    print(f"\n{'=' * 56}")
    print(f"  haql History Matching Assistant")
    print(f"{'=' * 56}")
    print(f"  Target:    P_inj = {cfg.target.get('p_inj_psi', 0):.0f} psi, "
          f"P_prod = {cfg.target.get('p_prod_psi', 0):.0f} psi, "
          f"Sg = {cfg.target.get('sg_prod', 0):.1f}%")
    print(f"  Params:    {', '.join(f'{p.name} [{p.min_val}-{p.max_val}]' for p in param_ranges)}")
    print(f"  Epochs:    {cfg.epochs_per_eval}")
    print(f"  Interior:  {cfg.interior_per_eval}")
    print(f"  Optimizer: {'Grid' if args.grid else 'PSO'}")
    print(f"{'=' * 56}\n")

    t0 = time.time()

    if args.grid:
        opt = search_grid(
            param_ranges, evaluate,
            steps=args.steps, verbose=True,
        )
    else:
        pso = PSOSearch(
            param_ranges, swarm_size=cfg.swarm_size,
            inertia=0.7, c1=1.5, c2=1.5,
        )
        opt = pso.search(evaluate, iterations=cfg.iterations, verbose=True)

    elapsed = time.time() - t0

    print(f"\n{'=' * 56}")
    print(f"  Results")
    print(f"{'=' * 56}")
    print(f"  Best misfit: {opt.best_score:.2f}")
    for k, v in opt.best_params.items():
        print(f"  {k}: {v:.4f}")
    print(f"  Evaluations: {opt.evaluations}")
    print(f"  Time:        {elapsed:.1f}s ({elapsed / max(1, opt.evaluations):.1f}s per eval)")
    print(f"{'=' * 56}\n")

    write_results(opt, args.output)
    print(f"  Results written to {args.output}")


if __name__ == "__main__":
    main()