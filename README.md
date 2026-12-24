# haql-history-match

Automatic **history matching assistant** for haql-rs reservoir models.
Given observed production data (target pressures / gas saturation), it
searches parameter ranges — porosity, permeability, initial pressure — using
**Particle Swarm Optimization (PSO)** or exhaustive **grid search**, running
the haql-rs PINN engine repeatedly, and writes a ranked fit table to CSV.

## How it works

1. Every candidate (`φ`, k, ...) is passed to the [haql-rs](../haql) engine for a
   short simulation (configurable epochs + interior collocation points)
2. The resulting injector pressure, producer pressure, and producer gas
   saturation are compared against the targets (weighted misfit)
3. PSO (or grid) iterates until the misfit stops improving
4. Results (best-first, one row per evaluation) are written to CSV

## Usage

From a YAML config:

```bash
python3 run.py --config config.yaml
```

Or entirely from flags:

```bash
python3 run.py --target targets.csv --porosity 0.10-0.35 --perm 50-500 --epochs 30
python3 run.py --grid --porosity 0.15-0.30 --perm 100-400 --steps 6
```

Key flags:

| Flag | Meaning |
|------|---------|
| `--target` | target data CSV (`key,value`) |
| `--porosity` / `--perm` / `--p-init` | `min-max` search ranges |
| `--epochs` / `--interior` | PINN budget per evaluation |
| `--iterations` / `--swarm` | PSO budget |
| `--grid --steps N` | brute-force grid instead of PSO |
| `-o` | output CSV (default `hm_results.csv`) |

### config.yaml

```yaml
target:
  p_inj_psi: 4500.0
  p_prod_psi: 3600.0
  sg_prod: 7.0
param_ranges:
  - {name: porosity,     min: 0.15, max: 0.35}
  - {name: permeability, min: 50,   max: 500}
optimizer: pso
```

## Requirements

- Python 3 (stdlib + `PyYAML`)
- A build of the **haql-rs** engine binary (see [haql](../haql)) — the
  `hm` package shells out to it (`FastAPI` listed in `requirements.txt` is for
  optional serving, not needed for CLI runs)

## Layout

- `run.py` — CLI entry point
- `hm/` — `engine.py` (haql-rs wrapper), `optimizer.py` (PSO + grid),
  `misfit.py` (weighted objective), `io.py` (config/results)
- `config.yaml` — example configuration

## License

MIT. See [LICENSE](LICENSE).
