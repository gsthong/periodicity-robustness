# Contributing to `periodicity-robustness`

We welcome contributions from astrophysicists, time-domain survey engineers, and machine-learning researchers!

## Development Setup

```bash
git clone https://github.com/gsthong/periodicity-robustness.git
cd periodicity-robustness
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

## Running Tests & Benchmarks

```bash
# Run unit & physics verification tests
python -m unittest discover -s tests -v

# Run canonical baseline config
python run_experiment.py configs/baseline.yaml

# Run full 11-experiment suite
python run_experiment.py --all
```

## Building the 3D Observatory & Research Blog

```bash
cd web
npm install
npm run dev
```

## Pull Request Guidelines

1. Keep deterministic seeding via `periodicity_bench.seeding.make_rng` (never use bare `seed + i` sums).
2. Add unit tests under `tests/` for any new cadence model, metric, or physics solver.
3. Ensure `python -m unittest discover -s tests -v` and `cd web && npm run build` pass cleanly before opening a PR.
