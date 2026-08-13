# VolatilityRegimes

A three-stage empirical asset-pricing research pipeline: a point-in-time-correct
macro/market data layer, a latent uncertainty-factor and volatility-regime model
built on top of it, and a stochastic-discount-factor (pricing-kernel) stage that
tests candidate SDFs against the Hansen-Jagannathan bound.

```
Stage C (pipeline/)  -->  Stage A (stage_a/)  -->  Stage B (stage_b/)
data ingestion             uncertainty z(t)          pricing kernel / SDF
+ panel construction        + regime s(t)             + HJ bound test
```

**Nothing downstream re-derives an upstream stage's work.** Each stage consumes
only the frozen, hash-verified artifacts the stage before it produced. See
[`Orchestration_README.md`](Orchestration_README.md) for the full hand-off
contract, run order, and the caveats every stage's results are subject to
(point-in-time integrity, no full-sample standardization, regime-conditional
skill decay, and more).

## Stage C — data pipeline (`pipeline/`)

Fetches, caches, aligns, validates, and writes point-in-time-correct daily and
monthly panels from a declarative series registry — 37 series across FRED
(keyless), Yahoo Finance, the Ken French Data Library, and Robert Shiller's
dataset, plus derived series computed from those. No pandas full-sample
statistics ever touch a panel; standardization happens at train time, in
Stages A and B, via a single shared point-in-time z-scoring utility.

See [`README_pipeline.md`](README_pipeline.md) for the quick start, the CLI,
how to add a new series, and known data limitations (some series need a
`FRED_API_KEY` for full history via the keyless endpoint). See
[`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) for the panel schema — every
column, its transform, and its source.

This repository ships the pipeline code, not its output: `data/` is
gitignored. Run `python build_panel.py --freq both` to build your own panels
from a fresh data pull.

## Stage A — uncertainty factor + regime model (`stage_a/`)

Extracts a latent uncertainty factor `z(t)` from the panel (factor model with
a Bai-Ng factor-count selection cross-check) and fits a volatility-regime model
(Markov-switching / GARCH family) producing regime probabilities `s(t) ∈
{calm, stressed, crisis}`. Validated out-of-sample against a random-walk-vol
baseline via QLIKE loss and a Diebold-Mariano test.

## Stage B — pricing kernel (`stage_b/`)

Builds candidate stochastic discount factors (an affine SDF and a GMM-estimated
structural SDF) conditioned on the Stage A regime and uncertainty state, and
tests them against the Hansen-Jagannathan volatility bound — the question of
whether a candidate kernel is even *capable* of pricing the test-asset moments,
independent of any specific asset-pricing model. Also reports yield-curve fit
and a regime-conditional sign-flip check (does uncertainty push safe and risky
rates in the expected opposite directions, out of sample).

## Design principles this pipeline enforces throughout

- **Point-in-time integrity.** Revised macro series join on release dates, not
  reference dates (release-lagged, tagged as such since this isn't a true
  ALFRED vintage without a FRED API key). If Stage C's look-ahead test isn't
  green, Stages A and B's out-of-sample results are invalid regardless of
  their own code — a hard gate, not a warning.
- **No full-sample standardization.** Panels store raw and transformed columns
  only; z-scoring/scaling happens at train time on rolling or expanding
  windows via `pipeline.pit.pit_zscore`.
- **Content-hashed hand-offs.** Every frozen artifact (panels, `z(t)`) is
  hashed into a manifest; downstream stages verify the hash before consuming
  it and raise rather than silently proceeding on a mismatch.
- **Negative results are valid outcomes.** A candidate SDF failing the HJ
  bound, or a signal's skill decaying out of sample, is a reported finding,
  not a bug to engineer past.

## Quick start

```bash
pip install -r requirements-pipeline.txt   # minimal: fetch + build panels
# or
pip install -r requirements.txt            # full: + Stage A/B models + tests

python build_panel.py --freq both
python -m pytest tests/ -v
```

## Project structure

```
pipeline/     Stage C: data ingestion, alignment, validation, panel writer
stage_a/      Stage A: uncertainty factor + regime model
stage_b/      Stage B: pricing kernel, HJ bound, projections
config/       series_registry.yaml -- the single source of truth for Stage C
tests/        pytest suite (synthetic data; no network access required)
build_panel.py  CLI entry point for Stage C
```

## License

MIT — see LICENSE.
