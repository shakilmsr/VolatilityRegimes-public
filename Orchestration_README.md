# Orchestration README — Run Order, Hand-off Artifacts, Shared Caveats

**Project:** Uncertainty regimes & the pricing kernel — three-stage pipeline

**Purpose:** Keep three independently-run agent stages (C data, A regimes, B kernel)
mutually consistent. Read this before running any stage. The binding rule: each stage
consumes **only** the frozen artifacts named below, never re-derives an upstream stage's work.

---

## Run order (strict, sequential — do not parallelize across stages)

| Stage | Name | Produces |
|-------|------|----------|
| **C** | Data-ingestion layer | the canonical panels |
| **A** | Uncertainty + regimes | `z(t)` and `s(t)` |
| **B** | Pricing kernel / SDF | the kernel + projections |

- A does not start until C's panels pass validation and their hashes are recorded.
- B does not start until A has frozen `z(t)` and `s(t)`.
- No back-editing an upstream stage after a downstream stage has consumed it — re-run
  forward from the point of change.

## Frozen hand-off artifacts (the only permitted cross-stage inputs)

### From C
- `panel_daily.parquet`, `panel_monthly.parquet` (raw + transformed, point-in-time)
- `series_registry.yaml`, `DATA_DICTIONARY.md`
- `MANIFEST.json` — per-panel content **hash**, source versions, fetch dates, proxy flags

**Hand-off gate:** record both panel hashes and cite them in A and B run logs.

```
panel_daily    sha256: f057870dbdd66774365cf4998a2621ee9d45f77dc2c9e4a29ab66b5a15d049ed
panel_monthly  sha256: fded8fa51cf484a4d809d6ac05e433a205a8c56cf16c6c2ced7a042bb86cfabe
```

### From A
- `z_series.csv` — timestamped latent uncertainty state
- `z_loadings.json` — the `Λ` loadings + transform that **define** `z` (so B/others can
  reconstruct or audit it; `z` is a fixed artifact, not re-estimated)
- `regime_probs.csv` — smoothed `P(s(t)=k)` and hard label `s(t) ∈ {calm,stressed,crisis}`
- `A_model_card.json` — window scheme, params, OOS QLIKE (in vs out), Brier score

**Hand-off gate:** freeze `z`; record its hash.

```
z_series       sha256: 3a9ba7ae9dd3eaf81d17e4331771d77a9d565222f55dd0f68febeab5132a1652
```

### Into B
B consumes: `panel_daily` + `panel_monthly` (by hash above) + `z_series` + `regime_probs`.
B **MUST NOT** re-estimate `z`. If B needs a different state, that is a change request to A,
which re-freezes and bumps the hash — not a local re-derivation inside B.

## Shared caveats

Every stage's report restates these; they are project-level, not per-model.

1. **Point-in-time integrity** (owned by C, relied on by A & B). No future information in
   any as-of slice. Revised macro series use ALFRED vintages or are release-lagged and
   tagged. If C's look-ahead test is not green, A's and B's out-of-sample results are
   **invalid** regardless of their own code. This is a hard gate.
2. **Standardization is point-in-time.** Panels store raw + transformed only. All
   z-scoring/scaling happens at train time on rolling/expanding windows inside A and B.
   No full-sample moments touch a forecast.
3. **Reflexivity / Lucas critique.** A broadcast signal is arbitraged and shifts the
   regime. All skill is regime-conditional and decaying. Every stage reports in-sample vs
   out-of-sample degradation and treats `λ(z)`, transition matrices, and loadings as
   descriptions of the **current** regime, not laws.
4. **Marked-to-market / coverage.** Inputs are liquid, listed, US-centric. `z(t)` proxies
   **listed-risk** uncertainty, not global-wealth uncertainty. B's wealth figures carry a
   level gap vs Flow-of-Funds net worth (private/illiquid assets unobserved) — reported,
   not hidden.
5. **Wealth is dependent.** Wealth is never an input/predictor. It is derived from the
   kernel in B and reconciled against an external benchmark at low frequency.
6. **Proxies are labeled.** MOVE, cross-ccy vol, release-lagged macro carry flags in the
   panel; downstream stages can filter on them and must disclose their use.

## Change protocol

Any edit to a registry series, transform, or window scheme re-runs C forward: new panel
hash → A re-freezes `z` → B re-runs. Log the reason and the old→new hashes in each stage's
run log. Reproducibility check: same config + same vintage ⇒ identical panel hashes.

## Definition of done (all three green)

- **C:** validation + look-ahead + manifest-hash reproducibility tests pass.
- **A:** OOS QLIKE beats random-walk-vol (DM test); regime calls overlay dated crises;
  sub-sample stability reported.
- **B:** candidate SDF clears the Hansen–Jagannathan bound **or** documents a truthful
  failure to; yield-curve RMSE reported; regime-conditional sign-flip (uncertainty→safe
  vs risky rates) demonstrated or shown not to hold OOS; wealth decomposed into cash-flow
  vs discount-rate channels. Negative results are valid outcomes, not bugs to engineer past.
