"""Panel validation - fail loudly. Hard failures raise ValidationError;
soft findings are collected as warnings in the report."""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_DATES = {  # stress dates the daily panel MUST contain with live risk columns
    "GFC 2008": "2008-10-10",
    "COVID 2020": "2020-03-16",
    "Hiking 2022": "2022-06-13",
}
EVENT_COLUMNS = ["vix", "hy_oas", "ig_oas", "spx"]
RETURN_BOUND = 0.40  # |log return| sanity for price-based __dlog columns


class ValidationError(RuntimeError):
    pass


def validate_panel(panel: pd.DataFrame, specs: list, freq: str,
                   panel_start: str) -> dict:
    report = {"freq": freq, "hard_failures": [], "warnings": [],
              "coverage": {}, "events": {}}

    # --- schema (hard) ---
    idx = panel.index
    if not isinstance(idx, pd.DatetimeIndex):
        report["hard_failures"].append("index is not a DatetimeIndex")
    else:
        if not idx.is_monotonic_increasing:
            report["hard_failures"].append("index not monotonic increasing")
        if idx.has_duplicates:
            report["hard_failures"].append("index has duplicate dates")
    for spec in specs:
        expected = [spec.id] if not spec.multi else None
        if expected and spec.id not in panel.columns:
            report["hard_failures"].append(f"missing column: {spec.id}")
        if spec.multi and not any(c.startswith(spec.id + "_") for c in panel.columns):
            report["hard_failures"].append(f"missing multi-columns for: {spec.id}")
    non_ref = [c for c in panel.columns if not c.endswith("__ref")]
    bad_dtype = [c for c in non_ref if panel[c].dtype != np.float64]
    if bad_dtype:
        report["hard_failures"].append(f"non-float64 columns: {bad_dtype}")

    # --- coverage (soft, per declared window) ---
    for spec in specs:
        cols = [spec.id] if not spec.multi else \
            [c for c in panel.columns
             if c.startswith(spec.id + "_") and not c.endswith("__ref")]
        for c in cols:
            if c not in panel.columns:
                continue
            s = panel[c]
            first, last = s.first_valid_index(), s.last_valid_index()
            exp_start = pd.Timestamp(spec.expected_start) if spec.expected_start else None
            win_start = max(exp_start, pd.Timestamp(panel_start)) if exp_start else pd.Timestamp(panel_start)
            active = s.loc[win_start:]
            cov = float(active.notna().mean()) if len(active) else 0.0
            report["coverage"][c] = {
                "first_valid": str(first.date()) if first is not None else None,
                "last_valid": str(last.date()) if last is not None else None,
                "coverage": round(cov, 4),
                "min_required": spec.min_coverage,
            }
            if cov < spec.min_coverage:
                report["warnings"].append(
                    f"{c}: coverage {cov:.2%} < required {spec.min_coverage:.0%} "
                    f"(window from {win_start.date()})")
            if exp_start is not None and (first is None or first > exp_start + pd.Timedelta(days=90)):
                report["warnings"].append(
                    f"{c}: first valid {first} later than expected {exp_start.date()}+90d")

    # --- return sanity on price __dlog columns (soft; extreme = suspicious pull) ---
    for c in [c for c in panel.columns if c.endswith("__dlog")]:
        mx = panel[c].abs().max()
        if pd.notna(mx) and mx > RETURN_BOUND and freq == "daily":
            report["warnings"].append(f"{c}: max |log return| {mx:.3f} > {RETURN_BOUND}")

    # --- event presence (hard; only for events inside the built window) ---
    # Distinguish between "data exists but is null" (hard failure) and
    # "series not available at this date" (warning: DATA UNAVAILABLE).
    win_lo = pd.Timestamp(panel_start)
    win_hi = panel.index.max() if len(panel) else win_lo
    if freq == "daily":
        for name, d in EVENT_DATES.items():
            ts = pd.Timestamp(d)
            if not (win_lo <= ts <= win_hi):
                report["events"][name] = "outside built window"
                continue
            if ts not in panel.index:
                report["hard_failures"].append(f"event date missing from panel: {name} ({d})")
                continue
            nulls = [c for c in EVENT_COLUMNS if c in panel.columns and pd.isna(panel.at[ts, c])]
            if not nulls:
                report["events"][name] = "ok"
                continue
            # Separate truly-missing (series covers this date) from
            # unavailable (series starts after the event).
            unavailable = [c for c in nulls
                           if panel[c].first_valid_index() is not None
                           and panel[c].first_valid_index() > ts]
            hard_nulls = [c for c in nulls if c not in unavailable]
            status_parts = []
            if hard_nulls:
                status_parts.append(f"null risk columns: {hard_nulls}")
                report["hard_failures"].append(
                    f"event {name} ({d}) has null risk columns: {hard_nulls}")
            if unavailable:
                status_parts.append(f"DATA UNAVAILABLE (series starts later): {unavailable}")
                report["warnings"].append(
                    f"event {name} ({d}): columns {unavailable} unavailable "
                    f"(series starts after event date)")
            report["events"][name] = "; ".join(status_parts)
    else:
        for name, d in EVENT_DATES.items():
            me = pd.Timestamp(d) + pd.offsets.MonthEnd(0)
            if not (win_lo <= me <= win_hi):
                report["events"][name] = "outside built window"
                continue
            if me not in panel.index:
                report["hard_failures"].append(f"month missing from monthly panel: {name} ({me.date()})")
            else:
                report["events"][name] = "ok"

    # --- no future dates (hard) ---
    if len(panel) and panel.index.max() > pd.Timestamp.now() + pd.Timedelta(days=1):
        report["hard_failures"].append("panel contains future-dated rows")

    report["passed"] = not report["hard_failures"]
    return report


def reconcile_sources(a: pd.Series, b: pd.Series, name: str) -> dict:
    """Cross-source reconciliation on overlapping dates (returns-correlation +
    level spread). Soft check - reported, flagged if divergent."""
    both = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(both) < 60:
        return {"pair": name, "n_overlap": len(both), "status": "insufficient overlap"}
    ra, rb = np.log(both["a"]).diff().dropna(), np.log(both["b"]).diff().dropna()
    corr = float(ra.corr(rb))
    lvl = float((both["a"] / both["b"] - 1).abs().mean())
    return {"pair": name, "n_overlap": int(len(both)),
            "return_corr": round(corr, 6), "mean_abs_level_gap": round(lvl, 6),
            "status": "ok" if corr > 0.995 and lvl < 0.005 else "DIVERGENT"}


def raise_on_failure(report: dict) -> None:
    if not report["passed"]:
        msgs = "\n  - ".join(report["hard_failures"])
        raise ValidationError(f"panel validation FAILED ({report['freq']}):\n  - {msgs}")
