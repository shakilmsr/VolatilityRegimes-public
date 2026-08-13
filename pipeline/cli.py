"""CLI: build_panel --freq daily|monthly|both [--start] [--end] [--refresh]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .docs import generate_data_dictionary
from .orchestrate import DEFAULT_REGISTRY, PROJECT_ROOT, Pipeline
from .registry import load_registry
from .transforms import stationarity_report, transformed_column
from .validate import ValidationError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="build_panel",
                                 description="Build the canonical daily/monthly panels.")
    ap.add_argument("--freq", choices=["daily", "monthly", "both"], default="both")
    ap.add_argument("--start", default=None, help="panel start date (default per registry)")
    ap.add_argument("--end", default=None, help="panel end date (default today)")
    ap.add_argument("--refresh", action="store_true", help="bypass the raw cache")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--no-stationarity", action="store_true",
                    help="skip the ADF/KPSS report (needs statsmodels)")
    args = ap.parse_args(argv)

    registry = load_registry(args.registry)
    pipe = Pipeline(registry)
    print(f"registry: {args.registry} (sha256 {registry.sha256[:12]}...)")
    print("fetching raw series" + (" (refresh)" if args.refresh else " (cache-first)"))
    pipe.fetch_all(refresh=args.refresh)

    freqs = ["daily", "monthly"] if args.freq == "both" else [args.freq]
    rc = 0
    for freq in freqs:
        print(f"\n=== building {freq} panel ===")
        try:
            panel, report = pipe.build(freq, start=args.start, end=args.end)
        except ValidationError as e:
            print(str(e), file=sys.stderr)
            rc = 1
            continue
        from .manifest import content_hash
        print(f"rows={len(panel)} cols={panel.shape[1]} "
              f"span={panel.index.min().date()}..{panel.index.max().date()}")
        print(f"sha256: {content_hash(panel)}")
        print(f"validation: PASSED with {len(report['warnings'])} warnings")
        for w in report["warnings"]:
            print(f"  warn: {w}")

        if not args.no_stationarity:
            specs = registry.for_panel(freq)
            tcols = []
            for spec in specs:
                base = [spec.id] if not spec.multi else \
                    [c for c in panel.columns if c.startswith(spec.id + "_")
                     and not c.endswith("__ref") and "__" not in c[len(spec.id) + 1:]]
                tcols += [transformed_column(c, spec.transform) for c in base]
            tcols = [c for c in dict.fromkeys(tcols) if c in panel.columns]
            print(f"stationarity report on {len(tcols)} transformed columns...")
            rep = stationarity_report(panel, tcols)
            out = pipe.panels_dir / f"stationarity_{freq}.csv"
            rep.to_csv(out)
            nonstat = rep[rep["verdict"].isin(["NON-STATIONARY", "ambiguous"])]
            if len(nonstat):
                print(f"  flagged (not over-differenced, surfaced per spec): "
                      f"{list(nonstat.index)}")

    generate_data_dictionary(registry, pipe.panels_dir,
                             PROJECT_ROOT / "DATA_DICTIONARY.md")
    print(f"\nDATA_DICTIONARY.md written; manifest at "
          f"{(pipe.panels_dir / 'MANIFEST.json').as_posix()}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
