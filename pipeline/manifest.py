"""Panel content hashing + MANIFEST.json.

The content hash covers panel VALUES ONLY (canonical CSV bytes with fixed
float formatting), never fetch timestamps - two runs from the same config and
the same source vintage must produce identical hashes.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def content_hash(panel: pd.DataFrame) -> str:
    canon = panel.to_csv(float_format="%.10g", date_format="%Y-%m-%d",
                         lineterminator="\n")
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _git_rev(cwd: str) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, cwd=cwd, timeout=10)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def load_manifest(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"panels": {}, "series": {}}


def update_manifest(path: Path, freq: str, panel: pd.DataFrame,
                    panel_path: Path, registry, series_meta: dict,
                    validation: dict, quarantine_rows: int,
                    gaps: int, recon: list) -> dict:
    m = load_manifest(path)
    m["registry_sha256"] = registry.sha256
    m["code_git_rev"] = _git_rev(str(path.parent))
    m["fred_vintage_note"] = ("current vintage via fredgraph.csv; revised series "
                              "are release-lagged, NOT true ALFRED vintages")
    m["panels"][freq] = {
        "path": str(panel_path.as_posix()),
        "rows": int(len(panel)),
        "columns": int(panel.shape[1]),
        "start": str(panel.index.min().date()),
        "end": str(panel.index.max().date()),
        "content_sha256": content_hash(panel),
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quarantined_values": quarantine_rows,
        "unfilled_gaps": gaps,
        "validation_passed": validation["passed"],
        "validation_warnings": len(validation["warnings"]),
        "reconciliation": recon,
    }
    m["series"].update(series_meta)
    path.write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m
