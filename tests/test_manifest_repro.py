"""Reproducibility + integrity: same inputs => identical content hash; the
manifest records it; load_panel verifies it."""
from __future__ import annotations

import pandas as pd
import pytest

from pipeline import PanelIntegrityError, load_panel
from pipeline.manifest import content_hash
from tests.conftest import make_pipeline


def test_same_inputs_identical_hash(mini_registry, raw_data, tmp_path):
    p1 = make_pipeline(mini_registry, raw_data, tmp_path / "a")
    p2 = make_pipeline(mini_registry, raw_data, tmp_path / "b")
    panel1, _ = p1.build("daily", write=False)
    panel2, _ = p2.build("daily", write=False)
    assert content_hash(panel1) == content_hash(panel2)


def test_changed_value_changes_hash(mini_registry, raw_data, tmp_path):
    p1 = make_pipeline(mini_registry, raw_data, tmp_path / "a")
    raw2 = {k: v.copy() for k, v in raw_data.items()}
    raw2["spx"].iloc[500] *= 1.0001
    p2 = make_pipeline(mini_registry, raw2, tmp_path / "b")
    panel1, _ = p1.build("daily", write=False)
    panel2, _ = p2.build("daily", write=False)
    assert content_hash(panel1) != content_hash(panel2)


def test_manifest_written_and_load_panel_verifies(mini_registry, raw_data, tmp_path):
    pipe = make_pipeline(mini_registry, raw_data, tmp_path / "data_root")
    panel, report = pipe.build("daily", write=True)
    assert report["passed"]

    panels_dir = pipe.panels_dir
    loaded = load_panel("daily", panels_dir=panels_dir)  # hash verified inside
    assert content_hash(loaded) == content_hash(panel)

    # corrupt the parquet -> integrity error on load
    bad = loaded.copy()
    bad.iloc[10, 0] = 999999.0
    bad.to_parquet(panels_dir / "panel_daily.parquet")
    with pytest.raises(PanelIntegrityError):
        load_panel("daily", panels_dir=panels_dir)


def test_quarantine_not_silent(mini_registry, raw_data, tmp_path):
    raw2 = {k: v.copy() for k, v in raw_data.items()}
    raw2["yld"].iloc[700] = 99.0  # violates [-2, 25] bounds, inside 2004+ window
    pipe = make_pipeline(mini_registry, raw2, tmp_path / "q")
    bad_date = raw2["yld"].index[700]
    panel, _ = pipe.build("daily", write=False)
    assert any(q["series"] == "yld" and q["date"] == str(bad_date.date())
               for q in pipe.quarantine_log), "violation not logged"
    # quarantined, but ffill(limit=2) may carry the previous GOOD value in
    assert panel.loc[bad_date, "yld"] != 99.0
