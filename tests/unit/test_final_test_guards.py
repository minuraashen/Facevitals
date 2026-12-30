"""D39 runner guards and evaluation on synthetic per-clip rows (no test data)."""

import numpy as np
import pandas as pd
import pytest

from facevitals.benchmarks.round1 import final_test as F


def test_refuses_second_run_and_changed_config(tmp_path, monkeypatch):
    F.check_not_run(tmp_path)  # empty: fine
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / F.MARKER).write_text("done")
    with pytest.raises(SystemExit):
        F.check_not_run(tmp_path)
    F.check_frozen()  # the repository configs are the frozen ones
    monkeypatch.setitem(F.FROZEN_SHA256, "configs/deployment/round1_classical.yaml", "0" * 64)
    with pytest.raises(SystemExit):
        F.check_frozen()


def test_evaluate_on_synthetic_rows():
    rng = np.random.default_rng(0)
    rows = []
    for cond in F.CONDITIONS:
        for i in range(40):
            y = 70 + 30 * rng.random()
            rows.append({"clip_id": f"c{i}", "group_id": f"g{i // 2}", "ref": y, "condition": cond,
                         "V4|chrom": y + rng.normal(0, 2), "R0|chrom": y + rng.normal(0, 10),
                         "V4|pos_gated": y, "R0|pos_gated": np.nan if i == 0 else y,
                         "V4|valid_updates": 18, "V4|ready_updates": 20, "R0|valid_updates": 20, "R0|ready_updates": 20})
    m, _, d = F.evaluate(pd.DataFrame(rows), 84.0, 200, 1)
    assert d["interpretation_D39"]["V4_beats_constant_MAE"] and d["chrom|baseline"]["chosen"] == "V4"
    row = m[(m.output == "pos_gated") & (m.condition == "baseline") & (m.predictor == "R0")].iloc[0]
    assert row.clips == 39 and row.clip_coverage_pct == pytest.approx(97.5)
