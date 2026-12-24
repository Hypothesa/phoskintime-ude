"""Round-2 facade methods: each returns what the existing attribute or call holds."""

import numpy as np
import pandas as pd
import pytest

from phoskintime_ude import UDE, Result


@pytest.fixture(scope="module")
def fitted():
    from conftest import DATA

    ude = UDE.from_petab(DATA)
    last = float(ude.problem.measurements["time"].max())
    return ude, ude.fit(steps=4, holdout_times=[last], log_every=1)


def test_gaps_is_reactions(fitted):
    _, result = fitted
    pd.testing.assert_frame_equal(result.gaps(), result.reactions)


def test_corrected_is_predictions(fitted):
    _, result = fitted
    table = result.corrected()
    pd.testing.assert_frame_equal(table, result.predictions)
    assert {"measurement", "mechanistic", "corrected", "held_out"} <= set(table.columns)


def test_improvement_is_summary_as_one_row(fitted):
    _, result = fitted
    table = result.improvement()
    assert len(table) == 1
    assert table.iloc[0].to_dict() == result.summary


def test_heldout(fitted):
    _, result = fitted
    table = result.heldout()
    held = result.predictions[result.predictions["held_out"]]
    pd.testing.assert_frame_equal(table, held)
    assert table.attrs["summary"] == {
        k: v for k, v in result.summary.items() if k.startswith("held_out_")
    }


def test_heldout_needs_holdout_times(ude):
    result = ude.fit(steps=1)
    with pytest.raises(ValueError, match="holdout_times"):
        result.heldout()


def test_parity_is_check_as_one_row(ude):
    parity = ude.check()
    table = ude.parity()
    assert list(table.columns) == ["max_relative_difference", "n_compared", "tolerance", "ok"]
    assert table.iloc[0].to_dict() == {
        "max_relative_difference": parity.max_relative_difference,
        "n_compared": parity.n_compared,
        "tolerance": parity.tolerance,
        "ok": parity.ok,
    }
    assert ude.parity(tolerance=1e-30).iloc[0]["ok"] == ude.check(tolerance=1e-30).ok


def test_open_reads_what_save_wrote(fitted, tmp_path):
    ude, result = fitted
    folder = result.save(tmp_path / "run")
    again = Result.open(folder)
    pd.testing.assert_frame_equal(again.history, result.history)
    pd.testing.assert_frame_equal(again.predictions, result.predictions)
    pd.testing.assert_frame_equal(again.reactions, result.reactions)
    assert again.settings == result.settings and again.summary == result.summary
    t, x = 1.0, ude.conditions[0].x0
    np.testing.assert_array_equal(again.correction(t, x), result.correction(t, x))
    np.testing.assert_array_equal(again.correction(t, x), ude.load(folder)(t, x))
