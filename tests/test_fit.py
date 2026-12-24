"""Training: parameters stay frozen, results are reproducible from disk."""

import json

import numpy as np
import pytest

from phoskintime_ude import UDE, ParityError


@pytest.fixture(scope="module")
def fitted():
    from conftest import DATA

    ude = UDE.from_petab(DATA)
    before = np.array(ude.conditions[0].p)
    last = float(ude.problem.measurements["time"].max())
    result = ude.fit(steps=8, holdout_times=[last], log_every=1)
    return ude, before, result


def test_parameters_are_not_changed(fitted):
    ude, before, _ = fitted
    np.testing.assert_array_equal(np.array(ude.conditions[0].p), before)


def test_zero_correction_is_the_fitted_model(fitted):
    ude, _, result = fitted
    np.testing.assert_allclose(result.predictions["mechanistic"], ude.predict(), rtol=1e-8)


def test_tables(fitted):
    ude, _, result = fitted
    assert len(result.reactions) == len(ude.compiled.reactions)
    assert result.reactions["rms_g"].is_monotonic_decreasing
    assert result.predictions["held_out"].sum() == result.summary["n_held_out"] > 0
    assert (result.reactions["max_factor"] <= np.exp(result.settings["bound"]) + 1e-9).all()


def test_save_and_reload(fitted, tmp_path):
    ude, _, result = fitted
    out = result.save(tmp_path / "run")
    assert json.loads((out / "summary.json").read_text()) == result.summary
    again = ude.load(out)
    t, x = 1.0, ude.conditions[0].x0
    np.testing.assert_allclose(again(t, x), result.correction(t, x))


def test_reaction_selection(ude):
    chosen = ude.select("rx_phosphorylation_*")
    assert 0 < len(chosen) < len(ude.compiled.reactions)
    with pytest.raises(ValueError, match="no reaction"):
        ude.select("nothing*")


def test_training_is_refused_without_parity(petab_copy):
    (petab_copy / "phoskintime_reference.tsv").unlink()
    with pytest.raises(ParityError):
        UDE.from_petab(petab_copy).fit(steps=1)


def test_figure_is_what_plot_writes(fitted, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure
    from matplotlib.image import imread

    _, _, result = fitted
    backend = matplotlib.get_backend()
    figure = result.figure(top=3)
    assert matplotlib.get_backend() == backend
    assert isinstance(figure, Figure)
    bars = figure.axes[0].patches
    assert [b.get_width() for b in bars][::-1] == list(result.reactions["rms_g"].head(3))

    written = result.plot(tmp_path / "plot.png", top=3)
    figure.savefig(tmp_path / "figure.png", dpi=150)
    np.testing.assert_array_equal(imread(written), imread(tmp_path / "figure.png"))
