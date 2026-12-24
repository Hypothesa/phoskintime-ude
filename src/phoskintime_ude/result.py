"""What a fit produced, and saving it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import pandas as pd

from phoskintime_ude.correction import Correction


@dataclass(frozen=True)
class Result:
    """A trained correction.

    Attributes:
        correction: the network.
        history: training loss per logged step.
        predictions: measurements with the ``mechanistic`` and ``corrected``
            predictions and a ``held_out`` flag.
        reactions: the corrected reactions, largest correction first. ``rms_g`` is the
            root mean square of the log-multiplier over time.
        summary: negative log-likelihood before and after, on training and held-out data.
        settings: everything needed to rebuild the network.
    """

    correction: Correction
    history: pd.DataFrame
    predictions: pd.DataFrame
    reactions: pd.DataFrame
    summary: dict
    settings: dict

    def save(self, directory: str | Path) -> Path:
        """Write the weights, the tables and the summary to ``directory``."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        eqx.tree_serialise_leaves(out / "correction.eqx", self.correction)
        self.history.to_csv(out / "history.tsv", sep="\t", index=False)
        self.predictions.to_csv(out / "predictions.tsv", sep="\t", index=False)
        self.reactions.to_csv(out / "reactions.tsv", sep="\t", index=False)
        (out / "settings.json").write_text(json.dumps(self.settings, indent=2))
        (out / "summary.json").write_text(json.dumps(self.summary, indent=2))
        return out

    @classmethod
    def open(cls, directory: str | Path) -> Result:
        """Read a result :meth:`save` wrote, without training anything.

        The network is rebuilt from ``settings.json`` and its weights read from
        ``correction.eqx``, as :meth:`UDE.load` does; the fit's last time, which scales
        the network's time input, is the latest measurement time in ``predictions.tsv``.
        """
        folder = Path(directory)
        settings = json.loads((folder / "settings.json").read_text())
        history = pd.read_csv(folder / "history.tsv", sep="\t")
        predictions = pd.read_csv(folder / "predictions.tsv", sep="\t")
        reactions = pd.read_csv(folder / "reactions.tsv", sep="\t")
        summary = json.loads((folder / "summary.json").read_text())
        skeleton = Correction.from_settings(
            settings,
            settings["x_scale"],
            float(predictions["time"].max()),
            len(reactions),
        )
        correction = eqx.tree_deserialise_leaves(folder / "correction.eqx", skeleton)
        return cls(correction, history, predictions, reactions, summary, settings)

    def gaps(self) -> pd.DataFrame:
        """The corrected reactions, largest correction first (:attr:`reactions`)."""
        return self.reactions

    def corrected(self) -> pd.DataFrame:
        """Each measurement with its ``mechanistic`` and ``corrected`` prediction and
        ``held_out`` flag (:attr:`predictions`)."""
        return self.predictions

    def improvement(self) -> pd.DataFrame:
        """:attr:`summary` as a one-row table."""
        return pd.DataFrame([self.summary])

    def heldout(self) -> pd.DataFrame:
        """The held-out rows of :attr:`predictions`; the ``held_out_*`` values of
        :attr:`summary` are in the table's ``attrs["summary"]``.

        Raises:
            ValueError: the fit held nothing out (``fit(holdout_times=...)`` not given).
        """
        if not self.summary.get("n_held_out"):
            raise ValueError("nothing was held out: fit with holdout_times=[...] to get this table")
        table = self.predictions[self.predictions["held_out"]]
        table.attrs["summary"] = {
            k: v for k, v in self.summary.items() if k.startswith("held_out_")
        }
        return table

    def figure(self, top: int = 10):
        """The bar chart :meth:`plot` writes, as a matplotlib ``Figure`` (needs the ``plot`` extra).

        Made without pyplot, so the matplotlib backend is left as it is.
        """
        from matplotlib.figure import Figure

        rows = self.reactions.head(top).iloc[::-1]
        figure = Figure(figsize=(8, 0.4 * len(rows) + 1.5))
        axis = figure.subplots()
        axis.barh(rows["name"], rows["rms_g"], color="#2ec4b6")
        axis.set_xlabel("RMS log-multiplier over time")
        axis.set_title("Reactions the mechanism gets wrong")
        figure.tight_layout()
        return figure

    def plot(self, path: str | Path, top: int = 10) -> Path:
        """Bar chart of the most corrected reactions (needs the ``plot`` extra)."""
        import matplotlib

        matplotlib.use("Agg")
        self.figure(top).savefig(path, dpi=150)
        return Path(path)
