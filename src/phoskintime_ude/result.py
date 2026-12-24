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
