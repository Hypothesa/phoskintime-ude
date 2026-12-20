# Quick start

## Install

```bash
pip install phoskintime-ude          # Python 3.12 or later
pip install "phoskintime-ude[plot]"  # adds the bar chart
```

The package reads PEtab files and does not need PhosKinTime itself. To export from
the same environment, install `phoskintime-ude[phoskintime]` (Python 3.14).

## 1. Export a finished run

Run this in the folder that holds the run's `config.toml`: PhosKinTime reads its
configuration from the working directory.

```bash
phoskintime export petab --run results --out petab
```

## 2. Check parity

```bash
phoskintime-ude check petab
```

This solves the fitted model in JAX and compares it with the predictions PhosKinTime
wrote during the export. Training is refused if they differ.

## 3. Train the correction

=== "Command line"

    ```bash
    phoskintime-ude fit petab --out correction \
        --reactions "rx_*phosphorylation_*" --steps 500 --holdout-times 240 960
    ```

=== "Python"

    ```python
    from phoskintime_ude import UDE

    ude = UDE.from_petab("petab")
    assert ude.check().ok
    result = ude.fit("rx_*phosphorylation_*", steps=500, holdout_times=[240, 960], progress=print)
    result.save("correction")
    result.plot("correction/reactions.png")
    print(result.summary)
    print(result.reactions.head())
    ```

## Output

| File | Content |
|---|---|
| `reactions.tsv` | corrected reactions, largest first: `rms_g`, mean, minimum and maximum factor |
| `predictions.tsv` | measurement, fitted-model and corrected prediction, held-out flag |
| `summary.json` | likelihood and relative misfit before and after |
| `history.tsv` | training loss |
| `correction.eqx`, `settings.json` | the network |

## Time and size

The first step compiles the model and its gradient, which took about a minute for a
16-state model on a CPU; later steps took about 0.35 s. Larger models are slower, and
models with hundreds of states have not been trained yet. Restrict `--reactions` to
what you want to test.
