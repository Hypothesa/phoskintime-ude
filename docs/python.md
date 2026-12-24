# Use it from Python

Everything the command line does is one call away in Python. Results come back as
plain things: tables as pandas DataFrames, the chart as a matplotlib `Figure`.

```python
from phoskintime_ude import UDE

ude = UDE.from_petab("petab")          # a PEtab problem exported from a fitted run
assert ude.check().ok                  # the JAX model reproduces PhosKinTime's predictions
result = ude.fit(steps=20)             # only the correction network is trained

print(result.summary)                  # negative log-likelihood before and after
top = result.reactions.head(10)        # the most corrected reactions, a DataFrame
figure = result.figure(top=10)         # their bar chart, a matplotlib Figure
result.save("correction")              # weights, tables and summary, as Paths on disk
```

`result.figure()` draws the chart that `result.plot(path)` writes, without pyplot, so
your matplotlib backend is left as it is. It needs the `plot` extra.

## From a PhosKinTime study

A run made from a study folder (`phoskintime.study.run`) is a finished run like any
other. `UDE.from_run` exports it to PEtab and loads it. This needs `phoskintime` in the
same environment:

```python
from phoskintime_ude import UDE

result = UDE.from_run("studies/il2/results", "studies/il2/results_ude/petab").fit()
```

The export refuses an `out` folder that already holds a `problem.yaml`. To fit an
exported problem again, use `UDE.from_petab("studies/il2/results_ude/petab")`.
