# Known issues

- Models with hundreds of states have not been trained; time and memory are unknown.
- Reverse reaction pairs are not separately identifiable; only their ratio may be.
- A run bundle alone (without a PEtab export) cannot be used.
- `phoskintime` 0.7.1 finds its `config.toml` relative to the working directory, so
  `phoskintime-ude export` must be told the project folder when it is not the run's parent.
