# Repository working rules

1. Use `docs/Blitz_WDL_150K_v2.0.md` as the baseline data and experiment plan, together with later corrections in `docs/dataset_pipeline.md`.
2. Keep machine connection details, credentials, local environment files, raw archives, SQLite indexes, packed datasets, checkpoints, and logs out of Git. `docs/machine.md` is local-only.
3. Keep source code under `data_processing/`, `models/`, `train_transformer/`, `train_baseline/`, `stats_baseline/`, `evaluation/`, and `tests/`.
4. Select GPUs by an explicit device UUID allowlist in the machine-local run configuration. Do not fall back to an unapproved GPU when a required device is unavailable.
5. Treat data splits and rating-proxy policies as part of the experiment definition. Do not mix test data into training or checkpoint selection.
6. Commit code, reproducible configs, curated public input lists, and reviewed summary reports. Keep large generated files outside the source repository.
7. Do not automate remote power transitions or network/SSH service shutdown. Any such maintenance must remain a human-operated task.
