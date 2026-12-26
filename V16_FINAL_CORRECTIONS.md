# Generation 1 V16 final correction release

## Changes
- `main.py` now exposes ingestion, feature export, ledger, dataset split, trajectory generation, training and source check commands. Importing it no longer executes CLI.
- Pipeline config is loaded only by commands that need it. Default project configs resolve from the source directory. Explicit paths still follow the caller's working directory.
- Master trainer defaults to `v14_backend:create_backend`; custom backend remains supported.
- Static wiring checker now validates current source integrity, parses every Python file, checks protocol methods and reports the existing V15 simulator/generator.
- DNN backend requires explicit `label_end_ms` in train and validation. Standalone V13 trainer validates all three chronological splits and label horizons.
- Legacy `train_dnn.py` now delegates to grouped embargo-aware split and pre-split trainer; `--embargo-ms` is mandatory.
- V15 trajectory `reward_end_ms` denotes the end of the immediate reward; `return_end_ms` denotes terminal session timestamp for the full discounted return. Backend cutoff uses the latter.
- Backend config output is atomically replaced.
- Previous V13 baseline hash file is retained as historical provenance; V16 source integrity uses `config/v16_sha256.json`.

## Commands
```bash
python -m pip install -r requirements.txt
python main.py check
python main.py backfill --lhs data/lhs.csv --rhs data/rhs.csv
python main.py export-features --function 1 --output datasets/F1_features.jsonl
python main.py split-dataset --features datasets/F1_features.jsonl --labels data/F1_labels.csv --output datasets/F1 --embargo-ms 60000
python main.py trajectories --config config/trajectory_v15.json --output datasets/trajectories_v16 --backend-base config/backend_v14.json --backend-output config/backend_v16.json
python main.py train --config config/backend_v16.json --schedule config/master_schedule_v14.json --output runs/master_v16
```
Repeat feature export and splitting for F1 through F7. Supply actual historical quote and causally produced signal files to trajectory config. The example configs contain placeholders. Run commands from project root or use absolute paths. `main.py --config` before the subcommand selects the ingestion config; `train --config` and `trajectories --config` after the subcommand select their respective configs.

## Boundaries
This release corrects code wiring and leakage metadata, not the research architecture. The simulator still consumes externally generated frozen/cross-fitted signals and behavior actions. No automatic checkpoint-to-policy rollout, online PPO, exchange queue model or real market profitability claim. Real data must be mapped to the documented CSV/JSONL schemas. Parquet ingestion/export requires PyArrow.

## Verification environment\nThe final test suite exercises synthetic data only. `main.py check` reports PyArrow availability separately from static source integrity. In the authoring environment PyArrow was unavailable, so historical CSV-to-Parquet-to-feature export was not executed. Install dependencies and run a small real-data smoke test before a full training run.\n