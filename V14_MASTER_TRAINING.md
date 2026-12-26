# V14 additive master controller

V13 files remain unchanged. The default backend is `v14_backend:create_backend`. See V14_BACKEND_GUIDE.md for dataset requirements and limitations.

Run from project root:

    python train_master_v14.py --config config/backend_v14.json --schedule config/master_schedule_v14.json --output runs/master_v14

Use --resume runs/master_v14/cycle_000011 to restore a completed run with identical configuration and data. The adapter trains seven scalar DNNs and eight offline actor-critics; it does not generate trajectories or implement a market simulator. V13 ingestion remains separate and unchanged.

Verify with:

    python check_v14_wiring.py
    python -m unittest discover -s tests -v
