# V14 dedicated backend

`train_master_v14.py` defaults to `v14_backend:create_backend`. Run from the project root:

    python train_master_v14.py --config config/backend_v14.json --schedule config/master_schedule_v14.json --output runs/master_v14

For the unified pipeline, pass an epoch-0 manifest. It contains one shared
symbol and horizon plus separate train and validation files for each
foundation component. Epoch 0 fits each component with its own realized-target
regression objective and checkpoint before the existing hierarchy starts.

```json
{
  "schema": "foundation_epoch_0_v1",
  "symbol": "MNQ",
  "horizon_seconds": 60,
  "components": {
    "Kronos": {"train": "datasets/foundation/Kronos/MNQ/60/train.jsonl", "validation": "datasets/foundation/Kronos/MNQ/60/validation.jsonl"},
    "TickSSM3": {"train": "datasets/foundation/TickSSM3/MNQ/60/train.jsonl", "validation": "datasets/foundation/TickSSM3/MNQ/60/validation.jsonl"}
  }
}
```

Run it with:

    python train_master_v14.py --config config/backend_v14.json --schedule config/master_schedule_v14.json --epoch-0-manifest config/epoch_0_v14.json --output runs/master_v14

The controller writes separate adapter checkpoints under
`runs/master_v14/epoch_0/checkpoints`. A later `--resume` requires the same
epoch-0 manifest and settings as the original run.

## Integrated regeneration mode

Set `regeneration` in the backend config using the shape in
`config/integrated_pipeline_v14.example.json`. Integrated mode fails closed
unless all regeneration stages and explicit data, label, and cross-fitted
behavior-signal providers are configured. Each stage command must write a JSON
manifest with the requested cycle, exact upstream checkpoint map, source data
hash, and timestamp boundaries. Dataset manifests also carry label maturity
and embargo metadata. The controller checks those before consuming results.
Each rolling fold must declare separate foundation fit, function fit, OOS
decision, Function RL fit, and MARL fit windows. Training labels must mature
and clear the configured embargo before the next window starts. A prediction
timestamp must be later than the latest observation or label used to fit its
function checkpoint; naming a prediction OOS does not make it out of sample.

Responsibility-aware F3-F6 datasets can set `responsibilities` and
`responsibility_target_field`. Each row must contain a numeric target for every
declared responsibility. Each responsibility has its own learned feature gate
and output head, so separate F3 SL/TP and F4 inverse/restoration jobs do not
share an identical fusion gate. The provider supplies verified targets.

This repository does not contain historical raw-market package generation,
F1-F7 responsibility labels, or cross-fitted behavior decision data. Those
provider commands are intentionally required inputs: the controller will not
claim a causal end-to-end run by recycling static datasets or inventing labels.

Copy `config/backend_v14.example.json` to `config/backend_v14.json` and supply all 15 dataset directories and dimensions. The example is intentionally not runnable. Existing V13 ingestion and supervised trainer are untouched.

## DNN data
For F1-F7, use package-derived feature datasets defined by
`config/features_v24.json`, each with `train.jsonl` and `validation.jsonl`.
Export rows with `main.py export-features`: F1 uses Kronos packages, F2 uses
TickSSM 3 packages, and F3-F7 use both. The adapter uses the scalar regression
architecture and train-only normalization. It rejects feature registry
mismatches and train labels crossing validation. It does not read `test.jsonl`.

The old `config/features.json` registry and V13 LHS/RHS export path are
historical compatibility artifacts; they are not accepted as the active V24
training registry.

## Function RL and MARL data
Each pair and MARL agent needs a separate train.jsonl and validation.jsonl of externally verified causal trajectories. Each record must contain:
- ts_ms, return_end_ms
- observation: fixed-length finite numeric vector
- action: zero-based discrete integer
- return: realized discounted return available at return_end_ms
- advantage: externally computed training weight signal

Specify observation_dim, action_count, train_end_ms, validation_start_ms and trajectory_provenance. Training returns must end strictly before train_end_ms; validation observations must start at or after validation_start_ms. Leave an embargo between them. The adapter cannot verify economic validity, action masks, simulator causality or provenance merely from a JSON string. These remain upstream responsibilities. Invalid/missing inputs fail before training.

The pair and MARL models use separate discrete actor-critics with advantage-weighted offline behavior cloning and value regression. This is NOT PPO, on-policy MARL, a market simulator, or evidence of profitable learning. Entry and exit have separate models; centralized information must be encoded in the supplied causal observations if intended. No lower-level actions or market states are automatically generated by this adapter. Real hierarchical feedback requires an upstream causal simulator and trajectory producer.

## Checkpoint
All 15 models, optimizers, random samplers, Torch RNG, dataset hashes and DNN normalization are saved. Resume rejects changed config or data. Load only trusted checkpoints. Training uses CPU in this initial adapter.

## Tests
    python check_v14_wiring.py
    python -m unittest discover -s tests -v

Synthetic integration test checks real PyTorch updates for all 15 models and checkpoint restore. It does not establish real-data readiness.
