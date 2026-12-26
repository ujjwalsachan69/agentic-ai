# Individual intelligence training

## Current architecture: V24

The active first-order model inputs retain the validated public decision-package
features from Kronos and TickSSM 3. In parallel, F6 and F7 receive namespaced
RHS1/Kronos and LHS5/TickSSM package fields; the same dependency inputs reach
the F5-F6 and F6-F7 pair observations through the F6/F7 outputs.

```text
Raw OHLCV ──> Kronos ──> package ──┬──> existing package features
                                   └──> RHS1 ──┐
Raw ticks ──> TickSSM ─> package ──┬──> existing package features
                                   └──> LHS5 ──┤
                                              F1-F7
                                                │
                                  six Function-RL pairs
                                                │
                                  MARL entry/exit decision
```

- Raw OHLCV and tick observations remain only as input data for the respective
  foundation-model adapters. The only added dependency injections are RHS1
  from Kronos and LHS5 from TickSSM, on top of existing package inputs. Do not
  feed other LHS/RHS calculations or hidden representations to F1-F7.
- The old `backfill`/`live` LHS-RHS pipeline is retained only as a historical
  compatibility utility; it is not part of V24 inference or training.
- V22 F4/F5 dependency-based assessors remain available only through the
  explicitly named `legacy-f4-assess` and `legacy-f5-assess` commands.
- F1 consumes the public Kronos package; F2 consumes the public TickSSM 3
  package. F3-F7 consume the public package fields specified in
  `config/features_v24.json`. F6/F7 additionally receive the explicitly
  namespaced RHS1/LHS5 aliases. No individual function consumes another
  individual function's prediction or decision.
- F1-F7 retain separate datasets, models, targets, and responsibilities.
- Function RL retains the six adjacent pairs F1-F2 through F6-F7.
- MARL retains the entry and exit agents. The exit observations include F7;
  MARL owns the outer trade/no-trade decision.
- `train_master_v14.py` remains the single integrated training entry point.
  It orchestrates training; it does not automatically backpropagate outcomes
  between independently optimized models. Verified cross-level feedback
  remains an explicit future capability.
- The foundation output adapters are trained independently from timestamped
  forecast and realized-target JSONL. Epoch 0 in `train_master_v14.py` fits
  Kronos and TickSSM 3 under their separate output regression objectives and
  saves separate persistent checkpoints before the existing hierarchy starts.
- Actual fills, positions, completed trades, and decisions remain separate
  realized evidence; they must not be relabeled as model forecasts.

The package registry and linkage contract are `config/features_v24.json` and
`config/function_linkages_v24.json`. The older V13-V22 documents and configs
are release history, not the current feature-input contract.

## Package workflow

Generate public packages using the configured local adapters:

```powershell
python main.py v23-predict --model Kronos --config config/kronos.example.json --input kronos_window.json --symbol MNQ --timestamp-ms 1700000000000 --output kronos.json
python main.py v23-predict --model TickSSM3 --config config/tickssm.example.json --input tickssm_window.json --symbol MNQ --timestamp-ms 1700000000000 --output tickssm.json
```

For training, store chronological package records as JSONL (one package per
line), then export the function-specific feature rows:

```powershell
python main.py export-features --function 3 --kronos-packages kronos.jsonl --tickssm-packages tickssm.jsonl --output datasets/F3/features.jsonl
python main.py split-dataset --features datasets/F3/features.jsonl --labels datasets/F3/labels.csv --output datasets/F3 --embargo-ms 60000
```

F1 requires only `--kronos-packages`; F2 requires only `--tickssm-packages`;
F3-F7 require both. F6/F7 include the additional RHS1/LHS5 aliases. Packages
must match on symbol, timestamp, and horizon.
Labels remain externally supplied and must use the `foundation_package`
trigger with explicit causal label ends.

To run the unified master pipeline, provide an epoch-0 manifest with separate
Kronos and TickSSM3 train/validation JSONL paths and pass
`--epoch-0-manifest config/epoch_0_v14.json` to `train_master_v14.py`. The
controller records the independent checkpoints under its output directory.
The standalone command remains available to fit one component explicitly.

Cycle-by-cycle dataset regeneration is enabled by an explicit `regeneration`
block in the backend config. Its required stage/provider contract is shown in
`config/integrated_pipeline_v14.example.json`. Every stage must return source
hashes, timestamp boundaries and exact upstream checkpoint versions. The repo
does not provide raw-market package construction, function responsibility
labels, or cross-fitted behavior signals, so those data providers must be
configured before integrated mode can run. It rejects missing or stale outputs.
Integrated runs also require chronological walk-forward windows for foundation
adaptation, function training, later OOS decisions, Function RL training, and
MARL training, with label maturity and embargo gaps between them. F3-F6 can
declare multiple responsibility targets; each target receives an independent
learned input gate and output head.

To fit a separate persistent output adapter, provide chronological JSONL rows
with `package`, `targets`, and `label_end_ms`; target keys are
`realized_return` and `realized_volatility`. Kronos rows also require
`realized_low` and `realized_high`; TickSSM rows additionally require
`realized_order_flow_imbalance` and `realized_jump`.

```powershell
python main.py train-foundation-adapter --model Kronos --symbol MNQ --horizon-seconds 60 --train datasets/foundation/Kronos/MNQ/60/train.jsonl --validation datasets/foundation/Kronos/MNQ/60/validation.jsonl --output runs/adapters/Kronos-MNQ-60.pt
```

Set that checkpoint in the model's adapter config as `adapter_checkpoint` to
apply it during inference. Keep Kronos/TickSSM adapter training and datasets
separate. This command is a separate stage today; it does not regenerate
packages, function datasets, or RL/MARL trajectories automatically.

Configure all seven individual datasets, six pair trajectories, and the two
MARL trajectory datasets in a copy of
`config/backend_v14.example.json`, then run:

```powershell
python main.py train --config config/backend_v14.json --schedule config/master_schedule_v14.json --output runs/master_v24
```

The training backend uses package registry fields as DNN inputs, and offline
causal trajectories for Function RL and MARL. Regenerate datasets and
trajectories when their contracts change. Synthetic fixtures are for tests only.

## Validation and limitations

```powershell
python main.py check
python -m unittest discover -s tests -v
```

This architecture change does not establish pretrained-model calibration,
real-market performance, profitability, or live execution readiness. The
adapter output confidence in the example configs is a placeholder until
independently calibrated. The package exporter rejects stale, future, mismatched,
or non-finite package data. MARL is the only outer trade/no-trade decision owner;
V23 package routing validates inputs but does not choose a trade.

V24 replaces the DNN feature source; it does not yet port the V22 F3-F5
dependency-driven assessment algorithms to package-only runtime contracts.
Those V22 assessors are explicitly legacy. F6/F7 also remain research DNN
baselines rather than complete closure/coordination implementations.
