# V19: F1/F2 dependency and function linkages

## Purpose

V19 builds on V18 and connects the already-defined F1 and F2 responsibilities to the existing layer pipeline and to one another. It is a linkage release, not a redesign of the training system.

## Training architecture retained

- `main.py train` remains the same command.
- `train_master_v14.py` remains the common controller.
- `v14_backend.py` remains the common individual DNN / Function RL / MARL backend.
- No optimizer, loss implementation, batch schedule, checkpoint, resume, Function RL or MARL code was changed.
- The common DNN backend already derives each individual DNN input width from `config/features.json`; its input shape therefore follows the F1/F2 feature registry without introducing another trainer.
- F1 and F2 remain part of the existing common schedule. There is no F1-first training sequence.

## F1 linkage

F1 now consumes only the existing RHS fields, ordered RHS5 -> RHS4 -> RHS3 -> RHS2. The earlier LHS feature entries have been removed from F1 because the F1 specification expressly excludes LHS inputs.

The current field map is limited to fields already emitted by the V18 pipeline: raw OHLCV, existing one-minute range/close-change, existing 1/3/5-minute aggregates where available, existing one-minute RHS condition and consolidated direction. Missing/unavailable values remain null and are handled by the existing missing-value encoding.

## F2 linkage

F2 now consumes:

- LHS1 raw order-book / order-flow observations;
- LHS2 current spread, imbalance, depth, velocity and available add/cancel/execute aggregates;
- LHS3 book/window validity conditions;
- LHS4 current cumulative flow interpretation;
- RHS5/RHS4 price and completed-bar range context; and
- the approved F1 directional mandate through an explicit timestamped F1-to-F2 input source.

F2 no longer receives RHS3/RHS2 market-direction features directly. The direction authority is F1. F2's own anticipation is order-flow anticipation relative to that F1 direction, not independent market-direction forecasting.

## Historical F1 decision tape and training order

F2 feature export accepts `--f1-outputs`, a JSONL tape of previously recorded F1 recommendations. Each row has:

```json
{"available_ms": 1700000000000, "valid_until_ms": 1700000120000, "direction": 1, "confirmed": 1, "human_approved": 1, "valid": 1, "confidence": 0.85}
```

The exporter selects only the latest F1 record available at or before the F2 sample timestamp. It does not read a future record. Expired F1 decisions are marked invalid; stale values are null under the F2 feature freshness rule.

This is historical decision/approval context for supervised F2 dataset construction. It is not a model checkpoint and does not require F1 to be trained before F2. Both individual DNNs remain trainable by the existing common controller.

Example:

```bash
python main.py export-features --function 1 --output f1_features.jsonl
python main.py export-features --function 2 --f1-outputs historical_f1_decisions.jsonl --output f2_features.jsonl
```

These are data-export commands. The first command creates F1 model input features; it does **not** create `historical_f1_decisions.jsonl`. That separate file must contain timestamped historical F1 recommendation/confirmation/human-approval records from the existing decision log or curated labels. The existing dataset split and `main.py train` commands remain unchanged.

## F2-to-F3 release contract

`g1/function_linkage_v19.py` defines a pure release gate. It releases only when all are true:

1. F1 direction is non-neutral, confirmed, human-approved and valid.
2. Actual order flow supports F1 direction.
3. Anticipated subsequent order flow supports F1 direction.
4. Bid/ask placement safety passes.
5. Required data is ready.

The gate consumes these condition results; it does not invent their calculations. It is an interface contract until the outstanding LHS anticipation and placement calculations and F2 output heads are completed.

## Boundaries and outstanding dependencies

This release does not implement new RHS indicators, full candle-pattern prediction/confirmation, LHS future-flow prediction, side-specific reach/fill probabilities, safe-distance formulas, live placement, or broker integration.

The existing ingestion engine is configured for MNQ only. Although the F1 requirements specify ES/RTY/YM and optional NQ contextual inputs, the current reader discards non-MNQ rows. Multi-symbol RHS ingestion remains a later dependency task; V19 does not claim those symbols are operationally linked.

F3-F7 feature registry entries, training implementation, and higher-level interfaces are preserved.
