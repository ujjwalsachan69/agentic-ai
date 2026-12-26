# Generation 1 V21 — F4 Individual Intelligence

## Change scope
- V20 preserved as the base.
- F4 feature registry expanded from 8 to 45 dependency-only fields; the original 8 remain the prefix.
- Added `g1/f4_intelligence_v21.py` with F4.1 inverse movement, F4.2 independent bid/ask aggression and exposure assessment, F4.3 original-direction rejoinder assessment.
- Added F4 specification and 288 candidate dependency requirement library.
- Added F4 audit and tests.
- `main.py check` now includes the V21 F4 audit.

## Explicit non-changes
- `v14_backend.py`, `train_master_v14.py`, `g1/training.py`, `g1/individual_loss_v17.py`, `g1/feedback_v17.py`, Function RL configuration/implementation and MARL configuration/implementation are unchanged.
- No F4 feature consumes F1/F2/F3 model outputs or decision payloads.
- No direct function linkages have been added to the individual-intelligence registry.

## Model input size
45 registered features + 45 missing indicators = 90 DNN inputs. The unchanged shared scalar DNN with 32 hidden units has 2,945 trainable parameters for F4. Regenerate F4 datasets to 45 features before training. Existing F4 dataset rows are not bundled and have not been regenerated.

## Important implementation boundary
F4 assessments are structured individual-intelligence outputs. Missing P1/P2, calibrated aggression, RHS3 static auction states, RHS2 remaining potential, and typed RHS1/LHS5 records yield partial/unknown states. This release does not claim those dependency producers are implemented. The DNN retains the existing scalar head; three separate learned heads would require a separately approved backend change and are not introduced here. No live broker execution is implemented.

## Commands
`python check_v21_f4.py`
`python -m unittest discover -s tests -v`
`python main.py check`

### Structured F4 assessment command
Create a JSON snapshot with `asof_ms`, `dependency_records` keyed only by LHS1-LHS4/RHS5-RHS2, and optional actual `rhs1_trade_record`, `lhs5_execution_record`, `dependency_history`, and thresholds/config. Run:

`python main.py f4-assess --snapshot f4_snapshot.json --output f4_assessment.json`

The command evaluates the three individual F4 assessments from dependency values. It does not use F1/F2/F3 model outputs and does not submit or authorize orders.
