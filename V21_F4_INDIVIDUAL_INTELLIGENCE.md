# V21 F4 Individual Intelligence

## Purpose
Append F4.1 inverse-movement anticipation, F4.2 independent aggression/exposure assessment, and F4.3 original-direction rejoinder assessment to V20. F4 reads only canonical LHS/RHS dependency layers and actual RHS1/LHS5 trade records. It does not consume any F1/F2/F3 model output or decision payload.

## Functional responsibilities
1. **F4.1:** Compare original-direction-oriented LHS2 flow pressure with inverse RHS4 candle displacement; distinguish concurrent, flow-only, candle-only, conflicting and unknown conditions. Use history only when causal dependency history is supplied.
2. **F4.2:** Produce separate, explicitly uncalibrated bid/ask aggression proxies from aggressive volume and opposite-side depth. Read P1/P2 and pressure dynamics only when canonical LHS2 outputs exist. Evaluate actual exposure only from RHS1/LHS5 records.
3. **F4.3:** Read original mandate direction from RHS1 actual trade record. Assess actual flow alignment, F4-native trajectory extrapolation from LHS2 history, RHS candle/structure rejoinder and remaining RHS2 potential. It never consumes F2's model output.

## Current dependency coverage
The F4 registry expands from 8 to 45 fields. All 45 are direct LHS1-LHS4/RHS5-RHS2 paths supported by the existing V20 Engine emit contract. Eight original F4 features remain the prefix. There are no `source_function` inputs.

The 288-item candidate parameter library is retained as a requirements backlog; it is not 288 active producers or model inputs. P1/P2, complete MBO, calibrated aggression, structural reversal, remaining directional potential and typed RHS1/LHS5 records remain incomplete. The assessment module fails closed to `UNKNOWN` when required dependencies are missing, stale or invalid.

## Model and training compatibility
The existing F4 scalar DNN is retained inside the shared seven-DNN, six-pair and two-MARL training architecture. With 45 features and 45 missing indicators, its input width is 90 and its current 32-hidden-unit architecture has 2,945 trainable parameters. The shared trainer, backend, optimizer, loss implementation, controller and Function RL/MARL interfaces are unchanged. F4 datasets must be regenerated to 45 feature values before retraining. The shared scalar head does not constitute three separate learned output heads; F4.1/F4.2/F4.3 structured assessments are emitted by the deterministic individual-intelligence module until separately supervised targets are defined.

## Calling the assessment
```python
from g1.f4_intelligence_v21 import assess_f4_from_engine
result = assess_f4_from_engine(
    engine, asof_ms=decision_timestamp_ms,
    rhs1_trade_record=actual_trade_record,
    lhs5_execution_record=actual_execution_record,
    dependency_history=causal_layer_history,
)
```

`rhs1_trade_record` and `lhs5_execution_record` are actual dependency records, not function outputs. The call produces assessment values only; it does not submit/modify orders or authorize a new entry.
