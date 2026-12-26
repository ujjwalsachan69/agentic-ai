# V20: F3 Individual Intelligence Extension

## Purpose

V20 appends the F3 individual-intelligence contract to the V19 package. F3 has exactly three internal responsibilities:

1. **F3.1: Trade registration.** Register actual fills, trade direction, entry price, live net position, remaining quantity and active order state.
2. **F3.2: SL management.** Manage protection only in the negative position-relative territory. LHS order flow has priority for the permissible inverse-flow and adverse-price range.
3. **F3.3: TP management.** Manage the opposite-side target order only in the positive position-relative territory. RHS one-minute candle structure has priority for permissible favourable extension; LHS order flow supports target execution but cannot independently enlarge the candle range.

## Position-relative territory

`f3_directional_balance = f3_position_direction * (f3_current_ltp - f3_entry_price)`.

- `-R_SL <= B < 0`: SL territory, order-flow-led.
- `B = 0`: actual entry reference.
- `0 < B <= R_TP`: TP territory, one-minute-candlestick-led.

`R_SL` is the permissible adverse range produced by the LHS dependency chain. `R_TP` is the permissible positive extension represented by RHS2 from the RHS5→RHS4→RHS3→RHS2 chain and the F1-governed anticipated range. F3 does not consume a direct F1 or F2 model feature.

## Pipeline integration

The generic V19 pipeline already exports features for functions F1–F7 from `config/features.json`. V20 therefore appends 33 currently available LHS/RHS fields to the existing 10 F3 fields, giving F3 43 registered features. The existing `Engine.features()` and `export_features()` paths handle F3 through `--function 3`; no new exporter or trainer is introduced. The existing default F3 triggers are LHS4 and RHS2, so F3 snapshots are emitted after each completed LHS dependency-chain update and each completed RHS dependency-chain update. Existing freshness rules remain in force.

The current market feature registry supports LHS1–LHS4 and RHS5–RHS2. RHS1 actual trade records and LHS5 order/fill records are not available as feature-registry sources in V19. V20 defines their required F3.1 runtime/ledger contract, but does not pretend that these values are already present in the DNN feature vector. Their ledger/runtime join remains a required integration task for full F3 trade-state data.

Parameters that require new LHS2/LHS3/RHS4/RHS3/RHS2 calculations are fully named in `config/f3_intelligence_specification.json` but are not inserted as all-null placeholder DNN inputs. They should be added to the feature registry only when their dependency calculations are actually implemented.

## Training preservation

No shared training file is modified. The existing common controller and backend remain `train_master_v14.py` and `v14_backend.py`. The feature width for F3 follows its registry entry, exactly as for the other individual DNNs. No new trainer, optimizer, loss, training order, Function RL model, MARL model, reward or interface is added.

## What is implemented versus pending

Implemented in V20:
- F3.1/F3.2/F3.3 responsibility and parameter contract;
- F3-specific feature-registry expansion using fields emitted by the current pipeline;
- a position-relative balance/territory helper for long and short positions;
- F3 specification audit and tests.

Still pending by design:
- exact P1/P2 sample semantics and LHS2 formulas;
- numerical LHS3 permissible inverse-flow and SL safe-distance rules;
- RHS4 candle-body/wick/range/momentum calculations and confirmed swing rules;
- RHS3 continuation/rejection/exhaustion conditions;
- RHS2 F1-governed anticipated positive-range field;
- RHS1/LHS5 actual trade/order ledger routing into F3.1 runtime context;
- full F3 decision assembly and real-market validation.

No F4 behavior is specified or implemented here.

## Verification

```bash
python check_v20_f3.py
python main.py check
python -m pytest -q
python check_v14_wiring.py
```

The checks validate source integrity, schema, feature boundaries and synthetic territory calculations. They do not validate real market data, real fills, trading performance or profitability.
