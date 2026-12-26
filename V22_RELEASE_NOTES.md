# Generation 1 V22 — cumulative dependency architecture, F4 and F5 individual intelligence

## Release purpose

V22 uses V21 as its source baseline. It corrects first-order dependency inheritance for F1–F5, completes the remaining F4 dependency/record mapping, and replaces the generic F5 individual-intelligence definition with the renewed SL/TP and reduced variable target-quantity responsibilities.

The V14 integrated training controller, shared backend, training schedule, Function RL and MARL implementations are preserved.

## Governing first-order dependency architecture

| Function | First-order dependency scope | Cumulative rule |
|---|---|---|
| F1 | RHS5, RHS4, RHS3, RHS2 | RHS-only diagnosis/forecast dependencies |
| F2 | LHS1, LHS2, LHS3, LHS4 | LHS-only order-flow/placement dependencies; LHS5 actual order records only where required |
| F3 | F1 RHS + F2 LHS + F3 additions | Cumulative canonical dependencies |
| F4 | F1–F3 cumulative canonical dependencies + F4 additions | Cumulative canonical dependencies |
| F5 | F1–F4 cumulative canonical dependencies + F5 additions | Cumulative canonical dependencies |

RHS1 is actual trade-level record context; LHS5 is actual decision/execution record context. Both are separate record inputs where required, not ordinary numerical market feature vectors.

A function may reuse canonical values and partial calculations from any applicable LHS/RHS dependency. It must not consume another individual function's model prediction, final decision, approval, authorization or release. Functional pairings are second-order Function RL; MARL is third-order outer trade/no-trade coordination.

## F4 individual intelligence

- F4.1 — inverse-movement anticipation using inverse order-flow and inverse candle-flow evidence, concurrence/divergence, persistence and trajectory.
- F4.2 — separate bid-side and ask-side aggression assessment, P1/P2 pressure dynamics, aggression transition and actual exposure context.
- F4.3 — restoration of the original trade-side direction using actual and anticipated flow alignment, candle/structure context and remaining directional potential; continuation/fresh-entry eligibility is assessment only.

F4's cumulative feature registry has 59 active emitted dependency features. The F4 requirement library contains 288 candidate parameter references. F4 assessment logic is in `g1/f4_intelligence_v22.py` and does not consume F1/F2/F3 model outputs or decisions.

## F5 individual intelligence

- F5.1 — renewed adverse order-flow-led SL management from the renewed actual position/entry reference.
- F5.2 — renewed supportive order-flow-led TP management. One-minute candle structure and remaining RHS directional potential constrain/contextualize the target; order flow is the primary TP generator.
- F5.3 — variable reduced target-side quantity. When a target is proposed, quantity must be strictly below original initial position quantity and not exceed actual remaining position quantity. Actual contract increment and dependency-produced quantity proposal are mandatory; absent values return UNKNOWN.

F5 inherits all canonical dependencies of F1–F4 and adds 144 F5-specific requirements. Its cumulative requirement map contains 1,134 inherited canonical requirements and 144 additional F5 requirements (1,278 rows total). The feature registry remains 59 active currently emitted dependency features; the 144 requirements are not all active feature columns.

F5 assessment logic is in `g1/f5_intelligence_v22.py`. It consumes canonical dependency records plus actual RHS1 trade and LHS5 execution records only. It does not consume F1–F4 model outputs or decisions and does not submit broker orders.

## Feature registry and shared model trainer

| Model | Active features | Encoded width (feature + missingness mask) | DNN trainable parameters |
|---|---:|---:|---:|
| F1 | 22 | 44 | 1,473 |
| F2 | 34 | 68 | 2,241 |
| F3 | 56 | 112 | 3,649 |
| F4 | 59 | 118 | 3,841 |
| F5 | 59 | 118 | 3,841 |
| F6 | 8 | 16 | 577 |
| F7 | 8 | 16 | 577 |

The DNNs remain on the existing shared backend architecture (`Linear(2*n, 32) → ReLU → Linear(32, 1)`). V22 does not introduce separate trainers or change the V14 master schedule. The single V14 master training entry point continues to orchestrate seven individual DNNs, six Function RL pairs and two MARL agents.

Because feature dimensions changed for F1–F5, old checkpoints whose input dimensions differ are not automatically compatible. Regenerate causal feature datasets and retrain through the same integrated V14 master process. No real historical-data training is claimed in this release.

## Files added or updated

- `config/dependency_inheritance_v22.json` — first-order inheritance and separation rules.
- `config/features.json` — F1–F5 canonical feature scopes, cumulative inheritance, no `source_function` model-output fields.
- `config/function_linkages_v19.json` — dependency edges are first-order LHS/RHS; function edges are second-order Function RL only; MARL remains third-order.
- `config/f5_intelligence_specification.json` — F5.1/F5.2/F5.3, full cumulative inheritance and 144 additional dependency requirements.
- `g1/f4_intelligence_v22.py` — corrected F4 assessment interface and dependency/record handling.
- `g1/f5_intelligence_v22.py` — new renewed SL/TP and variable target-quantity intelligence.
- `g1/f3_intelligence_v22.py` — compatibility/audit wrapper for F3's existing territory intelligence.
- `g1/v22_architecture.py` — inheritance, linkage, MARL and shared-training integrity checks.
- V22 LHS/RHS dependency-register READMEs — retired in V24 because their feature-library model is no longer current.
- `V22_F1_F4_FUNCTION_DEPENDENCY_PARAMETER_MAP.csv` and `V22_F5_CUMULATIVE_DEPENDENCY_REQUIREMENT_MAP.csv` — parameter-level maps.

## Verification performed

- Full test suite: 50 tests passed.
- `main.py check`: passed; V16 source-integrity check and V22 architecture/F3/F4/F5 audits passed.
- `train_master_v14.py --self-test`: passed warm-up, joint schedule, DNN freeze, checkpoint and resume smoke test.
- Shared training protected files: 13 SHA-256 entries verified unchanged against the V21 baseline.
- V22 archive CRC and fresh extraction are checked during packaging.

## Deferred / not claimed

- All proposed LHS/RHS dependency producers are not implemented. The maps distinguish existing, partial and missing calculations.
- P1/P2 definitions, calibrated thresholds and some aggression/pressure/probability calculations remain open.
- Typed RHS1 trade and LHS5 execution schemas and real-feed joins remain incomplete.
- PyArrow is unavailable in the current verification environment; real Parquet ingestion/replay was not validated.
- No broker integration, real market-data training or profitability validation is claimed.
