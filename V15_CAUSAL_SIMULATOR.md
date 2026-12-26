# V15 causal trajectory generator and historical market simulator

V15 is additive. V13 ingestion, feature registry, ledger and V14 trainer/backend are unchanged. It generates offline trajectories for the existing eight higher-level models. It is not a live broker, exchange matching engine, queue-position simulator, or on-policy PPO implementation.

## Input contracts

One session per quote CSV and signal JSONL. Paths are relative to the working directory. Example configuration: `config/trajectory_v15.example.json` (placeholder paths, not market data).

Quote CSV columns: `available_ms,bid,ask`. Use actual availability timestamps, not candle-open timestamps. Each timestamp must be unique and strictly increasing; bid and ask must be positive, uncrossed and on the tick grid. Quotes can be exported from historical LHS1 bid/ask snapshots after filtering to the intended instrument and session. Do not use OHLC candle closes as executable bid/ask quotes. No automatic Parquet extraction is included.

Signal JSONL: one record per decision timestamp matching a nonterminal quote exactly:

```json
{"ts_ms":1000,"trained_through_ms":999,"model_version":"dnn-walkforward-1","behavior_version":"logged-policy-1","dnn":{"F1":0.1,"F2":0.2,"F3":0.3,"F4":0.4,"F5":0.5,"F6":0.6,"F7":0.7},"actions":{"F1-F2":1,"F2-F3":0,"F3-F4":0,"F4-F5":0,"F5-F6":0,"F6-F7":0,"entry":1,"exit":0}}
```

DNN values are seven scalar function outputs from existing V14 DNNs or historically logged function decisions. `trained_through_ms` must be the latest data/label time used to train or select the producing models and behavior policy, strictly before the decision. Use walk-forward/cross-fitted predictions for training sessions; in-sample predictions are not causal merely because their input features are timestamped. The generator checks declared timestamps and version strings, not the actual training history. Action proposals must come from a documented frozen behavior policy or logged decisions. No automatic inference/export from the V13 ledger or V14 checkpoints is provided; the user must supply these records. No hardcoded trading strategy is invented.

Pair action codes: 0 hold, 1 buy proposal, 2 sell proposal. Entry and exit MARL: 0 deny/hold, 1 permit entry or request exit. Majority of six pair proposals determines direction (ties mean no entry), entry gates opening, exit gates closing. No reversal in one step. This is a provisional arbitration rule, not a verified economic mapping of the seven function semantics. F7 contributes through F6-F7 only; entry sees F1-F3 and exit sees F4-F6. Pair agents see adjacent DNN outputs. All agents see the same causal account state: midpoint, spread ticks, signed position, unrealized ticks, seconds since entry, seconds since last fill, marked equity in ticks. DNN scores are passed through unchanged.

## Execution and rewards

Single contract maximum; market orders fill on the first strictly later quote meeting latency, buy at ask and sell at bid, plus adverse slippage. Fixed per-side fees. No same-quote fills, no partial fills, no queue model, no market impact, no order-book depth model. No new decisions while an order is pending. Unfilled terminal orders are canceled; open positions are forcibly liquidated at the last session quote (terminal close ignores latency). Sessions start flat and do not carry positions overnight. No stop/target or portfolio margin model.

At each decision, mark equity at midpoint. Reward is the next marked-equity change including fills and fees, divided by `reward_scale`. Terminal reward includes forced liquidation. Returns are discounted within the session, never across sessions. Every higher-level agent receives the same team return; `advantage=return` is a zero-baseline choice, not a fitted advantage estimate. The existing V14 offline weighted behavior-cloning actor-critic uses this field; it is not PPO or counterfactual credit assignment. Validation/test sessions are replayed using supplied behavior actions, not learned policy rollouts. Test trajectories are produced but V14 backend does not load test.

## Run

```bash
python generate_trajectories_v15.py \
  --config config/trajectory_v15.json \
  --output datasets/trajectories_v15 \
  --backend-base config/backend_v14.json \
  --backend-output config/backend_v15.json

python train_master_v14.py \
  --config config/backend_v15.json \
  --schedule config/master_schedule_v14.json \
  --output runs/master_v15
```

Create the real trajectory config and existing V14 backend config first. DNN train/validation files and registry remain required. Backend patching fills eight trajectory paths, observation/action dimensions and split boundaries; it does not create DNN data. Output must be a new empty directory. Chronological session-level train/validation/test splits and embargo are enforced. No test results are used in training.

Outputs: `F1-F2` through `F6-F7`, `entry`, `exit` folders with train/validation/test JSONL; `decision_audit.jsonl`; `fills.jsonl`; `manifest.json` with input SHA-256 hashes and per-session P&L. The audit records supplied DNN values and eight proposals, not native V13 LHS5/RHS1 ledger rows. No writes to original SQLite ledger.

## Verification limits

Synthetic tests check delayed fills, transaction costs, causal observations, future perturbation, split/provenance rejection, generated backend compatibility and higher-level batch training. Real MNQ replay, policy inference, on-policy rollouts, PPO, and joint feedback from higher levels to DNNs remain unverified or unimplemented. Fixed latency/slippage and fee assumptions must be supplied and stress-tested; the simulator does not establish profitability.
