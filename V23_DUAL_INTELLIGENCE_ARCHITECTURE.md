# V23/V24 foundation-package architecture

## Current status

V24 uses public decision-package fields from the pretrained Kronos and
TickSSM 3 adapters as its active package inputs. It additionally injects
namespaced RHS1/Kronos and LHS5/TickSSM package fields into F6 and F7, while
preserving their existing package-feature connections.
Raw OHLCV and tick observations remain available only to their respective
adapters. Neither adapter's hidden representation is shared with the
individual-function models.

The existing individual and higher-order structure is retained:

- Seven independent F1-F7 research DNNs
- Six Function-RL adjacent pairs: F1-F2 through F6-F7
- Two MARL agents: entry and exit, with F7 included in exit observations
- One V14 master training invocation

MARL owns the final trade/no-trade decision. V23 validates and routes model
packages; it does not make an independent trading decision.

## Data flow and boundaries

```mermaid
flowchart LR
  OHLCV[Raw OHLCV] --> K[Kronos pretrained adapter]
  TICKS[Raw tick observations] --> T[TickSSM 3 pretrained adapter]
  K --> KP[Kronos public decision package]
  T --> TP[TickSSM public decision package]
  KP --> F1[F1 market diagnosis]
  TP --> F2[F2 order-flow intelligence]
  KP --> F3[F3 position management]
  TP --> F3
  KP --> F4[F4 inverse movement and restoration]
  TP --> F4
  KP --> F5[F5 renewed position management]
  TP --> F5
  KP --> F6[F6 closure]
  TP --> F6
  KP -. RHS1 alias .-> F6
  TP -. LHS5 alias .-> F6
  KP --> F7[F7 inter-functional coordination]
  TP --> F7
  KP -. RHS1 alias .-> F7
  TP -. LHS5 alias .-> F7
  F1 --> FRL[Function RL: six pairings]
  F2 --> FRL
  F3 --> FRL
  F4 --> FRL
  F5 --> FRL
  F6 --> FRL
  F7 --> FRL
  FRL --> MARL[MARL: entry/exit and final trade/no-trade]
```

`config/features_v24.json` defines package fields and the two explicit
dependency aliases. F1 uses Kronos; F2 uses TickSSM 3; F3-F7 use both public
packages. F6 and F7 also receive RHS1/Kronos and LHS5/TickSSM aliases. No
other LHS/RHS dependency layers are introduced.
Model packages must match on symbol, timestamp, and horizon and pass validity
checks before feature extraction.

Actual trade and execution records remain separate realized evidence for
position-management and learning tasks; they are not substituted by forecast
packages. No LHS/RHS calculations beyond the explicitly named RHS1/LHS5
package aliases are introduced.

## Integrated training

`train_master_v14.py` remains the integrated downstream training entry point.
The controller trains the seven DNNs, six pair agents, and two MARL agents in
coordinated cycles. Each model retains its own objective and training data.
This is integrated orchestration, not automatic gradient flow or automatic
MARL-to-Function-RL-to-individual feedback.

Function-RL and MARL training still requires externally produced causal
trajectories. The trajectory generator's exit observation now includes F7,
so both MARL groups cover F1-F7. The outer MARL action mapping and reward remain
the supplied trajectory contract; no profitability claim is implied.

## Pretrained package contracts

Kronos public packages include direction, confidence, expected return,
volatility, uncertainty, validity, and (where emitted) an expected price
range. TickSSM 3 packages include direction, confidence, expected return,
volatility, uncertainty, validity, and (where emitted) predicted order-flow
imbalance and jump probability.

The new persistent output adapters are small affine calibrators trained from
realized forecast-target JSONL using `main.py train-foundation-adapter`.
They are applied when `adapter_checkpoint` is configured, but foundation
adapter training is not yet a V14 controller phase. They do not update
pretrained backbone weights. The example adapters currently use a configured
confidence placeholder. A
pretrained checkpoint does not by itself provide calibration for the target
instrument, horizon, or trading policy. Validate package outputs and calibrate
confidence independently before relying on them.

## Commands

`main.py train-foundation-adapter` fits one model/symbol/horizon output adapter
from chronological train and validation files. `main.py v23-predict` emits
one adapter package. Store time series as JSONL,
then use `main.py export-features` to align packages and emit one function's
feature rows. F1 only needs Kronos; F2 only needs TickSSM 3; F3-F7 need both.
`main.py v23-route-packages` validates and routes a matched pair without
deciding whether to trade.

The old `backfill`/`live` LHS-RHS pipeline remains for compatibility and is not
part of the V24 inference or training path. The earlier V23-only arbitration
policy and V22 LHS/RHS feature-library contracts are not part of the current
decision path. The V13-V22 release documents remain historical.
V22 F4/F5 assessment commands are retained with `legacy-` prefixes and still
require their old LHS/RHS snapshot contract; they are not the V24 package-input
path. V24 changes the first-order DNN feature source; it does not yet port the
V22 F3-F5 assessment algorithms to package-only runtime contracts. F6/F7 remain
research DNN baselines, not complete closure/inter-functional intelligence
implementations.
