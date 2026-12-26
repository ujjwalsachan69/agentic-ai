"""V11 architecture contract; research only, not wired into V10 execution."""
from dataclasses import dataclass
from typing import Mapping

ELIGIBLE_LAYERS = ("LHS1","LHS2","LHS3","LHS4","RHS5","RHS4","RHS3","RHS2")
PAIRS = tuple((i,i+1) for i in range(1,7))
ENTRY = (1,2,3)
EXIT = (4,5,6)

@dataclass(frozen=True)
class Feature:
    name: str
    layer: str
    available_ms: int
    value: object

@dataclass(frozen=True)
class Decision:
    function: int
    trade_id: str
    decision_id: str
    timestamp_ms: int
    value: object

def select_features(registry: Mapping[int, tuple[str,...]], function: int,
                    observations: Mapping[str, Feature], as_of_ms: int):
    if function not in range(1,8): raise ValueError("invalid function")
    selected = {}
    for name in registry[function]:
        f = observations[name]
        if f.name != name or f.layer not in ELIGIBLE_LAYERS:
            raise ValueError(f"ineligible feature {name}")
        if f.available_ms > as_of_ms: raise ValueError(f"future feature {name}")
        selected[name] = f.value
    return selected

def decision_group(records, functions, trade_id, as_of_ms):
    if tuple(functions) not in PAIRS + (ENTRY, EXIT):
        raise ValueError("invalid decision group")
    if any(r.trade_id != trade_id or r.timestamp_ms > as_of_ms for r in records):
        raise ValueError("invalid trade or future decision")
    if any(r.function not in functions for r in records):
        raise ValueError("unrelated function")
    latest = {f: None for f in functions}
    for r in records:
        if latest[r.function] is None or r.timestamp_ms > latest[r.function].timestamp_ms:
            latest[r.function] = r
    if any(r is None for r in latest.values()): raise ValueError("incomplete decision group")
    return tuple(latest[f] for f in functions)

def marl_groups(records, trade_id, entry_as_of_ms, exit_as_of_ms):
    return (decision_group([r for r in records if r.function in ENTRY and r.timestamp_ms <= entry_as_of_ms],
                           ENTRY, trade_id, entry_as_of_ms),
            decision_group([r for r in records if r.function in EXIT and r.timestamp_ms <= exit_as_of_ms],
                           EXIT, trade_id, exit_as_of_ms))
