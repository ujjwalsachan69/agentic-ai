"""V19 additive F1/F2 feature-linkage contracts; does not alter model training."""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINKAGE_PATH = ROOT / "config" / "function_linkages_v19.json"


def load_linkage_config(path=LINKAGE_PATH):
    return json.loads(Path(path).read_text())


def _flag(value, name):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    raise ValueError(f"F1 output {name} must be boolean or 0/1")


def read_f1_output_tape(path):
    """Read historical/human-reviewed F1 outputs for second-order Function RL pair reconstruction only.

    One JSON object per line. Required fields: available_ms, valid_until_ms,
    direction (-1/0/1), confirmed, human_approved, valid and confidence [0,1].
    The tape is not an F2 individual-intelligence input; it is retained only for higher-order pair reconstruction.
    """
    records = []
    previous = -1
    with Path(path).open() as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            required = {
                "available_ms", "valid_until_ms", "direction", "confirmed",
                "human_approved", "valid", "confidence",
            }
            missing = required - set(row)
            if missing:
                raise ValueError(f"F1 output line {line_no}: missing {sorted(missing)}")
            available = row["available_ms"]
            expiry = row["valid_until_ms"]
            if type(available) is not int or type(expiry) is not int or available < 0 or expiry < available:
                raise ValueError(f"F1 output line {line_no}: invalid timestamps")
            if available <= previous:
                raise ValueError("F1 output tape must have unique, strictly increasing available_ms")
            previous = available
            direction = row["direction"]
            if isinstance(direction, bool) or direction not in (-1, 0, 1):
                raise ValueError(f"F1 output line {line_no}: direction must be -1, 0 or 1")
            confidence = float(row["confidence"])
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError(f"F1 output line {line_no}: confidence outside [0,1]")
            payload = {
                "direction": float(direction),
                "confirmed": float(_flag(row["confirmed"], "confirmed")),
                "human_approved": float(_flag(row["human_approved"], "human_approved")),
                "valid": float(_flag(row["valid"], "valid")),
                "confidence": confidence,
            }
            records.append({"available_ms": available, "valid_until_ms": expiry, "payload": payload})
    if not records:
        raise ValueError("F1 output tape is empty")
    return records


def f1_snapshot_at(records, asof_ms):
    """Return latest F1 decision available at as-of time; never select a future record."""
    times = [r["available_ms"] for r in records]
    index = bisect.bisect_right(times, int(asof_ms)) - 1
    if index < 0:
        return None
    r = records[index]
    payload = dict(r["payload"])
    if int(asof_ms) > r["valid_until_ms"]:
        payload["valid"] = 0.0
    return {
        "available_ms": r["available_ms"],
        "valid_until_ms": r["valid_until_ms"],
        "payload": payload,
    }


def validate_v19_linkages(registry, linkage=None):
    """Validate V22 first-order dependency boundaries; pair edges are higher-order only."""
    linkage = linkage or load_linkage_config()
    f1_layers = {x["layer"] for x in registry["F1"] if "layer" in x}
    f2_layers = {x["layer"] for x in registry["F2"] if "layer" in x}
    f1_sources = [x for x in registry["F1"] if "source_function" in x]
    f2_sources = [x for x in registry["F2"] if "source_function" in x]
    if f1_layers != {"RHS5", "RHS4", "RHS3", "RHS2"} or f1_sources:
        raise ValueError("F1 must consume RHS5-RHS2 only")
    if f2_layers != {"LHS1", "LHS2", "LHS3", "LHS4"} or f2_sources:
        raise ValueError("F2 must consume LHS1-LHS4 only; no direct F1 outputs or RHS market inputs")
    edges = linkage.get("function_edges", [])
    if any(e.get("scope") != "second_order_function_rl_only" for e in edges if str(e.get("from","")).startswith("F") or str(e.get("to","")).startswith("F")):
        raise ValueError("function-to-function edges must be scoped to second-order Function RL")
    if linkage.get("training", {}).get("controller_changed") is not False:
        raise ValueError("existing master controller must remain unchanged")
    if linkage.get("training", {}).get("training_order_changed") is not False:
        raise ValueError("existing training order must remain unchanged")
    return {"F1_layers": sorted(f1_layers), "F2_layers": sorted(f2_layers),
            "F1_direct_inputs": 0, "F2_direct_function_inputs": 0,
            "F1_F2_pair_scope": "second_order_function_rl_only",
            "training_controller_changed": False, "training_order_changed": False}

def f2_release_decision(*, f1_direction, f1_confirmed, f1_human_approved,
                        f1_valid, actual_orderflow_aligned,
                        anticipated_orderflow_aligned, placement_safe,
                        data_ready=True):
    """Apply a historical/pair-level F2 release reconstruction contract; not an individual F2 dependency or feature calculation.

    Alignment and placement values must be produced by the later F2 dependency/model
    implementation. This gate prevents a handoff unless every condition is true.
    """
    if isinstance(f1_direction, bool) or f1_direction not in (-1, 0, 1):
        raise ValueError("F1 direction must be -1, 0 or 1")
    conditions = {
        "f1_mandate_valid_and_approved": (
            f1_direction in (-1, 1)
            and bool(_flag(f1_confirmed, "confirmed"))
            and bool(_flag(f1_human_approved, "human_approved"))
            and bool(_flag(f1_valid, "valid"))
        ),
        "actual_orderflow_aligned": bool(_flag(actual_orderflow_aligned, "actual_orderflow_aligned")),
        "anticipated_orderflow_aligned": bool(_flag(anticipated_orderflow_aligned, "anticipated_orderflow_aligned")),
        "placement_safe": bool(_flag(placement_safe, "placement_safe")),
        "data_ready": bool(_flag(data_ready, "data_ready")),
    }
    release = all(conditions.values())
    return {
        "status": "RELEASE_TO_F3" if release else "HOLD",
        "release_to_f3": release,
        "governing_direction": int(f1_direction) if f1_direction in (-1, 1) else 0,
        "conditions": conditions,
        "failed_conditions": [name for name, passed in conditions.items() if not passed],
    }


def audit():
    registry = json.loads((ROOT / "config" / "features.json").read_text())
    linkage = load_linkage_config()
    result = validate_v19_linkages(registry, linkage)
    result["function_pair_edges_are_second_order_only"] = True
    result["F1_to_F2_individual_feature_tape_used"] = False
    return result
