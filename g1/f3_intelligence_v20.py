"""V20 F3 individual-intelligence contract and position-relative territory helpers.

This module does not implement missing LHS/RHS calculations, broker execution,
or a new trainer. It validates the F3 specification and evaluates only the
position-relative coordinate once dependency-produced boundaries are supplied.
"""
from __future__ import annotations

import json
import math
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "config" / "f3_intelligence_specification.json"
VALID_LAYERS = {"LHS1", "LHS2", "LHS3", "LHS4", "RHS5", "RHS4", "RHS3", "RHS2"}
V19_F1_FEATURES_SHA256 = "901f67687931b66af0383ac6a2c8f905f59302197838b3d99144e0391949e7d0"
V19_F2_FEATURES_SHA256 = "793c7b5e473f44cc7571ad87ac99987fa3207a938275fce3a266684cbc441571"
V19_F3_PREFIX_SHA256 = "975285d596de6784267f3e1d7f362444510005711d77ed75d743f5b0447a00c7"

def _canonical_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def load_f3_spec(path=SPEC_PATH):
    return json.loads(Path(path).read_text())


def _finite(value, name):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def position_relative_balance(entry_price, current_price, position_direction):
    """Return B, positive when favourable and negative when adverse."""
    entry = _finite(entry_price, "entry_price")
    current = _finite(current_price, "current_price")
    if entry <= 0 or current <= 0:
        raise ValueError("entry_price and current_price must be positive")
    if isinstance(position_direction, bool) or position_direction not in (-1, 1):
        raise ValueError("position_direction must be +1 (long) or -1 (short)")
    return float(position_direction) * (current - entry)


def evaluate_f3_territory(*, entry_price, current_price, position_direction,
                          sl_permissible_adverse_range, tp_permissible_positive_range,
                          tick_size=0.25):
    """Classify balance territory against dependency-supplied nonnegative ranges.

    This is a geometric boundary helper only. LHS2/LHS3 must still decide whether
    inverse order flow is permissible for SL; RHS3/RHS2 and LHS2/LHS3 must still
    decide whether TP candle extension and target execution remain permissible.
    """
    sl_range = _finite(sl_permissible_adverse_range, "sl_permissible_adverse_range")
    tp_range = _finite(tp_permissible_positive_range, "tp_permissible_positive_range")
    tick = _finite(tick_size, "tick_size")
    if sl_range < 0 or tp_range < 0 or tick <= 0:
        raise ValueError("SL/TP ranges must be nonnegative and tick_size must be positive")
    balance = position_relative_balance(entry_price, current_price, position_direction)
    zero = abs(balance) <= tick * 1e-9
    if zero:
        territory = "ZERO_BOUNDARY"
    elif balance < 0:
        territory = "SL_NEGATIVE_TERRITORY" if balance >= -sl_range else "SL_RANGE_BREACHED"
    else:
        territory = "TP_POSITIVE_TERRITORY" if balance <= tp_range else "TP_RANGE_BREACHED"
    direction = int(position_direction)
    sl_boundary_price = float(entry_price) - direction * sl_range
    tp_boundary_price = float(entry_price) + direction * tp_range
    return {
        "directional_balance": balance,
        "territory": territory,
        "zero_boundary_active": zero,
        "sl_territory_active": territory == "SL_NEGATIVE_TERRITORY",
        "tp_territory_active": territory == "TP_POSITIVE_TERRITORY",
        "sl_price_boundary_breached": territory == "SL_RANGE_BREACHED",
        "tp_price_boundary_breached": territory == "TP_RANGE_BREACHED",
        "sl_boundary_price": sl_boundary_price,
        "tp_boundary_price": tp_boundary_price,
        "sl_permissible_adverse_range": sl_range,
        "tp_permissible_positive_range": tp_range,
        "note": "Price-territory classification only; order-flow/candlestick validity and actual order execution are separate required checks."
    }


def audit_f3_v20(registry=None, spec=None):
    """Validate additive F3 registry/spec boundaries without importing trainer code."""
    registry = registry or json.loads((ROOT / "config" / "features.json").read_text())
    spec = spec or load_f3_spec()
    if spec.get("release") != "V20" or spec.get("function") != "F3":
        raise ValueError("wrong F3 specification release/function")
    if set(registry) != {f"F{i}" for i in range(1, 8)}:
        raise ValueError("registry must retain exactly F1-F7")
    if spec["change_policy"].get("F1_feature_registry_unchanged") is not True or spec["change_policy"].get("F2_feature_registry_unchanged") is not True:
        raise ValueError("F1/F2 registry must remain unchanged")
    if _canonical_hash(registry["F1"]) != V19_F1_FEATURES_SHA256:
        raise ValueError("F1 feature list differs from the V19 baseline")
    if _canonical_hash(registry["F2"]) != V19_F2_FEATURES_SHA256:
        raise ValueError("F2 feature list differs from the V19 baseline")
    if _canonical_hash(registry["F3"][:10]) != V19_F3_PREFIX_SHA256:
        raise ValueError("the original 10 F3 features are not preserved as the V19 prefix")
    if len(registry["F3"]) != spec["model_feature_registry"]["total_F3_features"]:
        raise ValueError("F3 feature count does not match V20 specification")
    if len(registry["F3"]) - spec["model_feature_registry"]["existing_features_preserved"] != spec["model_feature_registry"]["appended_current_dependency_features"]:
        raise ValueError("F3 appended feature count does not match V20 specification")
    if any("source_function" in row for row in registry["F3"]):
        raise ValueError("F3 individual-intelligence registry must not add direct F1/F2 feature links")
    for row in registry["F3"]:
        if row.get("layer") not in VALID_LAYERS:
            raise ValueError(f"unsupported dependency layer in F3 registry: {row.get('layer')}")
    names = [row["name"] for row in registry["F3"]]
    if len(names) != len(set(names)):
        raise ValueError("duplicate F3 feature names")
    functions = [row["id"] for row in spec["functional_responsibilities"]]
    if functions != ["F3.1", "F3.2", "F3.3"]:
        raise ValueError("F3 must have exactly the three specified individual functions")
    parameters = spec["parameter_registry"]
    parameter_names = [row["name"] for row in parameters]
    if len(parameter_names) != len(set(parameter_names)):
        raise ValueError("duplicate F3 parameter names")
    if spec["shared_training_integration"].get("shared_controller") != "train_master_v14.py":
        raise ValueError("shared training controller changed")
    if spec["shared_training_integration"].get("shared_backend") != "v14_backend.py":
        raise ValueError("shared training backend changed")
    if spec["shared_training_integration"].get("new_trainer") is not False:
        raise ValueError("V20 must not add a separate trainer")
    if spec["shared_training_integration"].get("Function_RL_changed") or spec["shared_training_integration"].get("MARL_changed"):
        raise ValueError("Function RL/MARL must remain unchanged")
    return {
        "release": "V20",
        "F3_feature_count": len(registry["F3"]),
        "F3_appended_features": spec["model_feature_registry"]["appended_current_dependency_features"],
        "F3_functions": functions,
        "F3_parameters": len(parameters),
        "F1_F2_registry_unchanged": True,
        "V19_F3_prefix_preserved": True,
        "direct_F1_F2_features": False,
        "shared_training_files_changed": False,
        "dependency_calculations_implemented": False,
        "audit": "passed"
    }
