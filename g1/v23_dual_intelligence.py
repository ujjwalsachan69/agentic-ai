"""Validate and route public foundation-model packages without trading decisions."""

import math
from copy import deepcopy

DIRECTIONS = {"BUY": 1, "SELL": -1, "NO_TRADE": 0}


def _finite_number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def validate_package(package, now_ms=None, allowed_symbols=None):
    """Validate an immutable model package without mutating it."""
    if not isinstance(package, dict):
        raise ValueError("package must be an object")
    required = (
        "model", "symbol", "timestamp", "horizon_seconds", "decision",
        "confidence", "expected_return", "expected_volatility", "uncertainty",
        "valid_until",
    )
    missing = [field for field in required if field not in package]
    if missing:
        raise ValueError("missing package fields: " + ", ".join(missing))

    result = deepcopy(package)
    if not isinstance(result["model"], str) or not result["model"].strip():
        raise ValueError("invalid model")
    if not isinstance(result["symbol"], str) or not result["symbol"].strip():
        raise ValueError("invalid symbol")
    if allowed_symbols is not None and result["symbol"] not in allowed_symbols:
        raise ValueError("symbol not allowed")
    if not isinstance(result["decision"], str) or result["decision"] not in DIRECTIONS:
        raise ValueError("invalid decision")

    for field in ("timestamp", "horizon_seconds", "valid_until"):
        if type(result[field]) is not int or result[field] < 0:
            raise ValueError(f"invalid {field}")
    if result["horizon_seconds"] <= 0:
        raise ValueError("horizon_seconds must be positive")
    if result["valid_until"] < result["timestamp"]:
        raise ValueError("package validity is reversed")

    confidence = _finite_number(result["confidence"], "confidence")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence outside [0, 1]")
    result["confidence"] = confidence
    for field in ("expected_return", "expected_volatility", "uncertainty"):
        result[field] = _finite_number(result[field], field)
    if result["expected_volatility"] < 0 or result["uncertainty"] < 0:
        raise ValueError("volatility and uncertainty must be non-negative")
    for field in ("predicted_order_flow_imbalance", "jump_probability"):
        if field in result:
            result[field] = _finite_number(result[field], field)
    if "jump_probability" in result and not 0.0 <= result["jump_probability"] <= 1.0:
        raise ValueError("jump_probability outside [0, 1]")
    if "expected_price_range" in result:
        price_range = result["expected_price_range"]
        if not isinstance(price_range, dict) or not {"low", "high"} <= set(price_range):
            raise ValueError("expected_price_range must contain low and high")
        price_range["low"] = _finite_number(price_range["low"], "expected_price_range.low")
        price_range["high"] = _finite_number(price_range["high"], "expected_price_range.high")
        if price_range["low"] > price_range["high"]:
            raise ValueError("expected_price_range low exceeds high")

    if now_ms is not None:
        if type(now_ms) is not int or now_ms < 0:
            raise ValueError("invalid now_ms")
        if result["timestamp"] > now_ms:
            raise ValueError("future package timestamp")
        if now_ms > result["valid_until"]:
            raise ValueError("expired package")
    return result


def route_packages(packages, now_ms=None, allowed_symbols=None):
    """Validate and route both independent packages without making a trade decision."""
    if not isinstance(packages, dict):
        raise ValueError("packages must be an object")
    expected_models = {"Kronos", "TickSSM3"}
    if set(packages) != expected_models:
        raise ValueError("both Kronos and TickSSM3 packages are required")
    validated = {
        name: validate_package(
            package, now_ms=now_ms, allowed_symbols=allowed_symbols
        )
        for name, package in packages.items()
    }
    if any(validated[name]["model"] != name for name in expected_models):
        raise ValueError("package model name mismatch")
    identities = {
        (package["symbol"], package["timestamp"], package["horizon_seconds"])
        for package in validated.values()
    }
    if len(identities) != 1:
        raise ValueError("model packages must match symbol, timestamp, and horizon")
    symbol, timestamp, horizon = identities.pop()
    return {
        "symbol": symbol,
        "timestamp": timestamp,
        "horizon_seconds": horizon,
        "packages": validated,
    }
