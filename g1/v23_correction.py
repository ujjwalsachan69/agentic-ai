"""V23 correction and calibration persistence for foundation-model adapters."""

import json
import math
import sqlite3
from pathlib import Path


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite {name}")
    return value


def record_correction(root, symbol, model, timestamp_ms, observed_direction,
                      package, correction_ms=None):
    """Persist an observed outcome for later independent model recalibration."""
    if model not in ("Kronos", "TickSSM3"):
        raise ValueError("unknown correction model")
    if observed_direction not in (-1, 0, 1):
        raise ValueError("observed_direction must be -1, 0, or 1")
    if type(timestamp_ms) is not int or timestamp_ms < 0:
        raise ValueError("invalid timestamp_ms")
    if correction_ms is not None and (type(correction_ms) is not int or correction_ms < timestamp_ms):
        raise ValueError("invalid correction_ms")

    store = Path(root)
    ledger = store / "ledger"
    ledger.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(ledger / "ledger.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS v23_corrections(
        correction_id TEXT PRIMARY KEY,
        symbol TEXT NOT NULL,
        model TEXT NOT NULL,
        timestamp_ms INTEGER NOT NULL,
        observed_direction INTEGER NOT NULL,
        correction_ms INTEGER,
        package TEXT NOT NULL
    )""")
    package_json = json.dumps(package, sort_keys=True, allow_nan=False)
    correction_id = f"{model}:{symbol}:{timestamp_ms}:{observed_direction}"
    with db:
        db.execute("""INSERT OR REPLACE INTO v23_corrections
            (correction_id,symbol,model,timestamp_ms,observed_direction,correction_ms,package)
            VALUES(?,?,?,?,?,?,?)""",
            (correction_id, symbol, model, timestamp_ms, observed_direction,
             correction_ms, package_json))
    db.close()
    return correction_id


def calibration_status(root, model):
    """Return independent calibration evidence counts and signed error averages."""
    if model not in ("Kronos", "TickSSM3"):
        raise ValueError("unknown model")
    db = sqlite3.connect(Path(root) / "ledger" / "ledger.sqlite")
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS v23_corrections(
            correction_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            model TEXT NOT NULL,
            timestamp_ms INTEGER NOT NULL,
            observed_direction INTEGER NOT NULL,
            correction_ms INTEGER,
            package TEXT NOT NULL
        )""")
        rows = db.execute(
            "SELECT package, observed_direction FROM v23_corrections WHERE model=?",
            (model,),
        ).fetchall()
    finally:
        db.close()

    predicted = []
    observed = []
    for package_json, direction in rows:
        package = json.loads(package_json)
        predicted.append({"BUY": 1, "SELL": -1, "NO_TRADE": 0}[package["decision"]])
        observed.append(direction)
    if not predicted:
        return {"model": model, "count": 0, "accuracy": None,
                "mean_signed_error": None}
    accuracy = sum(p == o for p, o in zip(predicted, observed)) / len(predicted)
    mean_error = sum(p - o for p, o in zip(predicted, observed)) / len(predicted)
    return {"model": model, "count": len(predicted), "accuracy": accuracy,
            "mean_signed_error": mean_error}
