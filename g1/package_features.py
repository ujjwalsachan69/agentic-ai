"""Causal feature extraction from public Kronos and TickSSM decision packages."""

import json
import math
import os
import tempfile
import hashlib
from pathlib import Path

from .v23_dual_intelligence import DIRECTIONS, validate_package

FUNCTIONS = tuple(f"F{i}" for i in range(1, 8))
MODEL_FIELDS = {
    "Kronos": {
        "direction", "confidence", "expected_return", "expected_volatility",
        "uncertainty", "expected_price_range.low", "expected_price_range.high",
    },
    "TickSSM3": {
        "direction", "confidence", "expected_return", "expected_volatility",
        "uncertainty", "predicted_order_flow_imbalance", "jump_probability",
    },
}


def _function_name(function):
    if type(function) is int and 1 <= function <= 7:
        return f"F{function}"
    if isinstance(function, str) and function in FUNCTIONS:
        return function
    raise ValueError("function must be F1-F7")


def validate_package_registry(registry):
    if not isinstance(registry, dict) or set(registry) != set(FUNCTIONS):
        raise ValueError("package registry must contain exactly F1-F7")
    for function, specs in registry.items():
        if not isinstance(specs, list) or not specs:
            raise ValueError(f"{function}: empty package feature list")
        names = set()
        for spec in specs:
            if not isinstance(spec, dict):
                raise ValueError(f"{function}: invalid package feature {spec}")
            dependency = spec.get("dependency")
            allowed_keys = {"name", "model", "field"}
            if dependency is not None:
                allowed_keys.add("dependency")
            if (set(spec) != allowed_keys
                    or not isinstance(spec["model"], str)
                    or spec["model"] not in MODEL_FIELDS
                    or not isinstance(spec["field"], str)
                    or spec["field"] not in MODEL_FIELDS[spec["model"]]
                    or not isinstance(spec["name"], str) or not spec["name"]
                    or spec["name"] in names):
                raise ValueError(f"{function}: invalid package feature {spec}")
            if dependency is not None and not isinstance(dependency, str):
                raise ValueError(f"{function}: invalid dependency name {dependency}")
            expected_model = {"LHS5": "TickSSM3", "RHS1": "Kronos"}.get(dependency)
            if dependency is not None and (
                    function not in ("F6", "F7") or expected_model != spec["model"]):
                raise ValueError(f"{function}: unsupported dependency mapping {spec}")
            names.add(spec["name"])
        models = {spec["model"] for spec in specs}
        expected = {"Kronos"} if function == "F1" else (
            {"TickSSM3"} if function == "F2" else {"Kronos", "TickSSM3"}
        )
        if models != expected:
            raise ValueError(f"{function}: requires foundation packages {sorted(expected)}")
        dependencies = {spec.get("dependency") for spec in specs
                        if spec.get("dependency") is not None}
        expected_dependencies = {"LHS5", "RHS1"} if function in ("F6", "F7") else set()
        if dependencies != expected_dependencies:
            raise ValueError(
                f"{function}: expected parallel dependencies {sorted(expected_dependencies)}"
            )


def _package_field(package, field):
    if field == "direction":
        return DIRECTIONS[package["decision"]]
    value = package
    for key in field.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"package field {field} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"package field {field} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"package field {field} must be finite")
    return result


def package_features(function, packages, now_ms, registry, allowed_symbols=None):
    validate_package_registry(registry)
    function = _function_name(function)
    specs = registry[function]
    required_models = {spec["model"] for spec in specs}
    if not isinstance(packages, dict) or not required_models <= set(packages):
        raise ValueError(f"{function}: required model packages are missing")

    validated = {}
    for model in required_models:
        package = validate_package(
            packages[model], now_ms=now_ms, allowed_symbols=allowed_symbols
        )
        if package["model"] != model:
            raise ValueError(f"{function}: {model} package identity mismatch")
        validated[model] = package

    identities = {
        (package["symbol"], package["timestamp"], package["horizon_seconds"])
        for package in validated.values()
    }
    if len(identities) != 1:
        raise ValueError(f"{function}: model packages must match symbol, timestamp, and horizon")

    return {
        spec["name"]: _package_field(validated[spec["model"]], spec["field"])
        for spec in specs
    }


def _read_packages(path, expected_model):
    packages = {}
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            package = json.loads(line)
            if not isinstance(package, dict):
                raise ValueError(f"{path}:{line_number}: package must be an object")
            package = validate_package(package)
            if package.get("model") != expected_model:
                raise ValueError(f"{path}:{line_number}: expected {expected_model} package")
            key = (package.get("symbol"), package.get("timestamp"), package.get("horizon_seconds"))
            if key in packages:
                raise ValueError(f"{path}:{line_number}: duplicate package identity")
            packages[key] = package
    return packages


def export_package_features(function, registry_path, output_path,
                            kronos_path=None, tickssm_path=None, provenance=None):
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    validate_package_registry(registry)
    function = _function_name(function)
    required = {spec["model"] for spec in registry[function]}
    sources = {}
    if "Kronos" in required:
        if not kronos_path:
            raise ValueError(f"{function}: --kronos-packages is required")
        sources["Kronos"] = _read_packages(kronos_path, "Kronos")
    if "TickSSM3" in required:
        if not tickssm_path:
            raise ValueError(f"{function}: --tickssm-packages is required")
        sources["TickSSM3"] = _read_packages(tickssm_path, "TickSSM3")

    source_identities = [set(packages) for packages in sources.values()]
    identities = source_identities[0]
    if any(source != identities for source in source_identities[1:]):
        raise ValueError(f"{function}: model package streams are not fully aligned")
    if not identities:
        raise ValueError(f"{function}: no matching foundation package timestamps")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    count = 0
    try:
        with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", newline="\n", dir=destination.parent,
                prefix=".package-features-", delete=False) as output:
            temporary_path = Path(output.name)
            for symbol, timestamp, horizon in sorted(
                    identities, key=lambda row: (row[1], row[0], row[2])):
                packages = {
                    model: source[(symbol, timestamp, horizon)]
                    for model, source in sources.items()
                }
                features = package_features(function, packages, timestamp, registry, {symbol})
                row = {
                    "ts_ms": timestamp,
                    "trigger": "foundation_package",
                    "features": features,
                }
                if provenance is not None:
                    row["provenance"] = dict(provenance)
                output.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                count += 1
        os.replace(temporary_path, destination)
        if provenance is not None:
            hashes = {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                      for path in (kronos_path, tickssm_path) if path}
            metadata = {"schema": "function_dataset_manifest_v1", "function": function,
                        "rows": count, "registry_sha256": hashlib.sha256(
                            Path(registry_path).read_bytes()).hexdigest(),
                        "package_sources": hashes, "provenance": dict(provenance),
                        "timestamp_min_ms": min(key[1] for key in identities),
                        "timestamp_max_ms": max(key[1] for key in identities)}
            for field in ('foundation_model_version','foundation_adapter_version',
                          'individual_checkpoint_version','function_rl_checkpoint_version',
                          'marl_checkpoint_version','symbol','horizon_seconds',
                          'training_cycle','source_data_hash','label_maturity_ms',
                          'embargo_ms'):
                if field in provenance: metadata[field]=provenance[field]
            destination.with_suffix(destination.suffix + ".manifest.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return count
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
