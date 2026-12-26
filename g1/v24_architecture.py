"""V24 architecture audit for package-driven F1-F7 inputs and preserved hierarchy."""

import json
from pathlib import Path

from .package_features import validate_package_registry

ROOT = Path(__file__).resolve().parents[1]


def audit_v24_architecture():
    registry = json.loads((ROOT / "config" / "features_v24.json").read_text())
    linkage = json.loads((ROOT / "config" / "function_linkages_v24.json").read_text())
    validate_package_registry(registry)

    if linkage.get("function_rl_pairs") != [f"F{i}-F{i+1}" for i in range(1, 7)]:
        raise ValueError("V24 must retain the six adjacent Function-RL pairs")
    groups = linkage.get("marl_groups", {})
    if groups.get("entry") != ["F1", "F2", "F3"] or groups.get("exit") != ["F4", "F5", "F6", "F7"]:
        raise ValueError("V24 MARL groups must include F1-F7")
    if groups.get("outer_decision") != "trade_or_no_trade":
        raise ValueError("MARL must retain the outer trade/no-trade decision")
    dependencies = linkage.get("parallel_dependency_injection", {})
    expected_dependencies = {
        "LHS5": {
            "provider": "TickSSM3",
            "individual_consumers": ["F6", "F7"],
            "higher_level_consumers": ["F5-F6", "F6-F7", "exit"],
        },
        "RHS1": {
            "provider": "Kronos",
            "individual_consumers": ["F6", "F7"],
            "higher_level_consumers": ["F5-F6", "F6-F7", "exit"],
        },
    }
    if dependencies != expected_dependencies:
        raise ValueError("V24 must inject only TickSSM3/LHS5 and Kronos/RHS1")
    for function in ("F1", "F2", "F3", "F4", "F5"):
        if any(spec.get("dependency") for spec in registry[function]):
            raise ValueError(f"{function} must not receive the parallel LHS5/RHS1 injection")
    for function in ("F6", "F7"):
        actual = {spec.get("dependency") for spec in registry[function]
                  if spec.get("dependency")}
        if actual != {"LHS5", "RHS1"}:
            raise ValueError(f"{function} must receive exactly LHS5 and RHS1")
    if linkage.get("raw_market_input", {}).get("function_model_features") is not False:
        raise ValueError("raw market feeds may only be adapter inputs")

    return {
        "release": "V24",
        "function_inputs": "Kronos/TickSSM3 public packages",
        "parallel_dependencies": dependencies,
        "direct_LHS_RHS_features": False,
        "direct_dependency_aliases": ["LHS5", "RHS1"],
        "direct_function_output_inputs": False,
        "function_rl_pairs": len(linkage["function_rl_pairs"]),
        "marl_groups": groups,
        "outer_decision_owner": "MARL",
    }
