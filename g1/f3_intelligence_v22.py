"""V22 compatibility audit for the existing F3 individual-intelligence functions."""
from __future__ import annotations
import json
from pathlib import Path
from .f3_intelligence_v20 import position_relative_balance, evaluate_f3_territory
ROOT=Path(__file__).resolve().parents[1]

def audit_f3_v22():
    registry=json.loads((ROOT/"config/features.json").read_text())
    spec=json.loads((ROOT/"config/f3_intelligence_specification.json").read_text())
    inheritance=json.loads((ROOT/"config/dependency_inheritance_v22.json").read_text())
    features=registry["F3"]
    expected=inheritance["functions"]["F3"]["canonical_market_feature_count"]
    if len(features)!=expected: raise ValueError(f"F3 cumulative feature count expected {expected}, got {len(features)}")
    paths=lambda rows:{(x["layer"],x["path"]) for x in rows}
    if not paths(registry["F1"])|paths(registry["F2"]) <= paths(features):
        raise ValueError("F3 does not inherit F1 RHS and F2 LHS dependencies")
    if any("source_function" in x for x in features): raise ValueError("F3 cannot consume function model outputs")
    params=spec.get("parameter_registry",[])
    if len(params)!=73: raise ValueError(f"F3 contract requires 73 parameters, got {len(params)}")
    return {"release":"V22","F3_features":len(features),"F3_encoded_input_width":2*len(features),
            "F3_contract_parameters":len(params),"inherits":"F1 RHS + F2 LHS + F3 dependencies",
            "direct_function_outputs_consumed":False,"audit":"passed"}
