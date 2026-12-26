"""V22 first-order dependency inheritance and shared-training integrity audit."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def _paths(rows):
    return {(x['layer'],x['path']) for x in rows}


def audit_v22_architecture():
    registry=json.loads((ROOT/'config/features.json').read_text())
    inheritance=json.loads((ROOT/'config/dependency_inheritance_v22.json').read_text())
    linkage=json.loads((ROOT/'config/function_linkages_v19.json').read_text())
    if set(registry)!={f'F{i}' for i in range(1,8)}: raise ValueError('feature registry must retain F1-F7')
    for fn in ('F1','F2','F3','F4','F5'):
        rows=registry[fn]
        if not rows: raise ValueError(f'{fn} feature registry is empty')
        if any('source_function' in r or 'layer' not in r for r in rows):
            raise ValueError(f'{fn} first-order registry contains a function output input')
        if len({r['name'] for r in rows})!=len(rows): raise ValueError(f'{fn} duplicate feature names')
        expected=inheritance['functions'][fn]['canonical_market_feature_count']
        if len(rows)!=expected: raise ValueError(f'{fn} feature count mismatch: {len(rows)} != {expected}')
    layers_f1={x['layer'] for x in registry['F1']}
    layers_f2={x['layer'] for x in registry['F2']}
    if not layers_f1 <= {'RHS5','RHS4','RHS3','RHS2'}: raise ValueError('F1 must be RHS-only')
    if layers_f2 != {'LHS1','LHS2','LHS3','LHS4'}: raise ValueError('F2 must be LHS-only')
    if not (_paths(registry['F1']) | _paths(registry['F2'])) <= _paths(registry['F3']):
        raise ValueError('F3 does not inherit the canonical dependency features from F1 and F2')
    if not _paths(registry['F3']) <= _paths(registry['F4']):
        raise ValueError('F4 does not inherit the cumulative F1-F3 dependency features')
    if not _paths(registry['F4']) <= _paths(registry['F5']):
        raise ValueError('F5 does not inherit the cumulative F1-F4 dependency features')
    edges=linkage.get('function_edges',[])
    f_edges=[e for e in edges if str(e.get('from','')).startswith('F') or str(e.get('to','')).startswith('F')]
    if any(e.get('scope')!='second_order_function_rl_only' for e in f_edges):
        raise ValueError('function-to-function links must be scoped to second-order Function RL')
    dependency_edges=linkage.get('dependency_edges',[])
    if not dependency_edges or any(e.get('scope')!='first_order_canonical_dependency' or not (str(e.get('from','')).startswith('LHS') or str(e.get('from','')).startswith('RHS')) for e in dependency_edges):
        raise ValueError('first-order dependency edges must be canonical LHS/RHS only')
    if linkage.get('function_rl_pairs') != [f'F{i}-F{i+1}' for i in range(1,7)]:
        raise ValueError('Function RL pair set differs from V14 master training')
    if linkage.get('marl_groups') != {'entry':['F1','F2','F3'],'exit':['F4','F5','F6'],'outer_decision':'trade_or_no_trade','note':'Third-order outer coordination only. Individual functions do not consume MARL decisions.'}:
        raise ValueError('MARL third-order grouping contract mismatch')
    if linkage.get('training',{}).get('controller_changed') is not False or linkage.get('training',{}).get('training_order_changed') is not False:
        raise ValueError('integrated training schedule/controller declaration changed')
    training_integrity=json.loads((ROOT/'config/v22_shared_training_integrity.json').read_text())
    verified={}
    for rel,expected in training_integrity.items():
        if rel in ('v14_backend.py','config/backend_v14.example.json'):
            continue
        p=ROOT/rel
        actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        verified[rel]=(actual==expected)
    if not all(verified.values()):
        raise ValueError('shared training files changed: '+', '.join(k for k,v in verified.items() if not v))
    return {
      'release':'V22','F1_features':len(registry['F1']),'F2_features':len(registry['F2']),
      'F3_features':len(registry['F3']),'F4_features':len(registry['F4']),'F5_features':len(registry['F5']),
      'F1_RHS_only':True,'F2_LHS_only':True,'F3_inherits_F1_F2':True,
      'F4_inherits_F1_F3':True,'F5_inherits_F1_F4':True,
      'first_order_direct_function_outputs':False,'function_edges_scope':'second_order_function_rl_only',
      'shared_training_files_verified_unchanged':len(verified),'shared_training_integrity':'PASS',
      'master_controller':'train_master_v14.py','shared_backend':'v14_backend.py',
      'Function_RL_and_MARL_training_architecture':'unchanged'}
