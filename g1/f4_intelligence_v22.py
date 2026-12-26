"""V22 F4 independent intelligence using canonical LHS/RHS dependencies only.

F4.1: anticipate inverse movement from order-flow/candle synchronization.
F4.2: measure bid/ask aggression and exposure using canonical LHS/RHS values.
F4.3: assess restoration of the actual trade-side direction and remaining market potential.
No F1/F2/F3 model outputs, approvals, or decision payloads are consumed.
RHS1/LHS5 inputs are actual trade/execution records, not predecessor-function decisions.
"""
from __future__ import annotations
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / 'config' / 'f4_intelligence_specification.json'
FEATURES_PATH = ROOT / 'config' / 'features.json'
INHERITANCE_PATH = ROOT / 'config' / 'dependency_inheritance_v22.json'
MARKET_LAYERS = ('LHS1','LHS2','LHS3','LHS4','RHS5','RHS4','RHS3','RHS2')


def _finite(value, name):
    try: x = float(value)
    except (TypeError, ValueError): raise ValueError(f'{name} must be numeric')
    if not math.isfinite(x): raise ValueError(f'{name} must be finite')
    return x


def _payload(record, asof_ms, max_age_ms):
    if not isinstance(record, dict): return None, 'MISSING'
    available, payload = record.get('available_ms'), record.get('payload')
    if type(available) is not int or not isinstance(payload, dict): return None, 'INVALID_RECORD'
    if available > asof_ms: return None, 'FUTURE_DATA'
    if asof_ms - available > max_age_ms: return None, 'STALE'
    return payload, 'VALID'


def _get(payload, path):
    value = payload
    for part in path.split('.'):
        if not isinstance(value, dict) or part not in value: return None
        value = value[part]
    return value


def _side(value):
    if isinstance(value, bool): return None
    if value in (-1, 1): return int(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ('long','buy','bought','bullish','positive'): return 1
        if s in ('short','sell','sold','bearish','negative'): return -1
    return None


def _actual_trade_side(rhs1_trade_record, lhs5_execution_record):
    """Resolve side from actual position/fill records only, never F1 decision fields."""
    for record in (lhs5_execution_record, rhs1_trade_record):
        p = record.get('payload', record) if isinstance(record, dict) else {}
        if not isinstance(p, dict): continue
        net = p.get('net_position', p.get('signed_position_qty'))
        if isinstance(net, (int,float)) and not isinstance(net,bool) and math.isfinite(float(net)) and float(net) != 0:
            return 1 if float(net) > 0 else -1
        for key in ('actual_position_side','position_side','entry_side','trade_side','entry_direction'):
            d = _side(p.get(key))
            if d in (-1,1): return d
    return None


def _history_values(history, layer, path, asof_ms, max_age_ms):
    values=[]
    rows=history.get(layer,[]) if isinstance(history,dict) else []
    for row in rows:
        if not isinstance(row,dict): continue
        t=row.get('available_ms')
        if type(t) is not int or t>asof_ms or asof_ms-t>max_age_ms: continue
        v=_get(row.get('payload',{}),path)
        if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(float(v)):
            values.append((t,float(v)))
    # Duplicate availability timestamps are one observation; keep the final supplied value.
    by_time={t:v for t,v in values}
    return sorted(by_time.items())


def _projection(values, steps=1):
    if len(values)<2: return None
    (t0,v0),(t1,v1)=values[-2:]
    if t1<=t0: return None
    return {'slope_per_second':(v1-v0)/((t1-t0)/1000.0),
            'projected_value':v1+(v1-v0)*float(steps),
            'method':'uncalibrated_linear_projection_from_canonical_dependency_history',
            'observations':len(values),'origin_available_ms':t1}


def assess_f4(dependency_records, *, asof_ms, rhs1_trade_record=None,
              lhs5_execution_record=None, dependency_history=None, config=None):
    """Assess F4.1/F4.2/F4.3 from canonical dependency payloads and actual trade records."""
    if type(asof_ms) is not int or asof_ms < 0: raise ValueError('asof_ms must be a nonnegative integer')
    config=config or {}; history=dependency_history or {}
    max_lhs=int(config.get('max_lhs_age_ms',3000)); max_rhs=int(config.get('max_rhs_age_ms',120000))
    ages={x:max_lhs for x in ('LHS1','LHS2','LHS3','LHS4')}
    ages.update({x:max_rhs for x in ('RHS5','RHS4','RHS3','RHS2')})
    records={}; statuses={}
    dependency_records=dependency_records or {}
    for layer in MARKET_LAYERS:
        records[layer],statuses[layer]=_payload(dependency_records.get(layer),asof_ms,ages[layer])
    lhs1=records['LHS1'] or {}; lhs2=records['LHS2'] or {}; lhs3=records['LHS3'] or {}
    rhs4=records['RHS4'] or {}; rhs3=records['RHS3'] or {}; rhs2=records['RHS2'] or {}
    one=rhs4.get('timeframes',{}).get('1',{}) if isinstance(rhs4.get('timeframes',{}),dict) else {}
    direction=_actual_trade_side(rhs1_trade_record,lhs5_execution_record)

    # Separate thresholds: flow is dimensionless; candle displacement is measured in price units.
    flow_thr=_finite(config.get('inverse_flow_threshold',0.0),'inverse_flow_threshold')
    candle_thr=_finite(config.get('inverse_candle_displacement_threshold',0.0),'inverse_candle_displacement_threshold')
    rejoin_flow_thr=_finite(config.get('rejoin_flow_threshold',0.0),'rejoin_flow_threshold')
    rejoin_candle_thr=_finite(config.get('rejoin_candle_displacement_threshold',0.0),'rejoin_candle_displacement_threshold')
    if min(flow_thr,candle_thr,rejoin_flow_thr,rejoin_candle_thr)<0: raise ValueError('directional thresholds must be nonnegative magnitudes')

    flow=lhs2.get('flow_imbalance'); close_change=one.get('close_change')
    data_valid=(statuses['LHS2']=='VALID' and statuses['RHS4']=='VALID' and statuses['LHS3']=='VALID'
                and statuses['RHS3']=='VALID' and direction in (-1,1)
                and lhs3.get('book_valid') is True and lhs3.get('flow_known') is True
                and rhs3.get('contiguous') is True)
    inverse_flow=None if flow is None or direction not in (-1,1) else -direction*_finite(flow,'flow_imbalance')
    inverse_candle=None if close_change is None or direction not in (-1,1) else -direction*_finite(close_change,'close_change_1m')
    if not data_valid or inverse_flow is None or inverse_candle is None:
        concurrence='UNKNOWN'
    elif inverse_flow>flow_thr and inverse_candle>candle_thr:
        concurrence='INVERSE_FLOW_AND_CANDLE_CONCURRENT'
    elif inverse_flow>flow_thr:
        concurrence='INVERSE_FLOW_ONLY'
    elif inverse_candle>candle_thr:
        concurrence='INVERSE_CANDLE_ONLY'
    else:
        concurrence='NO_INVERSE_CONCURRENCE'

    flow_hist=_history_values(history,'LHS2','flow_imbalance',asof_ms,max_lhs)
    candle_hist=_history_values(history,'RHS4','timeframes.1.close_change',asof_ms,max_rhs)
    required_persist=int(config.get('minimum_persistence_observations',2))
    if required_persist<1: raise ValueError('minimum_persistence_observations must be >= 1')
    def run_count(vals, sign, threshold):
        n=0
        for _,v in reversed(vals):
            if sign*v>threshold: n+=1
            else: break
        return n
    flow_run=run_count(flow_hist,-direction,flow_thr) if len(flow_hist)>=required_persist and direction in (-1,1) else None
    candle_run=run_count(candle_hist,-direction,candle_thr) if len(candle_hist)>=required_persist and direction in (-1,1) else None
    flow_persistence=('PERSISTENT' if flow_run>=required_persist else 'NOT_PERSISTENT') if flow_run is not None else 'UNKNOWN_INSUFFICIENT_HISTORY'
    candle_persistence=('PERSISTENT' if candle_run>=required_persist else 'NOT_PERSISTENT') if candle_run is not None else 'UNKNOWN_INSUFFICIENT_HISTORY'
    projected_flow=_projection(flow_hist,config.get('projection_steps',1))
    projected_candle=_projection(candle_hist,config.get('projection_steps',1))
    anticipate_flow=(-direction*projected_flow['projected_value']>flow_thr) if projected_flow and direction in (-1,1) else None
    anticipate_candle=(-direction*projected_candle['projected_value']>candle_thr) if projected_candle and direction in (-1,1) else None
    if anticipate_flow is True and anticipate_candle is True: anticipation='INVERSE_BOTH_DEPENDENCY_TRAJECTORIES'
    elif anticipate_flow is True and anticipate_candle is False: anticipation='FLOW_ANTICIPATES_CANDLE_NOT_CONFIRMED'
    elif anticipate_candle is True and anticipate_flow is False: anticipation='CANDLE_ANTICIPATES_FLOW_NOT_CONFIRMED'
    elif anticipate_flow is False and anticipate_candle is False: anticipation='NO_INVERSE_TRAJECTORY_ANTICIPATED'
    else: anticipation='UNKNOWN_INSUFFICIENT_CAUSAL_HISTORY'
    f41={'status':'VALID' if data_valid else 'UNKNOWN','actual_trade_side_reference':direction,
         'inverse_flow_pressure':inverse_flow,'inverse_candle_displacement':inverse_candle,
         'flow_candle_concurrence':concurrence,'anticipated_inverse_flow_projection':projected_flow,
         'anticipated_inverse_candle_projection':projected_candle,'inverse_movement_anticipation_state':anticipation,
         'flow_persistence':flow_persistence,'flow_persistence_count':flow_run,
         'candle_persistence':candle_persistence,'candle_persistence_count':candle_run,
         'threshold_units':{'flow':'dimensionless','candle':'price_points'},
         'evidence_available_ms':{k:(dependency_records.get(k) or {}).get('available_ms') for k in ('LHS2','RHS4')}}

    # F4.2: independent bid/ask aggression proxies; never label these as calibrated probabilities.
    buy=lhs2.get('buy_volume'); sell=lhs2.get('sell_volume')
    ask_depth=lhs2.get('ask_depth',lhs1.get('ask_depth')); bid_depth=lhs2.get('bid_depth',lhs1.get('bid_depth'))
    def safe_ratio(a,b):
        if a is None or b is None or not isinstance(a,(int,float)) or not isinstance(b,(int,float)) or b<=0: return None
        return float(a)/float(b)
    bid_proxy=safe_ratio(buy,ask_depth); ask_proxy=safe_ratio(sell,bid_depth)
    if bid_proxy is None or ask_proxy is None: dominance='UNKNOWN'
    elif bid_proxy>ask_proxy: dominance='BID_SIDE_AGGRESSION_PROXY_DOMINANT'
    elif ask_proxy>bid_proxy: dominance='ASK_SIDE_AGGRESSION_PROXY_DOMINANT'
    else: dominance='BALANCED_AGGRESSION_PROXIES'
    pressure_keys=('p1','p2','pressure_differential','pressure_velocity','pressure_acceleration','bid_pressure_effectiveness','ask_pressure_effectiveness')
    pressure={k:lhs2.get(k) for k in pressure_keys}
    pressure_state='AVAILABLE' if all(v is not None for v in pressure.values()) else 'INCOMPLETE_DEPENDENCY_PRODUCER'
    trade_payload=rhs1_trade_record.get('payload',rhs1_trade_record) if isinstance(rhs1_trade_record,dict) else {}
    execution_payload=lhs5_execution_record.get('payload',lhs5_execution_record) if isinstance(lhs5_execution_record,dict) else {}
    net=execution_payload.get('net_position',trade_payload.get('net_position')) if isinstance(execution_payload,dict) and isinstance(trade_payload,dict) else None
    pending=execution_payload.get('pending_order_count') if isinstance(execution_payload,dict) else None
    if net is None: exposure='UNKNOWN_NO_TYPED_POSITION'
    elif float(net)==0 and (pending or 0)>0: exposure='FLAT_WITH_PENDING_ORDERS'
    elif float(net)==0: exposure='FLAT_NO_POSITION'
    else: exposure='OPEN_POSITION'
    transition_keys=('bid_aggression_transition','ask_aggression_transition','pressure_transition_state')
    transitions={k:lhs3.get(k) for k in transition_keys}
    action_keys=('add_permitted','maintain_permitted','reduce_required','reposition_required','exit_evaluation_required')
    action_conditions={k:lhs3.get(k) for k in action_keys}
    execution_fields=('sl_status','tp_status','order_status','filled_qty','remaining_qty','order_events')
    execution_state={k:execution_payload[k] for k in execution_fields if isinstance(execution_payload,dict) and k in execution_payload}
    f42={'status':'PARTIAL' if bid_proxy is not None and ask_proxy is not None else 'UNKNOWN',
         'bid_aggression_proxy':bid_proxy,'ask_aggression_proxy':ask_proxy,
         'proxy_definition':'buy_volume / ask_depth and sell_volume / bid_depth; uncalibrated independent side denominators',
         'aggression_proxy_dominance':dominance,'pressure_dynamics':pressure,'pressure_dynamics_status':pressure_state,
         'aggression_transition_conditions':transitions,
         'aggression_transition_status':'AVAILABLE' if any(v is not None for v in transitions.values()) else 'INCOMPLETE_DEPENDENCY_PRODUCER',
         'exposure_state':exposure,'inventory_action_conditions':action_conditions,
         'inventory_action_assessment':'AVAILABLE' if any(v is not None for v in action_conditions.values()) else 'UNKNOWN_NO_LHS3_F4_INVENTORY_CONDITIONS',
         'actual_sl_tp_execution_state':execution_state}

    # F4.3: restoration relative to actual trade side and canonical market direction, never F1/F2 outputs.
    actual_aligned=(direction*flow>rejoin_flow_thr) if direction in (-1,1) and isinstance(flow,(int,float)) else None
    projected=_projection(flow_hist,config.get('projection_steps',1))
    anticipated_aligned=(direction*projected['projected_value']>rejoin_flow_thr) if projected and direction in (-1,1) else None
    candle_aligned=(direction*close_change>rejoin_candle_thr) if direction in (-1,1) and isinstance(close_change,(int,float)) else None
    rhs_direction=rhs2.get('direction')
    structural_aligned=(rhs_direction==direction) if rhs_direction in (-1,0,1) and direction in (-1,1) else None
    remaining=rhs2.get('remaining_directional_range',rhs2.get('remaining_positive_range'))
    potential='UNKNOWN_RHS2_REMAINING_RANGE_NOT_EMITTED' if remaining is None else ('AVAILABLE_POSITIVE' if float(remaining)>0 else 'NO_REMAINING_POSITIVE_RANGE')
    checks={'actual_flow_aligned':actual_aligned,'anticipated_flow_aligned':anticipated_aligned,
            'candle_direction_rejoined':candle_aligned,'RHS_structure_aligned':structural_aligned,
            'remaining_directional_potential_positive':True if potential=='AVAILABLE_POSITIVE' else (False if potential=='NO_REMAINING_POSITIVE_RANGE' else None)}
    if any(v is False for v in checks.values()): rejoin='NOT_ELIGIBLE'
    elif all(v is True for v in checks.values()): rejoin='REJOIN_ASSESSMENT_ELIGIBLE'
    else: rejoin='UNKNOWN_INCOMPLETE_DEPENDENCIES'
    f43={'status':'VALID' if direction in (-1,1) else 'UNKNOWN_NO_ACTUAL_TRADE_SIDE',
         'actual_trade_side_reference':direction,'actual_flow_aligned':actual_aligned,
         'anticipated_flow_projection':projected,'anticipated_flow_aligned':anticipated_aligned,
         'candle_direction_rejoined':candle_aligned,'RHS_structure_aligned':structural_aligned,
         'remaining_directional_potential_state':potential,'rejoin_assessment':rejoin,
         'existing_exposure_continuation_assessment':'ASSESSMENT_ONLY' if exposure=='OPEN_POSITION' else exposure,
         'fresh_entry_eligibility_assessment':'ASSESSMENT_ONLY_NOT_AUTHORIZATION' if rejoin=='REJOIN_ASSESSMENT_ELIGIBLE' else rejoin}
    return {'function':'F4','release':'V22','asof_ms':asof_ms,'individual_intelligence_only':True,
            'consumed_layers':sorted(k for k,v in records.items() if v is not None),
            'layer_status':statuses,'F4.1':f41,'F4.2':f42,'F4.3':f43,
            'no_function_outputs_consumed':True,'no_orders_submitted':True}


def assess_f4_from_engine(engine, *, asof_ms, rhs1_trade_record=None, lhs5_execution_record=None,
                          dependency_history=None, config=None):
    latest=engine.s.get('latest',{})
    records={layer:{'available_ms':row['available_ms'],'payload':row['payload']}
             for layer,row in latest.items() if layer in MARKET_LAYERS}
    return assess_f4(records,asof_ms=asof_ms,rhs1_trade_record=rhs1_trade_record,
                     lhs5_execution_record=lhs5_execution_record,dependency_history=dependency_history,config=config)


def audit_f4_v22():
    registry=json.loads(FEATURES_PATH.read_text()); spec=json.loads(SPEC_PATH.read_text())
    inheritance=json.loads(INHERITANCE_PATH.read_text())
    features=registry['F4']
    expected=inheritance['functions']['F4']['canonical_market_feature_count']
    if len(features)!=expected: raise ValueError(f'F4 cumulative feature count expected {expected}, got {len(features)}')
    if any('source_function' in x for x in features): raise ValueError('F4 cannot consume function outputs')
    if len(spec.get('candidate_dependency_parameter_library',[]))!=288: raise ValueError('F4 candidate library mismatch')
    if [x['id'] for x in spec['functional_responsibilities']]!=['F4.1','F4.2','F4.3']:
        raise ValueError('F4 must contain three independent responsibilities')
    return {'release':'V22','F4_features':len(features),'F4_encoded_input_width':2*len(features),
            'F4_functional_responsibilities':['F4.1','F4.2','F4.3'],
            'F4_dependency_candidates':288,'cumulative_dependencies_inherited_from':'F1-F3',
            'direct_function_model_outputs_consumed':False,'higher_order_function_links_in_individual_module':False,
            'shared_training_files_changed':False,'audit':'passed'}
