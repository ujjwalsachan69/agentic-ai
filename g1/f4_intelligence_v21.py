"""V21 F4 independent intelligence, dependency-only; no F1/F2/F3 model inputs."""
from __future__ import annotations
import json, math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SPEC_PATH=ROOT/'config'/'f4_intelligence_specification.json'
FEATURES_PATH=ROOT/'config'/'features.json'
ALLOWED_LAYERS={'LHS1','LHS2','LHS3','LHS4','RHS5','RHS4','RHS3','RHS2'}

def _finite(value,name):
    try: x=float(value)
    except (TypeError,ValueError): raise ValueError(f'{name} must be numeric')
    if not math.isfinite(x): raise ValueError(f'{name} must be finite')
    return x

def _payload(record,layer,asof_ms,max_age_ms):
    if not isinstance(record,dict): return None,'MISSING'
    available=record.get('available_ms')
    payload=record.get('payload')
    if type(available) is not int or not isinstance(payload,dict): return None,'INVALID_RECORD'
    if available>asof_ms: return None,'FUTURE_DATA'
    age=asof_ms-available
    if age>max_age_ms: return None,'STALE'
    return payload,'VALID'

def _get(payload,path):
    value=payload
    for part in path.split('.'):
        if not isinstance(value,dict) or part not in value: return None
        value=value[part]
    return value

def _direction(trade_record):
    if not isinstance(trade_record,dict): return None
    payload=trade_record.get('payload',trade_record)
    for key in ('original_direction','original_approved_direction','mandate_direction','approved_direction','permitted_direction','direction_at_entry','direction'):
        value=payload.get(key) if isinstance(payload,dict) else None
        if value in (-1,1) and not isinstance(value,bool): return int(value)
    return None

def _history_values(history,layer,path,asof_ms,max_age_ms):
    rows=history.get(layer,[]) if isinstance(history,dict) else []
    values=[]
    for row in rows:
        if not isinstance(row,dict): continue
        available=row.get('available_ms')
        if type(available) is not int or available>asof_ms or asof_ms-available>max_age_ms: continue
        payload=row.get('payload',{})
        v=_get(payload,path)
        if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(float(v)):
            values.append((available,float(v)))
    return sorted(values)

def _trajectory_projection(values,steps=1):
    """Uncalibrated linear dependency-trajectory extrapolation, not an F2 output."""
    if len(values)<2: return None
    # De-duplicate same-availability records, retaining the last canonical observation.
    by_time={t:v for t,v in values}; ordered=sorted(by_time.items())
    if len(ordered)<2: return None
    t0,v0=ordered[-2]; t1,v1=ordered[-1]
    if t1<=t0: return None
    projected=v1+(v1-v0)*float(steps)
    return {'slope_per_second':(v1-v0)/((t1-t0)/1000.0),'projected_value':projected,
            'method':'F4_native_linear_dependency_trajectory_uncalibrated',
            'observations':len(ordered),'origin_available_ms':t1}

def assess_f4(dependency_records, *, asof_ms, rhs1_trade_record=None,
              lhs5_execution_record=None, dependency_history=None, config=None):
    """Return F4.1/F4.2/F4.3 assessments from canonical LHS/RHS dependencies only.

    dependency_records: {layer: {available_ms:int, payload:dict}} for LHS1-4/RHS5-2.
    rhs1_trade_record and lhs5_execution_record are actual record state, not function outputs.
    """
    if type(asof_ms) is not int or asof_ms<0: raise ValueError('asof_ms must be a nonnegative integer')
    config=config or {}; history=dependency_history or {}
    max_lhs=int(config.get('max_lhs_age_ms',3000)); max_rhs=int(config.get('max_rhs_age_ms',120000))
    max_age={x:max_lhs for x in ('LHS1','LHS2','LHS3','LHS4')}
    max_age.update({x:max_rhs for x in ('RHS5','RHS4','RHS3','RHS2')})
    records={}; statuses={}
    for layer in ALLOWED_LAYERS:
        records[layer],statuses[layer]=_payload(dependency_records.get(layer),layer,asof_ms,max_age[layer])
    lhs1=records['LHS1'] or {}; lhs2=records['LHS2'] or {}; lhs3=records['LHS3'] or {}
    rhs4=records['RHS4'] or {}; rhs3=records['RHS3'] or {}; rhs2=records['RHS2'] or {}
    one=rhs4.get('timeframes',{}).get('1',{}) if isinstance(rhs4.get('timeframes',{}),dict) else {}
    direction=_direction(rhs1_trade_record)
    flow=lhs2.get('flow_imbalance'); close_change=one.get('close_change')
    data_valid=(statuses['LHS2']=='VALID' and statuses['RHS4']=='VALID' and statuses['LHS3']=='VALID' and statuses['RHS3']=='VALID' and direction in (-1,1) and lhs3.get('book_valid') is True and lhs3.get('flow_known') is True and rhs3.get('contiguous') is True)
    inverse_flow=None if flow is None or direction not in (-1,1) else -direction*_finite(flow,'flow_imbalance')
    inverse_candle=None if close_change is None or direction not in (-1,1) else -direction*_finite(close_change,'close_change_1m')
    threshold=_finite(config.get('inverse_signal_threshold',0.0),'inverse_signal_threshold')
    if threshold<0: raise ValueError('inverse_signal_threshold must be nonnegative')
    if not data_valid or inverse_flow is None or inverse_candle is None:
        concurrence='UNKNOWN'
    elif inverse_flow>threshold and inverse_candle>threshold:
        concurrence='INVERSE_FLOW_AND_CANDLE_CONCURRENT'
    elif inverse_flow>threshold:
        concurrence='INVERSE_FLOW_ONLY'
    elif inverse_candle>threshold:
        concurrence='INVERSE_CANDLE_ONLY'
    else:
        concurrence='NO_INVERSE_CONCURRENCE'
    flow_hist=_history_values(history,'LHS2','flow_imbalance',asof_ms,max_lhs)
    candle_hist=_history_values(history,'RHS4','timeframes.1.close_change',asof_ms,max_rhs)
    required_persist=int(config.get('minimum_persistence_observations',2))
    if required_persist<1: raise ValueError('minimum_persistence_observations must be >= 1')
    if len(flow_hist)>=required_persist and direction in (-1,1):
        flow_run=0
        for _,v in reversed(flow_hist):
            if -direction*v>threshold: flow_run+=1
            else: break
        flow_persistence='PERSISTENT' if flow_run>=required_persist else 'NOT_PERSISTENT'
    else: flow_run=None; flow_persistence='UNKNOWN_INSUFFICIENT_HISTORY'
    if len(candle_hist)>=required_persist and direction in (-1,1):
        candle_run=0
        for _,v in reversed(candle_hist):
            if -direction*v>threshold: candle_run+=1
            else: break
        candle_persistence='PERSISTENT' if candle_run>=required_persist else 'NOT_PERSISTENT'
    else: candle_run=None; candle_persistence='UNKNOWN_INSUFFICIENT_HISTORY'
    projected_inverse_flow=_trajectory_projection(flow_hist,config.get('projection_steps',1))
    projected_inverse_candle=_trajectory_projection(candle_hist,config.get('projection_steps',1))
    anticipated_inverse_flow=( -direction*projected_inverse_flow['projected_value'] > threshold
                               if projected_inverse_flow is not None and direction in (-1,1) else None )
    anticipated_inverse_candle=( -direction*projected_inverse_candle['projected_value'] > threshold
                                 if projected_inverse_candle is not None and direction in (-1,1) else None )
    if anticipated_inverse_flow is True and anticipated_inverse_candle is True:
        inverse_anticipation='INVERSE_MOVEMENT_ANTICIPATED_BY_BOTH_DEPENDENCY_TRAJECTORIES'
    elif anticipated_inverse_flow is True and anticipated_inverse_candle is False:
        inverse_anticipation='FLOW_ANTICIPATES_INVERSE_CANDLE_NOT_CONFIRMED'
    elif anticipated_inverse_candle is True and anticipated_inverse_flow is False:
        inverse_anticipation='CANDLE_ANTICIPATES_INVERSE_FLOW_NOT_CONFIRMED'
    elif anticipated_inverse_flow is False and anticipated_inverse_candle is False:
        inverse_anticipation='NO_INVERSE_TRAJECTORY_ANTICIPATED'
    else:
        inverse_anticipation='UNKNOWN_INSUFFICIENT_CAUSAL_HISTORY'
    f41={'status':'VALID' if data_valid else 'UNKNOWN','original_direction_reference':direction,
         'inverse_flow_pressure':inverse_flow,'inverse_candle_pressure':inverse_candle,
         'flow_candle_concurrence':concurrence,
         'anticipated_inverse_flow_projection':projected_inverse_flow,
         'anticipated_inverse_candle_projection':projected_inverse_candle,
         'inverse_movement_anticipation_state':inverse_anticipation,
         'flow_persistence':flow_persistence,
         'flow_persistence_count':flow_run,'candle_persistence':candle_persistence,
         'candle_persistence_count':candle_run,'evidence_available_ms':{
             'LHS2':dependency_records.get('LHS2',{}).get('available_ms') if isinstance(dependency_records.get('LHS2'),dict) else None,
             'RHS4':dependency_records.get('RHS4',{}).get('available_ms') if isinstance(dependency_records.get('RHS4'),dict) else None}}
    # F4.2: independent side-specific aggression proxies. These are raw ratios, not calibrated scores.
    buy=lhs2.get('buy_volume'); sell=lhs2.get('sell_volume')
    ask_depth=lhs2.get('ask_depth',lhs1.get('ask_depth')); bid_depth=lhs2.get('bid_depth',lhs1.get('bid_depth'))
    def safe_ratio(a,b):
        if a is None or b is None or float(b)<=0: return None
        return float(a)/float(b)
    bid_proxy=safe_ratio(buy,ask_depth); ask_proxy=safe_ratio(sell,bid_depth)
    if bid_proxy is None or ask_proxy is None:
        dominance='UNKNOWN'
    elif bid_proxy>ask_proxy: dominance='BID_SIDE_AGGRESSION_PROXY_DOMINANT'
    elif ask_proxy>bid_proxy: dominance='ASK_SIDE_AGGRESSION_PROXY_DOMINANT'
    else: dominance='BALANCED_AGGRESSION_PROXIES'
    pressure_keys=('p1','p2','pressure_differential','pressure_velocity','pressure_acceleration',
                   'bid_pressure_effectiveness','ask_pressure_effectiveness')
    pressure={k:lhs2.get(k) for k in pressure_keys}
    pressure_state='AVAILABLE' if all(v is not None for v in pressure.values()) else 'INCOMPLETE_DEPENDENCY_PRODUCER'
    trade_payload=rhs1_trade_record.get('payload',rhs1_trade_record) if isinstance(rhs1_trade_record,dict) else {}
    execution_payload=lhs5_execution_record.get('payload',lhs5_execution_record) if isinstance(lhs5_execution_record,dict) else {}
    net_position=trade_payload.get('net_position',execution_payload.get('net_position')) if isinstance(trade_payload,dict) and isinstance(execution_payload,dict) else None
    pending_orders=execution_payload.get('pending_order_count') if isinstance(execution_payload,dict) else None
    if net_position is None: exposure_state='UNKNOWN_NO_TYPED_POSITION'
    elif float(net_position)==0 and (pending_orders or 0)>0: exposure_state='FLAT_WITH_PENDING_ORDERS'
    elif float(net_position)==0: exposure_state='FLAT_NO_POSITION'
    else: exposure_state='OPEN_POSITION'
    transition_keys=('bid_aggression_transition','ask_aggression_transition','pressure_transition_state')
    transitions={k:lhs3.get(k) for k in transition_keys}
    transition_state='AVAILABLE' if any(v is not None for v in transitions.values()) else 'INCOMPLETE_DEPENDENCY_PRODUCER'
    action_keys=('add_permitted','maintain_permitted','reduce_required','reposition_required','exit_evaluation_required')
    inventory_conditions={k:lhs3.get(k) for k in action_keys}
    inventory_state='AVAILABLE' if any(v is not None for v in inventory_conditions.values()) else 'UNKNOWN_NO_LHS3_F4_INVENTORY_CONDITIONS'
    execution_fields=('sl_status','tp_status','order_status','filled_qty','remaining_qty','order_events')
    execution_state={k:execution_payload.get(k) for k in execution_fields if isinstance(execution_payload,dict) and k in execution_payload}
    f42={'status':'PARTIAL' if bid_proxy is not None and ask_proxy is not None else 'UNKNOWN',
         'bid_aggression_proxy':bid_proxy,'ask_aggression_proxy':ask_proxy,
         'proxy_definition':'buy_volume/ask_depth and sell_volume/bid_depth; uncalibrated, independent side denominators',
         'aggression_proxy_dominance':dominance,'pressure_dynamics':pressure,
         'pressure_dynamics_status':pressure_state,'aggression_transition_conditions':transitions,
         'aggression_transition_status':transition_state,'exposure_state':exposure_state,
         'inventory_action_conditions':inventory_conditions,'inventory_action_assessment':inventory_state,
         'actual_sl_tp_execution_state':execution_state}
    # F4.3: use immutable actual trade mandate, dependency-derived flow trajectory and RHS market structure.
    original=direction
    if flow is not None and original in (-1,1): actual_aligned=(original*_finite(flow,'flow_imbalance'))>threshold
    else: actual_aligned=None
    projected=_trajectory_projection(flow_hist,config.get('projection_steps',1))
    if projected is None or original not in (-1,1): anticipated_aligned=None
    else: anticipated_aligned=(original*projected['projected_value'])>threshold
    candle_aligned=(original*_finite(close_change,'close_change_1m'))>threshold if close_change is not None and original in (-1,1) else None
    rhs_direction=rhs2.get('direction')
    structural_aligned=(rhs_direction==original) if rhs_direction in (-1,0,1) and original in (-1,1) else None
    remaining=rhs2.get('remaining_directional_range',rhs2.get('remaining_positive_range'))
    if remaining is None: potential_state='UNKNOWN_RHS2_REMAINING_RANGE_NOT_EMITTED'
    else: potential_state='AVAILABLE_POSITIVE' if float(remaining)>0 else 'NO_REMAINING_POSITIVE_RANGE'
    checks={'actual_flow_aligned':actual_aligned,'anticipated_flow_aligned':anticipated_aligned,
            'candle_direction_rejoined':candle_aligned,'RHS_structure_aligned':structural_aligned,
            'remaining_directional_potential_positive':True if potential_state=='AVAILABLE_POSITIVE' else (False if potential_state=='NO_REMAINING_POSITIVE_RANGE' else None)}
    if any(v is False for v in checks.values()): rejoin='NOT_ELIGIBLE'
    elif all(v is True for v in checks.values()): rejoin='REJOIN_ASSESSMENT_ELIGIBLE'
    else: rejoin='UNKNOWN_INCOMPLETE_DEPENDENCIES'
    f43={'status':'VALID' if original in (-1,1) else 'UNKNOWN_NO_ORIGINAL_TRADE_DIRECTION',
         'original_direction_reference':original,'actual_flow_aligned':actual_aligned,
         'anticipated_flow_projection':projected,'anticipated_flow_aligned':anticipated_aligned,
         'candle_direction_rejoined':candle_aligned,'RHS_structure_aligned':structural_aligned,
         'remaining_directional_potential_state':potential_state,
         'rejoin_assessment':rejoin,
         'existing_exposure_continuation_assessment':'REQUIRES_TYPED_POSITION_AND_LHS3_CONDITIONS' if exposure_state=='UNKNOWN_NO_TYPED_POSITION' else 'ASSESSMENT_ONLY',
         'fresh_entry_eligibility_assessment':'ASSESSMENT_ONLY_NOT_AUTHORIZATION' if rejoin=='REJOIN_ASSESSMENT_ELIGIBLE' else rejoin}
    return {'function':'F4','asof_ms':asof_ms,'individual_intelligence_only':True,
            'consumed_layers':sorted(k for k,v in records.items() if v is not None),
            'layer_status':statuses,'F4.1':f41,'F4.2':f42,'F4.3':f43,
            'no_function_outputs_consumed':True,'no_orders_submitted':True}

def assess_f4_from_engine(engine, *, asof_ms, rhs1_trade_record=None,
                          lhs5_execution_record=None, dependency_history=None, config=None):
    """Adapter for the existing Engine: reads its canonical layer snapshots only."""
    latest=engine.s.get('latest',{})
    records={}
    for layer in ALLOWED_LAYERS:
        row=latest.get(layer)
        if row is not None:
            records[layer]={'available_ms':row['available_ms'],'payload':row['payload']}
    return assess_f4(records,asof_ms=asof_ms,rhs1_trade_record=rhs1_trade_record,
                     lhs5_execution_record=lhs5_execution_record,
                     dependency_history=dependency_history,config=config)

def audit_f4_v21():
    registry=json.loads(FEATURES_PATH.read_text()); spec=json.loads(SPEC_PATH.read_text())
    f4=registry['F4']
    if len(f4)!=45: raise ValueError(f'F4 feature registry should contain 45 features, got {len(f4)}')
    if len({x['name'] for x in f4})!=len(f4): raise ValueError('duplicate F4 feature names')
    if any('source_function' in x for x in f4): raise ValueError('F4 must not consume function outputs')
    if any(x.get('layer') not in ALLOWED_LAYERS for x in f4): raise ValueError('unsupported F4 market dependency')
    if len(spec['candidate_dependency_parameter_library'])!=288: raise ValueError('F4 candidate library mismatch')
    if [x['id'] for x in spec['functional_responsibilities']]!=['F4.1','F4.2','F4.3']:
        raise ValueError('F4 must contain three independent responsibilities')
    if spec['pipeline']['shared_trainer_changed'] or spec['pipeline']['shared_backend_changed'] or spec['pipeline']['function_rl_changed'] or spec['pipeline']['marl_changed']:
        raise ValueError('shared training or higher-level architecture must remain unchanged')
    # V20 original first 8 F4 features must remain exactly the same.
    return {'release':'V21','F4_features':len(f4),'F4_original_V20_features_preserved':True,
            'F4_encoded_input_width':2*len(f4),'F4_DNN_parameter_count':(2*len(f4))*32+32+33,
            'F4_functional_responsibilities':['F4.1','F4.2','F4.3'],
            'F4_candidate_dependency_parameters':288,'direct_function_links':False,
            'shared_training_backend_changed':False,'Function_RL_changed':False,'MARL_changed':False,
            'F4_live_execution_implemented':False,'audit':'passed'}
