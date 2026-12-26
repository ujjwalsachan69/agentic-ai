"""V22 F5 renewed SL/TP and reduced target-quantity intelligence.

F5.1: renewed adverse order-flow-led SL management.
F5.2: renewed supportive order-flow-led TP management, with RHS candle context.
F5.3: variable target quantity, strictly below the initial position quantity and
      no greater than the actual remaining position quantity.

Inputs are canonical LHS/RHS dependency records plus actual RHS1 trade and LHS5
execution records. No F1-F4 function model output, decision, approval or handoff
payload is consumed. Missing dependency calculations fail closed to UNKNOWN.
No broker orders are submitted by this module.
"""
from __future__ import annotations
import json, math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SPEC_PATH=ROOT/'config'/'f5_intelligence_specification.json'
FEATURES_PATH=ROOT/'config'/'features.json'
INHERITANCE_PATH=ROOT/'config'/'dependency_inheritance_v22.json'
MARKET_LAYERS=('LHS1','LHS2','LHS3','LHS4','RHS5','RHS4','RHS3','RHS2')


def _num(v,name):
    try: x=float(v)
    except (TypeError,ValueError): raise ValueError(f'{name} must be numeric')
    if not math.isfinite(x): raise ValueError(f'{name} must be finite')
    return x


def _payload(record,asof_ms,max_age_ms):
    if not isinstance(record,dict): return None,'MISSING'
    t=record.get('available_ms'); p=record.get('payload')
    if type(t) is not int or not isinstance(p,dict): return None,'INVALID_RECORD'
    if t>asof_ms: return None,'FUTURE_DATA'
    if asof_ms-t>max_age_ms: return None,'STALE'
    return p,'VALID'


def _first(record,keys):
    if not isinstance(record,dict): return None
    for key in keys:
        v=record.get(key)
        if v is not None: return v
    return None


def _side(v):
    if isinstance(v,bool): return None
    if v in (-1,1): return int(v)
    if isinstance(v,str):
        s=v.strip().lower()
        if s in ('long','buy','bought','bullish','positive'): return 1
        if s in ('short','sell','sold','bearish','negative'): return -1
    return None


def _trade_state(rhs1_trade_record,lhs5_execution_record):
    trade=rhs1_trade_record.get('payload',rhs1_trade_record) if isinstance(rhs1_trade_record,dict) else {}
    execution=lhs5_execution_record.get('payload',lhs5_execution_record) if isinstance(lhs5_execution_record,dict) else {}
    trade=trade if isinstance(trade,dict) else {}; execution=execution if isinstance(execution,dict) else {}
    # Direction is derived from actual net position / actual entry-side records, not upstream model outputs.
    net=_first(execution,('net_position','signed_position_qty'))
    if net is None: net=_first(trade,('net_position','signed_position_qty'))
    direction=(1 if float(net)>0 else -1) if isinstance(net,(int,float)) and not isinstance(net,bool) and math.isfinite(float(net)) and float(net)!=0 else None
    if direction is None:
        for source in (execution,trade):
            for key in ('actual_position_side','renewed_entry_side','entry_side','trade_side','position_side'):
                direction=_side(source.get(key))
                if direction in (-1,1): break
            if direction in (-1,1): break
    entry=_first(trade,('renewed_entry_vwap','renewed_entry_price','entry_vwap','entry_price'))
    if entry is None: entry=_first(execution,('renewed_entry_vwap','renewed_entry_price','entry_price'))
    initial=_first(trade,('initial_position_qty','initial_entry_qty','entry_qty','initial_qty'))
    renewed=_first(trade,('renewed_position_qty','renewed_entry_qty','renewed_fill_qty'))
    remaining=_first(execution,('remaining_position_qty','net_position_abs','open_position_qty'))
    if remaining is None: remaining=_first(trade,('remaining_position_qty','open_position_qty'))
    if remaining is None and net is not None: remaining=abs(float(net))
    lot=_first(trade,('quantity_increment','lot_increment','qty_step'))
    if lot is None: lot=_first(execution,('quantity_increment','lot_increment','qty_step'))
    return {'trade':trade,'execution':execution,'direction':direction,'entry_price':entry,
            'initial_quantity':initial,'renewed_quantity':renewed,'remaining_quantity':remaining,
            'quantity_increment':lot,'net_position':net}


def _window_values(history,layer,path,asof_ms,max_age_ms):
    rows=history.get(layer,[]) if isinstance(history,dict) else []
    by_time={}
    for row in rows:
        if not isinstance(row,dict): continue
        t=row.get('available_ms')
        if type(t) is not int or t>asof_ms or asof_ms-t>max_age_ms: continue
        v=row.get('payload',{})
        for key in path.split('.'): v=v.get(key) if isinstance(v,dict) else None
        if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(float(v)): by_time[t]=float(v)
    return sorted(by_time.items())


def _consecutive_sign(values,sign):
    count=0
    for _,v in reversed(values):
        if sign*v>0: count+=1
        else: break
    return count


def _field(payloads,keys):
    for payload in payloads:
        if not isinstance(payload,dict): continue
        for key in keys:
            v=payload.get(key)
            if v is not None: return v
    return None


def assess_f5(dependency_records, *, asof_ms, rhs1_trade_record=None,
              lhs5_execution_record=None, dependency_history=None, config=None):
    """Return three F5 individual assessments from dependencies and actual records only."""
    if type(asof_ms) is not int or asof_ms<0: raise ValueError('asof_ms must be a nonnegative integer')
    config=config or {}; history=dependency_history or {}; dependency_records=dependency_records or {}
    max_lhs=int(config.get('max_lhs_age_ms',3000)); max_rhs=int(config.get('max_rhs_age_ms',120000))
    ages={x:max_lhs for x in ('LHS1','LHS2','LHS3','LHS4')}; ages.update({x:max_rhs for x in ('RHS5','RHS4','RHS3','RHS2')})
    records={}; statuses={}
    for layer in MARKET_LAYERS: records[layer],statuses[layer]=_payload(dependency_records.get(layer),asof_ms,ages[layer])
    lhs1=records['LHS1'] or {}; lhs2=records['LHS2'] or {}; lhs3=records['LHS3'] or {}; lhs4=records['LHS4'] or {}
    rhs4=records['RHS4'] or {}; rhs3=records['RHS3'] or {}; rhs2=records['RHS2'] or {}
    one=rhs4.get('timeframes',{}).get('1',{}) if isinstance(rhs4.get('timeframes',{}),dict) else {}
    trade=_trade_state(rhs1_trade_record,lhs5_execution_record)
    direction=trade['direction']; entry=trade['entry_price']; current=lhs1.get('price')
    if current is None and lhs1.get('bid') is not None and lhs1.get('ask') is not None:
        current=(float(lhs1['bid'])+float(lhs1['ask']))/2.0
    balance=None
    if direction in (-1,1) and entry is not None and current is not None:
        balance=direction*(_num(current,'current_price')-_num(entry,'renewed_entry_price'))
    flow=lhs2.get('flow_imbalance')
    supportive_flow=direction*_num(flow,'flow_imbalance') if direction in (-1,1) and flow is not None else None
    adverse_flow=-supportive_flow if supportive_flow is not None else None
    support_hist=_window_values(history,'LHS2','flow_imbalance',asof_ms,max_lhs)
    supportive_run=_consecutive_sign(support_hist,direction) if direction in (-1,1) else None
    adverse_run=_consecutive_sign(support_hist,-direction) if direction in (-1,1) else None
    close_change=one.get('close_change')
    candle_support=direction*_num(close_change,'1m_close_change') if direction in (-1,1) and close_change is not None else None
    candle_range=one.get('range')
    remaining_range=_field([rhs2,rhs3,rhs4],('remaining_directional_range','remaining_positive_range','remaining_favourable_range'))
    if remaining_range is not None: remaining_range=_num(remaining_range,'remaining_directional_range')
    trade_open=trade['remaining_quantity'] is not None and float(trade['remaining_quantity'])>0
    trade_context_valid=(trade_open and direction in (-1,1) and entry is not None and current is not None and trade['initial_quantity'] is not None and trade['remaining_quantity'] is not None)

    # F5.1: renewed order-flow-led adverse boundary and SL distance.
    sl_permissible=_field([lhs3,lhs4],('sl_permissible_adverse_range','permissible_adverse_range','sl_adverse_boundary_distance'))
    sl_safe=_field([lhs3,lhs4],('sl_safe_distance','safe_sl_distance','sl_distance'))
    sl_trigger_distance=_field([lhs3,lhs4],('sl_trigger_distance','sl_trigger_boundary_distance'))
    sl_status='UNKNOWN_NO_TRADE_CONTEXT'
    sl_boundary_price=None; adverse_excursion=None
    if trade_context_valid:
        adverse_excursion=max(0.0,-balance)
        if sl_permissible is not None:
            lim=_num(sl_permissible,'sl_permissible_adverse_range')
            if lim<0: raise ValueError('SL permissible range must be nonnegative')
            sl_boundary_price=_num(entry,'entry_price')-direction*lim
            sl_status='WITHIN_PERMISSIBLE_ADVERSE_RANGE' if adverse_excursion<=lim else 'ADVERSE_RANGE_BREACHED'
        else:
            sl_status='UNKNOWN_LHS3_PERMISSIBLE_SL_RANGE_NOT_EMITTED'
    adverse_context_valid=(statuses['LHS2']=='VALID' and statuses['LHS3']=='VALID' and direction in (-1,1) and adverse_flow is not None)
    f51={'status':'NO_OPEN_POSITION' if not trade_open else 'VALID' if adverse_context_valid and sl_permissible is not None else 'PARTIAL' if adverse_context_valid else 'UNKNOWN',
         'actual_position_direction':direction,'trade_open':trade_open,'renewed_entry_price':entry,'current_price':current,
         'position_relative_balance':balance,'adverse_price_excursion':adverse_excursion,
         'renewed_adverse_flow_pressure':adverse_flow,'renewed_adverse_flow_history_count':adverse_run,
         'renewed_adverse_flow_velocity':None,'renewed_adverse_flow_acceleration':None,
         'one_minute_adverse_candle_range':candle_range,'one_minute_adverse_close_displacement':None if close_change is None or direction is None else -direction*float(close_change),
         'sl_permissible_adverse_range':sl_permissible,'sl_safe_distance':sl_safe,
         'sl_trigger_distance':sl_trigger_distance,'sl_boundary_price':sl_boundary_price,
         'sl_management_state':sl_status,
         'actual_sl_order_state':{k:trade['execution'].get(k) for k in ('sl_status','sl_order_price','sl_filled_qty','sl_fill_price') if k in trade['execution']},
         'required_but_unavailable':['P1/P2 pressure dynamics if not emitted','calibrated adverse-flow persistence conditions','LHS3 permissible SL range if not emitted'] if sl_permissible is None else []}

    # F5.2: renewed supportive order-flow-led TP; candle structure is a range/validity cap/context.
    tp_flow_range=_field([lhs3,lhs4],('tp_permissible_supportive_flow_range','permissible_tp_flow_range','target_flow_extension'))
    tp_safe=_field([lhs3,lhs4],('tp_safe_distance','safe_tp_distance','opposite_order_safe_distance'))
    tp_target_distance=None
    if tp_flow_range is not None:
        tp_target_distance=_num(tp_flow_range,'tp_permissible_supportive_flow_range')
        if tp_target_distance<0: raise ValueError('TP permissible flow range must be nonnegative')
        if remaining_range is not None: tp_target_distance=min(tp_target_distance,max(0.0,remaining_range))
    tp_target_price=(_num(entry,'renewed_entry_price')+direction*tp_target_distance
                     if trade_open and entry is not None and direction in (-1,1) and tp_target_distance is not None else None)
    if supportive_flow is None: tp_flow_state='UNKNOWN_NO_DIRECTIONAL_FLOW_OR_TRADE_SIDE'
    elif supportive_flow>0: tp_flow_state='SUPPORTIVE_RENEWED_ORDER_FLOW'
    elif supportive_flow<0: tp_flow_state='INVERSE_OR_UNSUPPORTIVE_RENEWED_ORDER_FLOW'
    else: tp_flow_state='NEUTRAL_RENEWED_ORDER_FLOW'
    candle_state='UNKNOWN' if candle_support is None else ('CANDLE_CONTEXT_SUPPORTIVE' if candle_support>0 else 'CANDLE_CONTEXT_NOT_SUPPORTIVE' if candle_support<0 else 'CANDLE_CONTEXT_NEUTRAL')
    tp_context_valid=(statuses['LHS2']=='VALID' and statuses['LHS3']=='VALID' and statuses['RHS2']=='VALID' and statuses['RHS3']=='VALID' and statuses['RHS4']=='VALID' and remaining_range is not None and candle_support is not None)
    f52={'status':'NO_OPEN_POSITION' if not trade_open else 'VALID' if supportive_flow is not None and tp_flow_range is not None and tp_context_valid else 'PARTIAL' if supportive_flow is not None else 'UNKNOWN',
         'renewed_supportive_flow_pressure':supportive_flow,'renewed_supportive_flow_history_count':supportive_run,
         'supportive_aggressive_volume':(lhs2.get('buy_volume') if direction==1 else lhs2.get('sell_volume')) if direction in (-1,1) else None,
         'inverse_aggressive_volume':(lhs2.get('sell_volume') if direction==1 else lhs2.get('buy_volume')) if direction in (-1,1) else None,
         'trade_open':trade_open,'renewed_tp_flow_state':tp_flow_state,'one_minute_candle_support':candle_support,
         'one_minute_candle_context_state':candle_state,'one_minute_candle_range':candle_range,
         'remaining_rhs_directional_range':remaining_range,'tp_permissible_supportive_flow_range':tp_flow_range,
         'tp_safe_distance':tp_safe,'tp_target_distance':tp_target_distance,'tp_target_price':tp_target_price,
         'actual_target_order_state':{k:trade['execution'].get(k) for k in ('tp_status','target_order_price','target_order_qty','target_filled_qty','target_fill_price') if k in trade['execution']},
         'target_distance_status':'AVAILABLE' if tp_target_distance is not None and tp_context_valid else 'PARTIAL_CANDLE_OR_REMAINING_RANGE_CONTEXT_MISSING' if tp_target_distance is not None else 'UNKNOWN_LHS3_TP_FLOW_RANGE_NOT_EMITTED',
         'priority_rule':'order_flow_primary; one_minute_candlestick_context_and_RHS_remaining_range_are_constraints_not_primary_TP_generator'}

    # F5.3: variable target quantity must be below initial quantity and within actual remaining exposure.
    initial=trade['initial_quantity']; remaining=trade['remaining_quantity']; lot=trade['quantity_increment']
    quantity_proposal=_field([lhs3,lhs4],('tp_target_quantity','target_quantity_proposal','renewed_target_quantity'))
    qty_cap=None; adjusted_qty=None; qty_state='UNKNOWN_NO_TYPED_QUANTITY_CONTEXT'
    if trade_open and initial is not None and remaining is not None:
        initial=_num(initial,'initial_position_quantity'); remaining=_num(remaining,'remaining_position_quantity')
        if lot is not None:
            lot=_num(lot,'quantity_increment')
            if lot<=0: raise ValueError('quantity increment must be positive')
            qty_cap=max(0.0,min(remaining,initial-lot))
            if quantity_proposal is not None:
                proposal=_num(quantity_proposal,'tp_target_quantity_proposal')
                if proposal<0: raise ValueError('target quantity proposal cannot be negative')
                capped=min(proposal,qty_cap)
                adjusted_qty=math.floor((capped+1e-12)/lot)*lot
                qty_state='VALID_REDUCED_TARGET_QUANTITY' if adjusted_qty>0 and adjusted_qty<initial and adjusted_qty<=remaining else 'NO_POSITIVE_SUBINITIAL_QUANTITY_AVAILABLE'
            else:
                qty_state='UNKNOWN_LHS3_TARGET_QUANTITY_PROPOSAL_NOT_EMITTED'
        else:
            qty_state='UNKNOWN_QUANTITY_INCREMENT_NOT_EMITTED'
    f53={'status':'NO_OPEN_POSITION' if not trade_open else 'VALID' if adjusted_qty is not None and adjusted_qty>0 else 'PARTIAL' if qty_cap is not None else 'UNKNOWN',
         'initial_position_quantity':initial,'renewed_position_quantity':trade['renewed_quantity'],
         'actual_remaining_position_quantity':remaining,'quantity_increment':lot,
         'maximum_permissible_reduced_target_quantity':qty_cap,
         'dependency_target_quantity_proposal':quantity_proposal,
         'adjusted_target_quantity':adjusted_qty,'target_quantity_state':qty_state,
         'quantity_constraints':{'target_quantity_strictly_below_initial':True,'target_quantity_not_above_actual_remaining':True},
         'execution_state':'REQUIRES_LHS5_ACK_FILL_PARTIAL_FILL_AND_CANCEL_RECONCILIATION'}

    return {'function':'F5','release':'V22','asof_ms':asof_ms,'individual_intelligence_only':True,
            'consumed_layers':sorted(k for k,v in records.items() if v is not None),'layer_status':statuses,
            'F5.1':f51,'F5.2':f52,'F5.3':f53,
            'no_function_outputs_consumed':True,'no_orders_submitted':True,
            'first_order_dependency_only':True,'trade_open':trade_open}


def assess_f5_from_engine(engine, *, asof_ms, rhs1_trade_record=None,
                          lhs5_execution_record=None, dependency_history=None, config=None):
    latest=engine.s.get('latest',{})
    records={layer:{'available_ms':row['available_ms'],'payload':row['payload']}
             for layer,row in latest.items() if layer in MARKET_LAYERS}
    return assess_f5(records,asof_ms=asof_ms,rhs1_trade_record=rhs1_trade_record,
                     lhs5_execution_record=lhs5_execution_record,dependency_history=dependency_history,config=config)


def audit_f5_v22():
    registry=json.loads(FEATURES_PATH.read_text()); spec=json.loads(SPEC_PATH.read_text())
    inheritance=json.loads(INHERITANCE_PATH.read_text())
    actual=len(registry['F5']); expected=inheritance['functions']['F5']['canonical_market_feature_count']
    if actual!=expected: raise ValueError(f'F5 cumulative feature count expected {expected}, got {actual}')
    if [r['id'] for r in spec['functional_responsibilities']]!=['F5.1','F5.2','F5.3']:
        raise ValueError('F5 must contain three independent responsibilities')
    if any('source_function' in x for x in registry['F5']): raise ValueError('F5 cannot consume function outputs')
    return {'release':'V22','F5_features':actual,'F5_encoded_input_width':2*actual,
            'F5_parameter_requirements':len(spec['additional_dependency_requirements']),
            'F5_functional_responsibilities':['F5.1','F5.2','F5.3'],
            'cumulative_dependencies_inherited_from':'F1-F4','direct_function_model_outputs_consumed':False,
            'shared_training_files_changed':False,'audit':'passed'}
