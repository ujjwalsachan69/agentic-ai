import json, unittest
from pathlib import Path
from g1.f5_intelligence_v22 import assess_f5, audit_f5_v22
from g1.training import validate_registry
ROOT=Path(__file__).resolve().parents[1]
class F5V22Tests(unittest.TestCase):
 def setUp(self):
  self.records={
   'LHS1':{'available_ms':60000,'payload':{'price':98,'bid':97.75,'ask':98,'bid_depth':20,'ask_depth':18,'buy_qty':10,'sell_qty':5}},
   'LHS2':{'available_ms':60000,'payload':{'flow_imbalance':-.3,'buy_volume':5,'sell_volume':10,'bid_depth':20,'ask_depth':18,'spread_ticks':1}},
   'LHS3':{'available_ms':60000,'payload':{'book_valid':True,'window_ready':True,'flow_known':True,'sl_permissible_adverse_range':2,'sl_safe_distance':2.25,'tp_permissible_supportive_flow_range':4,'tp_target_quantity':5}},
   'LHS4':{'available_ms':60000,'payload':{'flow_imbalance':-.3,'resting_imbalance':.1}},
   'RHS5':{'available_ms':60000,'payload':{'open':100,'high':101,'low':97,'close':98,'volume':100}},
   'RHS4':{'available_ms':60000,'payload':{'timeframes':{'1':{'open':100,'high':101,'low':97,'close':98,'range':4,'close_change':-2}}}},
   'RHS3':{'available_ms':60000,'payload':{'contiguous':True,'timeframes':{'1':{'direction':-1}}}},
   'RHS2':{'available_ms':60000,'payload':{'direction':-1,'remaining_directional_range':3}} }
  self.trade={'payload':{'trade_id':'t5','renewed_entry_side':'long','renewed_entry_price':100,'initial_position_qty':10,'renewed_position_qty':7,'quantity_increment':1}}
  self.execution={'payload':{'net_position':7,'remaining_position_qty':7,'sl_status':'working','tp_status':'working'}}
 def test_f5_registry_and_responsibilities(self):
  reg=json.loads((ROOT/'config/features.json').read_text()); validate_registry(reg)
  audit=audit_f5_v22(); self.assertEqual(audit['F5_features'],len(reg['F5']))
  self.assertEqual(audit['F5_functional_responsibilities'],['F5.1','F5.2','F5.3'])
  spec=json.loads((ROOT/'config/f5_intelligence_specification.json').read_text())
  self.assertEqual(spec['additional_dependency_requirement_count'],len(spec['additional_dependency_requirements']))
  self.assertTrue(spec['dependency_inheritance']['inherits_from']==['F1','F2','F3','F4'])
 def test_sl_boundary_uses_renewed_position_and_adverse_flow(self):
  x=assess_f5(self.records,asof_ms=60000,rhs1_trade_record=self.trade,lhs5_execution_record=self.execution)
  self.assertEqual(x['F5.1']['sl_management_state'],'WITHIN_PERMISSIBLE_ADVERSE_RANGE')
  self.assertEqual(x['F5.1']['sl_boundary_price'],98.0)
  self.assertEqual(x['F5.1']['sl_safe_distance'],2.25)
 def test_tp_is_flow_led_and_candle_range_caps_it(self):
  r=json.loads(json.dumps(self.records)); r['LHS2']['payload']['flow_imbalance']=.3
  r['RHS4']['payload']['timeframes']['1']['close_change']=.5
  x=assess_f5(r,asof_ms=60000,rhs1_trade_record=self.trade,lhs5_execution_record=self.execution)
  self.assertEqual(x['F5.2']['renewed_tp_flow_state'],'SUPPORTIVE_RENEWED_ORDER_FLOW')
  self.assertEqual(x['F5.2']['tp_target_distance'],3.0)
  self.assertEqual(x['F5.2']['tp_target_price'],103.0)
  self.assertEqual(x['F5.2']['priority_rule'].split(';')[0],'order_flow_primary')
 def test_variable_target_quantity_is_reduced_and_capped(self):
  r=json.loads(json.dumps(self.records)); r['LHS2']['payload']['flow_imbalance']=.3
  x=assess_f5(r,asof_ms=60000,rhs1_trade_record=self.trade,lhs5_execution_record=self.execution)
  self.assertEqual(x['F5.3']['adjusted_target_quantity'],5.0)
  self.assertLess(x['F5.3']['adjusted_target_quantity'],x['F5.3']['initial_position_quantity'])
  self.assertLessEqual(x['F5.3']['adjusted_target_quantity'],x['F5.3']['actual_remaining_position_quantity'])
 def test_target_quantity_cannot_exceed_remaining_or_initial(self):
  r=json.loads(json.dumps(self.records)); r['LHS3']['payload']['tp_target_quantity']=9
  x=assess_f5(r,asof_ms=60000,rhs1_trade_record=self.trade,lhs5_execution_record=self.execution)
  self.assertEqual(x['F5.3']['adjusted_target_quantity'],7.0)
 def test_missing_producers_fail_closed(self):
  r=json.loads(json.dumps(self.records)); r['LHS3']['payload'].pop('sl_permissible_adverse_range'); r['LHS3']['payload'].pop('tp_permissible_supportive_flow_range'); r['LHS3']['payload'].pop('tp_target_quantity')
  x=assess_f5(r,asof_ms=60000,rhs1_trade_record=self.trade,lhs5_execution_record=self.execution)
  self.assertEqual(x['F5.1']['sl_management_state'],'UNKNOWN_LHS3_PERMISSIBLE_SL_RANGE_NOT_EMITTED')
  self.assertEqual(x['F5.2']['target_distance_status'],'UNKNOWN_LHS3_TP_FLOW_RANGE_NOT_EMITTED')
  self.assertEqual(x['F5.3']['target_quantity_state'],'UNKNOWN_LHS3_TARGET_QUANTITY_PROPOSAL_NOT_EMITTED')
 def test_flat_position_is_not_managed_as_an_open_trade(self):
  execution={'payload':{'net_position':0,'remaining_position_qty':0,'sl_status':'filled'}}
  x=assess_f5(self.records,asof_ms=60000,rhs1_trade_record=self.trade,lhs5_execution_record=execution)
  self.assertFalse(x['trade_open'])
  self.assertEqual(x['F5.1']['status'],'NO_OPEN_POSITION')
  self.assertEqual(x['F5.2']['status'],'NO_OPEN_POSITION')
  self.assertEqual(x['F5.3']['status'],'NO_OPEN_POSITION')
 def test_missing_lot_increment_is_not_inferred(self):
  trade={'payload':{'trade_id':'t5','renewed_entry_side':'long','renewed_entry_price':100,'initial_position_qty':10,'renewed_position_qty':7}}
  x=assess_f5(self.records,asof_ms=60000,rhs1_trade_record=trade,lhs5_execution_record=self.execution)
  self.assertIsNone(x['F5.3']['adjusted_target_quantity'])
  self.assertEqual(x['F5.3']['target_quantity_state'],'UNKNOWN_QUANTITY_INCREMENT_NOT_EMITTED')
 def test_stale_and_future_data_fail_closed(self):
  r=dict(self.records); r['LHS2']={'available_ms':1,'payload':self.records['LHS2']['payload']}
  x=assess_f5(r,asof_ms=60000,rhs1_trade_record=self.trade,lhs5_execution_record=self.execution)
  self.assertIsNone(x['F5.1']['renewed_adverse_flow_pressure'])
  r=dict(self.records); r['RHS4']={'available_ms':60001,'payload':self.records['RHS4']['payload']}
  x=assess_f5(r,asof_ms=60000,rhs1_trade_record=self.trade,lhs5_execution_record=self.execution)
  self.assertEqual(x['layer_status']['RHS4'],'FUTURE_DATA')
if __name__=='__main__': unittest.main()
