import json, unittest
from pathlib import Path
from g1.f4_intelligence_v22 import assess_f4, audit_f4_v22
from g1.training import validate_registry
ROOT=Path(__file__).resolve().parents[1]
class F4V22Tests(unittest.TestCase):
 def setUp(self):
  self.records={
   'LHS1':{'available_ms':59000,'payload':{'price':99,'bid':98.75,'ask':99,'bid_depth':10,'ask_depth':8,'buy_qty':5,'sell_qty':8}},
   'LHS2':{'available_ms':59000,'payload':{'flow_imbalance':-.25,'buy_volume':5,'sell_volume':8,'ask_depth':8,'bid_depth':10,'resting_imbalance':.1,'midpoint':98.875,'mid_velocity':-.1,'window_count':5}},
   'LHS3':{'available_ms':59000,'payload':{'book_valid':True,'window_ready':True,'flow_known':True,'spread_valid':True}},
   'LHS4':{'available_ms':59000,'payload':{'flow_imbalance':-.25,'resting_imbalance':.1}},
   'RHS5':{'available_ms':60000,'payload':{'open':100,'high':100.5,'low':98.5,'close':99,'volume':100}},
   'RHS4':{'available_ms':60000,'payload':{'timeframes':{'1':{'open':100,'high':100.5,'low':98.5,'close':99,'range':2,'close_change':-1}}}},
   'RHS3':{'available_ms':60000,'payload':{'contiguous':True,'timeframes':{'1':{'direction':-1}}}},
   'RHS2':{'available_ms':60000,'payload':{'direction':-1}} }
  self.trade={'payload':{'trade_id':'t1','entry_side':'long','net_position':1,'entry_price':100}}
  self.exec={'payload':{'pending_order_count':1,'order_events':[]}}
 def test_cumulative_registry_and_audit(self):
  reg=json.loads((ROOT/'config/features.json').read_text()); validate_registry(reg)
  self.assertEqual(audit_f4_v22()['F4_features'],len(reg['F4']))
  self.assertTrue(audit_f4_v22()['F4_dependency_candidates']==288)
  self.assertFalse(any('source_function' in x for x in reg['F4']))
 def test_inverse_concurrence_and_side_aggression(self):
  x=assess_f4(self.records,asof_ms=60000,rhs1_trade_record=self.trade,lhs5_execution_record=self.exec,
              config={'inverse_flow_threshold':.1,'inverse_candle_displacement_threshold':.5})
  self.assertEqual(x['F4.1']['flow_candle_concurrence'],'INVERSE_FLOW_AND_CANDLE_CONCURRENT')
  self.assertEqual(x['F4.2']['aggression_proxy_dominance'],'ASK_SIDE_AGGRESSION_PROXY_DOMINANT')
  self.assertEqual(x['F4.3']['actual_flow_aligned'],False)
  self.assertTrue(x['no_function_outputs_consumed'])
 def test_f4_does_not_use_f1_model_fields_as_trade_direction(self):
  trade={'payload':{'original_direction':1,'approved_direction':1}}
  x=assess_f4(self.records,asof_ms=60000,rhs1_trade_record=trade)
  self.assertEqual(x['F4.1']['flow_candle_concurrence'],'UNKNOWN')
  self.assertEqual(x['F4.3']['rejoin_assessment'],'UNKNOWN_INCOMPLETE_DEPENDENCIES')
 def test_stale_and_future_data_fail_closed(self):
  stale=dict(self.records); stale['LHS2']={'available_ms':1,'payload':self.records['LHS2']['payload']}
  x=assess_f4(stale,asof_ms=60000,rhs1_trade_record=self.trade)
  self.assertEqual(x['F4.1']['flow_candle_concurrence'],'UNKNOWN')
  future=dict(self.records); future['RHS4']={'available_ms':60001,'payload':self.records['RHS4']['payload']}
  x=assess_f4(future,asof_ms=60000,rhs1_trade_record=self.trade)
  self.assertEqual(x['F4.1']['flow_candle_concurrence'],'UNKNOWN')
 def test_rejoin_projection_uses_dependencies_only(self):
  hist={'LHS2':[{'available_ms':59000,'payload':{'flow_imbalance':.1}},{'available_ms':59500,'payload':{'flow_imbalance':.3}}]}
  r=json.loads(json.dumps(self.records)); r['LHS2']['payload']['flow_imbalance']=.3
  r['RHS4']['payload']['timeframes']['1']['close_change']=.5; r['RHS3']['payload']['timeframes']['1']['direction']=1
  r['RHS2']['payload']['direction']=1; r['RHS2']['payload']['remaining_directional_range']=4
  x=assess_f4(r,asof_ms=60000,rhs1_trade_record=self.trade,dependency_history=hist)
  self.assertEqual(x['F4.3']['rejoin_assessment'],'REJOIN_ASSESSMENT_ELIGIBLE')
if __name__=='__main__': unittest.main()
