import json, unittest
from pathlib import Path
from g1.pipeline import Engine
from g1.training import validate_registry
from g1.v22_architecture import audit_v22_architecture
from g1.function_linkage_v19 import validate_v19_linkages
ROOT=Path(__file__).resolve().parents[1]
class V22DependencyInheritanceTests(unittest.TestCase):
 def setUp(self):
  self.registry=json.loads((ROOT/'config/features.json').read_text())
  self.inherit=json.loads((ROOT/'config/dependency_inheritance_v22.json').read_text())
  self.linkage=json.loads((ROOT/'config/function_linkages_v19.json').read_text())
 def test_first_order_function_boundaries(self):
  validate_registry(self.registry)
  self.assertTrue(all(x['layer'].startswith('RHS') for x in self.registry['F1']))
  self.assertTrue(all(x['layer'].startswith('LHS') for x in self.registry['F2']))
  for fn in ('F1','F2','F3','F4','F5'):
   self.assertFalse(any('source_function' in x for x in self.registry[fn]))
  self.assertEqual(validate_v19_linkages(self.registry,self.linkage)['F1_F2_pair_scope'],'second_order_function_rl_only')
  self.assertTrue(self.linkage['dependency_edges'])
  self.assertTrue(all(e['scope']=='first_order_canonical_dependency' for e in self.linkage['dependency_edges']))
  self.assertTrue(all(e['scope']=='second_order_function_rl_only' for e in self.linkage['function_edges']))
  self.assertEqual(self.linkage['function_rl_pairs'],[f'F{i}-F{i+1}' for i in range(1,7)])
 def test_cumulative_dependency_inheritance(self):
  paths=lambda fn:{(x['layer'],x['path']) for x in self.registry[fn]}
  self.assertTrue(paths('F1')|paths('F2') <= paths('F3'))
  self.assertTrue(paths('F3') <= paths('F4'))
  self.assertTrue(paths('F4') <= paths('F5'))
  self.assertEqual(len(self.registry['F1']),22)
  self.assertEqual(len(self.registry['F2']),34)
  self.assertEqual(len(self.registry['F3']),56)
  self.assertEqual(len(self.registry['F4']),59)
  self.assertEqual(len(self.registry['F5']),59)
  self.assertTrue(audit_v22_architecture()['shared_training_integrity']=='PASS')
 def test_engine_only_resolves_layer_inputs(self):
  engine=Engine({'instrument':'MNQ','tick_size':.25,'rhs_timestamp':'close','lhs_window':3,'lhs_min_count':2,
                 'max_lhs_gap_ms':3000,'rhs_window':20,'rhs_timeframes':[1,3,5],'batch_events':100})
  # Seed one record for each available dependency layer using the exact V20 payload contract.
  payloads={
   'LHS1':{'price':100,'bid':99.75,'ask':100,'bid_depth':10,'ask_depth':8,'buy_qty':5,'sell_qty':2,'cancel_bid_qty':1,'cancel_ask_qty':1,'add_bid_qty':2,'add_ask_qty':2,'execute_bid_qty':1,'execute_ask_qty':1},
   'LHS2':{'spread_ticks':1,'midpoint':99.875,'mid_change':.1,'mid_velocity':.1,'resting_imbalance':.1,'flow_imbalance':.4,'buy_volume':5,'sell_volume':2,'cancel_bid_qty':1,'cancel_ask_qty':1,'add_bid_qty':2,'add_ask_qty':2,'execute_bid_qty':1,'execute_ask_qty':1,'window_count':3,'sequence_gap':False,'bid_depth':10,'ask_depth':8},
   'LHS3':{'book_valid':True,'window_ready':True,'flow_known':True,'spread_valid':True},
   'LHS4':{'flow_imbalance':.4,'resting_imbalance':.1,'conditions':{'window_ready':True,'book_valid':True}},
   'RHS5':{'open':100,'high':101,'low':99,'close':100.5,'volume':100},
   'RHS4':{'timeframes':{'1':{'open':100,'high':101,'low':99,'close':100.5,'volume':100,'range':2,'close_change':.5},'3':{'open':100,'high':101,'low':99,'close':100.5,'volume':100},'5':{'open':100,'high':101,'low':99,'close':100.5,'volume':100}}},
   'RHS3':{'timeframes':{'1':{'direction':1}},'contiguous':True},
   'RHS2':{'direction':1,'timeframes':{},'status':'KNOWN'} }
  for layer,payload in payloads.items(): engine.s['latest'][layer]={'available_ms':60000,'payload':payload}
  for fn in range(1,6):
   values=engine.features(fn,self.registry,60000)
   self.assertEqual(set(values),{x['name'] for x in self.registry[f'F{fn}']})
  with self.assertRaises(TypeError): engine.features(2,self.registry,60000,{'F1':{}})
if __name__=='__main__': unittest.main()
