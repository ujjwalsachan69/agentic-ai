import json
import unittest
from pathlib import Path
from g1.pipeline import Engine
from g1.f3_intelligence_v22 import audit_f3_v22, evaluate_f3_territory, position_relative_balance
from g1.training import validate_registry

ROOT = Path(__file__).resolve().parents[1]


class F3V22CompatibilityTests(unittest.TestCase):
    def test_cumulative_registry_and_audit(self):
        registry = json.loads((ROOT / 'config' / 'features.json').read_text())
        validate_registry(registry)
        self.assertEqual(len(registry['F1']), 22)
        self.assertEqual(len(registry['F2']), 34)
        self.assertEqual(len(registry['F3']), 56)
        self.assertTrue(all(x['layer'].startswith('RHS') for x in registry['F1']))
        self.assertTrue(all(x['layer'].startswith('LHS') for x in registry['F2']))
        self.assertFalse(any('source_function' in x for x in registry['F1'] + registry['F2'] + registry['F3']))
        self.assertEqual(audit_f3_v22()['F3_contract_parameters'], 73)

    def test_position_relative_balance_and_territories(self):
        self.assertEqual(position_relative_balance(100, 102, 1), 2)
        self.assertEqual(position_relative_balance(100, 98, -1), 2)
        sl = evaluate_f3_territory(entry_price=100, current_price=98,
            position_direction=1, sl_permissible_adverse_range=3,
            tp_permissible_positive_range=5)
        self.assertEqual(sl['territory'], 'SL_NEGATIVE_TERRITORY')
        self.assertEqual(sl['sl_boundary_price'], 97)
        tp = evaluate_f3_territory(entry_price=100, current_price=103,
            position_direction=1, sl_permissible_adverse_range=3,
            tp_permissible_positive_range=5)
        self.assertEqual(tp['territory'], 'TP_POSITIVE_TERRITORY')
        self.assertEqual(tp['tp_boundary_price'], 105)

    def test_f3_resolves_inherited_canonical_dependencies(self):
        registry = json.loads((ROOT / 'config' / 'features.json').read_text())
        engine = Engine({'instrument':'MNQ','tick_size':0.25,'rhs_timestamp':'close',
                         'lhs_window':3,'lhs_min_count':2,'max_lhs_gap_ms':3000,
                         'rhs_window':10,'rhs_timeframes':[1,3,5],'batch_events':3})
        engine.s['latest'] = {
          'LHS1': {'available_ms':1000,'payload':{'price':20000.0,'bid':19999.75,'ask':20000.25,'bid_depth':12.0,'ask_depth':9.0,'buy_qty':4.0,'sell_qty':2.0,'cancel_bid_qty':1.0,'cancel_ask_qty':2.0,'add_bid_qty':3.0,'add_ask_qty':4.0,'execute_bid_qty':2.0,'execute_ask_qty':1.0}},
          'LHS2': {'available_ms':1000,'payload':{'spread_ticks':2.0,'midpoint':20000.0,'mid_velocity':0.1,'resting_imbalance':0.14,'flow_imbalance':0.33,'buy_volume':4.0,'sell_volume':2.0,'cancel_bid_qty':1.0,'cancel_ask_qty':2.0,'add_bid_qty':3.0,'add_ask_qty':4.0,'execute_bid_qty':2.0,'execute_ask_qty':1.0}},
          'LHS3': {'available_ms':1000,'payload':{'book_valid':True,'window_ready':True,'flow_known':True,'spread_valid':True}},
          'LHS4': {'available_ms':1000,'payload':{'flow_imbalance':0.33,'resting_imbalance':0.14,'conditions':{'window_ready':True,'book_valid':True}}},
          'RHS5': {'available_ms':1000,'payload':{'open':20000.0,'high':20001.0,'low':19999.5,'close':20000.5,'volume':150.0}},
          'RHS4': {'available_ms':1000,'payload':{'timeframes':{'1':{'range':1.5,'close_change':0.25,'close':20000.5,'volume':150.0},'3':{'open':20000.0,'high':20001.0,'low':19999.5,'close':20000.5,'volume':150.0},'5':{'open':20000.0,'high':20001.0,'low':19999.5,'close':20000.5,'volume':150.0}}}},
          'RHS3': {'available_ms':1000,'payload':{'contiguous':True,'timeframes':{'1':{'direction':1}}}},
          'RHS2': {'available_ms':1000,'payload':{'direction':1}}
        }
        values = engine.features(3, registry, 1000)
        self.assertEqual(values['best_bid'], 19999.75)
        self.assertEqual(values['aggressive_buy_qty'], 4.0)
        self.assertEqual(values['mid_velocity'], 0.1)
        self.assertEqual(values['book_valid'], True)
        self.assertEqual(values['bar_open'], 20000.0)
        self.assertEqual(values['close_change_1m'], 0.25)
        self.assertEqual(values['rhs_contiguous'], True)
        self.assertEqual(len(values), 56)

    def test_invalid_ranges_fail_closed(self):
        with self.assertRaises(ValueError):
            evaluate_f3_territory(entry_price=100,current_price=101,position_direction=0,
                sl_permissible_adverse_range=3,tp_permissible_positive_range=5)
        with self.assertRaises(ValueError):
            evaluate_f3_territory(entry_price=100,current_price=101,position_direction=1,
                sl_permissible_adverse_range=-1,tp_permissible_positive_range=5)


if __name__ == '__main__':
    unittest.main()
