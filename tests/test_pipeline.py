import unittest,tempfile,csv,json
from pathlib import Path
from g1.pipeline import Engine,Store,digest
from g1.io import peek
C={'instrument':'MNQ','tick_size':.25,'rhs_timestamp':'close','lhs_window':3,'lhs_min_count':2,'max_lhs_gap_ms':3000,'rhs_window':10,'rhs_timeframes':[1,3,5],'batch_events':3}
def lhs(t,seq=0): return {'kind':'LHS1','instrument':'MNQ','ts_ms':str(t),'seq':str(seq),'price':'20000','bid':'19999.75','ask':'20000.25','bid_depth':'10','ask_depth':'5','buy_qty':'2','sell_qty':'1'}
def rhs(t): return {'kind':'RHS5','instrument':'MNQ','ts_ms':str(t),'open':'20000','high':'20000.5','low':'19999.5','close':'20000.25','volume':'10'}
class Tests(unittest.TestCase):
 def test_layers(self):
  e=Engine(C); self.assertEqual([x['layer'] for x in e.process(e.validate(rhs(60000)))],['RHS5','RHS4','RHS3','RHS2']); out=e.process(e.validate(lhs(61000))); self.assertEqual(out[-1]['payload']['status'],'UNKNOWN'); out=e.process(e.validate(lhs(62000))); self.assertEqual(out[-1]['payload']['status'],'KNOWN')
 def test_no_future(self):
  e=Engine(C); e.process(e.validate(lhs(1000))); reg={'F1':[{'name':'x','layer':'LHS1','path':'price','max_age_ms':3000}]}; self.assertIsNone(e.features(1,reg,999)['x']); self.assertEqual(e.features(1,reg,1000)['x'],20000)
 def test_gap(self):
  e=Engine(C); e.process(e.validate(lhs(1000))); e.process(e.validate(lhs(2000))); self.assertEqual(e.process(e.validate(lhs(10000)))[-1]['payload']['status'],'UNKNOWN')
 def test_late(self):
  e=Engine(C); e.process(e.validate(lhs(1000))); 
  with self.assertRaises(ValueError): e.process(e.validate(rhs(60000-60000)))
 def test_open_time(self):
  e=Engine(dict(C,rhs_timestamp='open')); r=e.validate(rhs(60000)); self.assertEqual(r['available_ms'],120000)
 def test_partial_line(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.csv'; p.write_bytes(b'instrument,ts_ms,price\nMNQ,1000,'); self.assertIsNone(peek(p,{},'LHS1',Engine(C),True))
 def test_checkpoint_config(self):
  with tempfile.TemporaryDirectory() as d:
   s=Store(d); self.assertEqual(s.load(digest(C))[0],0); s.db.close()
 def test_ledger_groups(self):
  from g1.io import import_ledger,export_rl
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); dec=root/'d.jsonl'; tr=root/'t.jsonl'
   dec.write_text(''.join(json.dumps({'decision_id':str(i),'trade_id':'T','function':i,'ts_ms':i*1000,'value':i})+'\n' for i in range(1,7)))
   tr.write_text(json.dumps({'trade_id':'T','entry_ms':3000,'exit_ms':6000})+'\n')
   import_ledger(root,dec,tr)
   self.assertEqual([x['function'] for x in export_rl(root,'T',6000,[4,5,6])['decisions']],[4,5,6])
   with self.assertRaises(ValueError): export_rl(root,'T',1000,[1,2,3])
 def test_registry_layers(self):
  reg=json.loads(Path('config/features.json').read_text()); self.assertEqual(set(reg),{f'F{i}' for i in range(1,8)}); self.assertTrue(all(('layer' in x and x['layer'] in ('LHS1','LHS2','LHS3','LHS4','RHS5','RHS4','RHS3','RHS2')) or ('source_function' in x and x['source_function'] < int(fn[1:])) for fn,v in reg.items() for x in v))
if __name__=='__main__': unittest.main()
