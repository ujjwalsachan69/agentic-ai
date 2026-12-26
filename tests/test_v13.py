import csv,json,tempfile,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from g1.training import validate_registry,observation,outcome,split_labeled,write_predictions
from g1.io import import_ledger

class V13(unittest.TestCase):
 def setUp(self): self.t=tempfile.TemporaryDirectory(); self.root=Path(self.t.name)
 def tearDown(self): self.t.cleanup()
 def test_registry(self):
  p=Path(__file__).resolve().parents[1]/'config/features.json'; r=json.loads(p.read_text()); validate_registry(r)
  self.assertEqual({x['layer'][:3] for x in r['F1']},{'RHS'})
  self.assertEqual({x['layer'][:3] for x in r['F2'] if 'layer' in x},{'LHS'})
  self.assertFalse(any('source_function' in x for x in r['F2']))
  paths=lambda fn:{(x['layer'],x['path']) for x in r[fn]}
  self.assertTrue(paths('F1')|paths('F2') <= paths('F3'))
  self.assertTrue(paths('F3') <= paths('F4'))
  self.assertTrue(paths('F4') <= paths('F5'))
  r['F1'].append({'name':'bad','layer':'RHS1','path':'x','max_age_ms':1})
  with self.assertRaises(ValueError): validate_registry(r)
 def ledger(self):
  p=self.root/'trades'; p.write_text(json.dumps(dict(trade_id='T',entry_ms=100,entry_price=10,exit_ms=200,exit_price=12,realized_pnl=8,fees=1,secret='never'))+'\n')
  d=self.root/'dec'; d.write_text(''.join(json.dumps(dict(decision_id=str(i),trade_id='T',function=i,ts_ms=100,value={'action':'hold'}))+'\n' for i in range(1,8)))
  import_ledger(self.root,d,p)
 def test_causal(self):
  self.ledger(); x=observation(self.root,'T',100,[1,2,3]); self.assertNotIn('exit_ms',x['rhs1']); self.assertNotIn('secret',x['rhs1']); self.assertEqual(len(x['decisions']),3)
  with self.assertRaises(ValueError): outcome(self.root,'T',199)
  self.assertEqual(outcome(self.root,'T',200)['net_reward'],7)
 def test_invalid_group(self):
  self.ledger()
  with self.assertRaises(ValueError): observation(self.root,'T',100,[1,3])
 def test_prediction(self):
  c=self.root/'contexts'; c.write_text(json.dumps(dict(ts_ms=100,trigger='LHS4',trade_id='T'))+'\n')
  r=[dict(ts_ms=100,trigger='LHS4',features={'x':1},prediction=.5)]
  write_predictions(self.root,1,r,'v1',c); write_predictions(self.root,1,r,'v1',c)
  from g1.pipeline import Store
  s=Store(self.root); self.assertEqual(s.db.execute('select count(*) from decisions').fetchone()[0],1); s.db.close()
  r[0]['prediction']=.6
  with self.assertRaises(ValueError): write_predictions(self.root,1,r,'v1',c)
 def test_split(self):
  f=self.root/'f'; l=self.root/'l'
  with f.open('w') as out, l.open('w',newline='') as lab:
   w=csv.DictWriter(lab,fieldnames=['ts_ms','trigger','label','label_end_ms']); w.writeheader()
   for i in range(100):
    out.write(json.dumps(dict(ts_ms=i*1000,trigger='LHS4',features={'x':i}))+'\n'); w.writerow(dict(ts_ms=i*1000,trigger='LHS4',label=i,label_end_ms=i*1000+1000))
  m=split_labeled(f,l,self.root/'split',2000); self.assertGreater(m['excluded'],0)
  g=[[json.loads(x) for x in (self.root/'split'/f'{s}.jsonl').read_text().splitlines()] for s in ('train','validation','test')]
  for a,b in zip(g,g[1:]): self.assertLess(max(x['label_end_ms'] for x in a)+2000,min(x['ts_ms'] for x in b))
if __name__=='__main__': unittest.main()
