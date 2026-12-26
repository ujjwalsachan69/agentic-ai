import csv,json,tempfile,unittest
from pathlib import Path
from g1.simulator_v15 import Quote,SimConfig,MarketSimulator,resolve_target
from g1.trajectory_v15 import generate,backend_config,AGENTS
from v14_backend import V14Backend

class V15Tests(unittest.TestCase):
 def test_fills_costs_and_no_same_quote(self):
  c=SimConfig(tick_size=.25,tick_value=.5,fee_per_side=.1,slippage_ticks=1,latency_ms=100)
  s=MarketSimulator(c); q=Quote(1000,100,100.25); s.request(1,1000)
  self.assertIsNone(s.execute(q)); self.assertIsNone(s.execute(Quote(1099,100,100.25)))
  s.execute(Quote(1100,100,100.25)); self.assertEqual(s.entry_price,100.5)
  s.request(0,1200); s.execute(Quote(1300,100.5,100.75))
  self.assertAlmostEqual(s.equity(Quote(1300,100.5,100.75)),-.7)
 def test_generator_and_backend(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td); sessions=[]
   for j,split in enumerate(('train','validation','test')):
    start=10000+j*100000; qp=p/f'q{j}.csv'; sp=p/f's{j}.jsonl'
    with qp.open('w') as f:
     f.write('available_ms,bid,ask\n')
     for i in range(20): f.write(f'{start+i*1000},{100+i*.25},{100.25+i*.25}\n')
    with sp.open('w') as f:
     for i in range(19):
      actions={a:(1 if a in ('F1-F2','F2-F3','entry') and i==0 else 0) for a in AGENTS}
      if i==5: actions['exit']=1
      r={'ts_ms':start+i*1000,'trained_through_ms':start-1,'model_version':'m1','behavior_version':'b1','dnn':{f'F{k}':.1*k for k in range(1,8)},'actions':actions}
      f.write(json.dumps(r)+'\n')
    sessions.append({'id':str(j),'split':split,'quotes':str(qp),'signals':str(sp)})
   cfg={'simulator':{'tick_size':.25,'tick_value':.5,'fee_per_side':.1,'slippage_ticks':0,'latency_ms':0,'reward_scale':1,'gamma':.99},'embargo_ms':1000,'sessions':sessions}
   root=p/'trajectories'; m=generate(cfg,root)
   self.assertEqual(m['observation_dims']['F1-F2'],9); self.assertEqual(m['observation_dims']['entry'],10)
   self.assertEqual(m['observation_dims']['exit'],11)
   self.assertEqual(m['sessions'][0]['fills'],2)
   fills=[json.loads(x) for x in (root/'fills.jsonl').read_text().splitlines()]
   self.assertGreater(fills[0]['ts_ms'],fills[0]['submitted_ms'])
   rows=[json.loads(x) for x in (root/'entry'/'train.jsonl').read_text().splitlines()]
   self.assertEqual(rows[0]['observation'][5],0.) # flat before execution
   self.assertEqual(rows[1]['observation'][5],1.) # filled before next observation
   self.assertTrue(all(r['return_end_ms']==29000 for r in rows))
   self.assertEqual([r['reward_end_ms'] for r in rows],[11000+i*1000 for i in range(19)])
   self.assertEqual(rows[0]['observation'][0:3],[.1,.2,.30000000000000004])
   self.assertEqual(rows[0]['observation'][3],100.125)
   base=json.loads(Path('config/backend_v14.example.json').read_text()); base['registry']=str(Path('config/features_v24.json').resolve())
   for k in range(1,8):
    name=f'F{k}'; ds=p/name; ds.mkdir(); base['models'][name]['dataset']=str(ds)
    registry=json.loads(Path(base['registry']).read_text())[name]
    for split,offset in [('train',0),('validation',100000)]:
     with (ds/f'{split}.jsonl').open('w') as f:
      for i in range(3):
       r={'ts_ms':10000+offset+i*1000,'label_end_ms':10000+offset+i*1000,'features':{x['name']:1 for x in registry},'label':0}
       f.write(json.dumps(r)+'\n')
   bp=p/'backend.json'; bp.write_text(json.dumps(base)); patched=p/'patched.json'; backend_config(bp,root,patched)
   backend=V14Backend(json.loads(patched.read_text()),42)
   for a in AGENTS: self.assertTrue(backend.train_batch('function_rl' if a.startswith('F') else 'marl',a,4)['loss']>=0)
   self.assertEqual(len(backend.evaluate('validation')),15)
 def test_leakage_rejected(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td); q=p/'q.csv'; q.write_text('available_ms,bid,ask\n1000,100,100.25\n2000,100,100.25\n')
   a={x:0 for x in AGENTS}; r={'ts_ms':1000,'trained_through_ms':1000,'model_version':'m','behavior_version':'b','dnn':{f'F{k}':0 for k in range(1,8)},'actions':a}
   s=p/'s.jsonl'; s.write_text(json.dumps(r)+'\n')
   from g1.trajectory_v15 import load_quotes,load_signals
   with self.assertRaisesRegex(ValueError,'provenance'): load_signals(s,load_quotes(q,SimConfig()))
 def test_future_perturbation(self):
  from g1.trajectory_v15 import replay
  q=[Quote(1000,100,100.25),Quote(2000,100.25,100.5),Quote(3000,100.5,100.75)]
  a={x:0 for x in AGENTS}; a['F1-F2']=1; a['entry']=1
  sig=[(0,1000,{f'F{k}':0 for k in range(1,8)},a,'m','b',999)]
  x=replay(q,sig,SimConfig(),'s')[0]['entry'][0]
  y=replay(q[:2]+[Quote(3000,110,110.25)],sig,SimConfig(),'s')[0]['entry'][0]
  self.assertEqual(x['observation'],y['observation']); self.assertNotEqual(x['return'],y['return'])
  self.assertEqual(x['return_end_ms'],3000)

if __name__=='__main__': unittest.main()
