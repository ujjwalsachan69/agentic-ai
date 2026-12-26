import ast, json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
from g1.trajectory_v15 import replay
from g1.simulator_v15 import Quote,SimConfig

ROOT=Path(__file__).resolve().parents[1]
class FinalCorrections(unittest.TestCase):
    def test_main_import_no_side_effect(self):
        p=subprocess.run([sys.executable,'-c','import main; print(callable(main.main))'],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr); self.assertEqual(p.stdout.strip(),'True')
    def test_unified_help(self):
        p=subprocess.run([sys.executable,'main.py','--help'],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        for cmd in ('train','trajectories','check'): self.assertIn(cmd,p.stdout)
    def test_checker(self):
        from check_v14_wiring import run
        self.assertTrue(run()['source_integrity'])
    def test_default_backend_cli(self):
        p=subprocess.run([sys.executable,'train_master_v14.py','--help'],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr); self.assertIn('adapter factory',p.stdout)
    def test_full_return_horizon(self):
        from g1.trajectory_v15 import AGENTS
        q=[Quote(i,100,100.25) for i in (1000,2000,3000,4000)]
        a={k:0 for k in AGENTS}; d={f'F{i}':0 for i in range(1,8)}
        sig=[(i,t,d,a,'m','b',999) for i,t in enumerate((1000,2000,3000))]
        rows=replay(q,sig,SimConfig(),'s')[0]['entry']
        self.assertEqual([x['reward_end_ms'] for x in rows],[2000,3000,4000])
        self.assertEqual([x['return_end_ms'] for x in rows],[4000]*3)
    def test_missing_dnn_label_end_rejected(self):
        from v14_backend import V14Backend
        from train_master_v14 import FUNCTIONS,PAIRS,MARL
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); reg=ROOT/'config/features_v24.json'; registry=json.loads(reg.read_text()); models={}
            for name in FUNCTIONS+PAIRS+MARL:
                ds=root/name; ds.mkdir()
                if name in FUNCTIONS:
                    feat={x['name']:1 for x in registry[name]}
                    tr={'ts_ms':1,'features':feat,'label':0}; va={'ts_ms':10,'label_end_ms':10,'features':feat,'label':0}
                    spec={'level':'dnn','dataset':str(ds)}
                else:
                    def row(t): return {'ts_ms':t,'return_end_ms':t,'observation':[0,0],'action':0,'return':0,'advantage':0}
                    tr=row(1); va=row(10)
                    spec={'level':'function_rl' if name in PAIRS else 'marl','dataset':str(ds),'observation_dim':2,'action_count':2,'train_end_ms':5,'validation_start_ms':10,'trajectory_provenance':'synthetic'}
                for split,data in [('train',tr),('validation',va)]: (ds/f'{split}.jsonl').write_text(json.dumps(data)+'\n')
                models[name]=spec
            with self.assertRaisesRegex(ValueError,'label_end_ms is mandatory'):
                V14Backend({'registry':str(reg),'models':models},42)
if __name__=='__main__': unittest.main()
