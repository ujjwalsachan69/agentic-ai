"""V10 staged research pipeline. No invented targets; explicit externally supplied labels."""
import argparse,csv,hashlib,json,sqlite3,os,shutil
from pathlib import Path
import torch
from torch import nn
from pipeline import build,trace,file_hash
from function_rl import Functions,PAIRS,Config

STAGES=['dependencies']+[f'F{i}' for i in range(1,8)]+['pair_ppo','function_marl','evaluation']

def atomic(p,obj):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True));os.replace(tmp,p)
def load(root):return json.loads((Path(root)/'registry.json').read_text())
def save(root,r):atomic(Path(root)/'registry.json',r)
def artifact(root,path):
 p=Path(path)
 if p.is_absolute():return p
 q=Path(root)/p.name
 return q if q.exists() else p
def verify_features(root,r):
 require(r,'dependencies')
 if file_hash(Path(root)/'features.sqlite')!=r['stages']['dependencies']['sha256']:raise ValueError('feature database hash mismatch')
def require(r,stage):
 if r['stages'][stage]['status']!='complete':raise RuntimeError(f'{stage} is not complete')
def mark(root,r,stage,status,**kw):
 r['stages'][stage]={'status':status,**kw};save(root,r)
def init(root,rhs,lhs,instrument,tick,bar_time):
 root=Path(root);root.mkdir();r={'schema':'v10.0','paper_only':True,'instrument':instrument,'tick':tick,'bar_time':bar_time,'stages':{s:{'status':'pending'} for s in STAGES},'inputs':{str(rhs):file_hash(rhs),str(lhs):file_hash(lhs)}};save(root,r)
 build(rhs,lhs,root/'features.sqlite',instrument,tick,bar_time)
 db=root/'features.sqlite';c=sqlite3.connect(db);counts=dict(c.execute('select layer,count(*) from records group by layer'));c.close();mark(root,r,'dependencies','complete',path=str(db),sha256=file_hash(db),counts=counts,formula_status='inherited incomplete v7 research formulas')

def features(name,p,approved,stored,market):
 # Fixed, explicit schema; missing values have paired availability flags. No IDs or future fields.
 vals=[]
 if name=='F1':
  r=p['rhs2'];tf=r['timeframes']['1m'] if r else None;d=tf['derived'] if tf and tf['fresh'] else None
  vals=[None if d is None else d[k] for k in ('momentum','atr','sma_close','rolling_vwap')]
 else:
  d=p['lhs4']['derived'];vals=[d[k] for k in ('spread_ticks','depth_imbalance','flow','flow_change','depth_change','cancel_imbalance','execute_imbalance','add_imbalance')]
  vals += [approved,None if stored is None else stored.get('atr'),market.get('inventory'),market.get('side'),None if market.get('entry') is None else (market['mark']-market['entry'])*market.get('side',0)/market['tick']]
 return [0. if x is None else float(x) for x in vals]+[float(x is not None) for x in vals]

class Net(nn.Module):
 def __init__(self,n):super().__init__();self.net=nn.Sequential(nn.Linear(n,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1),nn.Tanh())
 def forward(self,x):return self.net(x).squeeze(-1)

def train_function(root,name,labels,train_end,val_end,embargo=0,epochs=30):
 root=Path(root);r=load(root);idx=STAGES.index(name)
 for s in STAGES[:idx]:require(r,s)
 if r['stages'][name]['status']!='pending':raise RuntimeError('stage already attempted')
 if not train_end<val_end or embargo<0:raise ValueError('invalid split')
 db=root/'features.sqlite';verify_features(root,r);c=sqlite3.connect(db);rows={'train':[],'validation':[],'test':[]};seen=set();label_hash=file_hash(labels)
 with open(labels,newline='') as f:
  for row in csv.DictReader(f):
   rid=int(row['record_id']);target=float(row['target']);target_ts=int(row['target_ts']);raw_ids=json.loads(row['target_raw_ids']);ctx=json.loads(row['context_json']);
   if rid in seen or not -1<=target<=1 or not raw_ids:raise ValueError('invalid/duplicate target')
   seen.add(rid);rec=c.execute('select ts,payload from records where id=? and layer=?',(rid,name)).fetchone()
   if rec is None:raise ValueError('wrong function record')
   ts,payload=rec
   if target_ts<ts:raise ValueError('target before decision')
   for i in raw_ids:
    z=c.execute('select layer,ts from records where id=?',(i,)).fetchone()
    if z is None or z[0] not in ('RHS5','LHS1') or z[1]<ts or z[1]>target_ts:raise ValueError('invalid target lineage')
   if ts<train_end and target_ts<train_end-embargo:split='train'
   elif train_end+embargo<=ts<val_end and target_ts<val_end-embargo:split='validation'
   elif ts>=val_end+embargo:split='test'
   else:continue
   p=json.loads(payload);x=features(name,p,ctx.get('approved'),ctx.get('stored'),ctx['market']);rows[split].append((x,target,rid,target_ts,raw_ids))
 c.close()
 if any(not rows[s] for s in rows):raise ValueError('nonempty chronological train/validation/test required')
 torch.manual_seed(10);net=Net(len(rows['train'][0][0]));opt=torch.optim.Adam(net.parameters(),lr=.001)
 x=torch.tensor([a[0] for a in rows['train']]);y=torch.tensor([a[1] for a in rows['train']]);best=None;best_loss=float('inf')
 for epoch in range(epochs):
  net.train();opt.zero_grad();loss=((net(x)-y)**2).mean();loss.backward();opt.step();net.eval()
  with torch.no_grad():
   vx=torch.tensor([a[0] for a in rows['validation']]);vy=torch.tensor([a[1] for a in rows['validation']]);vl=float(((net(vx)-vy)**2).mean())
  if vl<best_loss:best_loss=vl;best={k:v.clone() for k,v in net.state_dict().items()}
 net.load_state_dict(best);net.eval();tx=torch.tensor([a[0] for a in rows['test']]);ty=torch.tensor([a[1] for a in rows['test']]);
 with torch.no_grad():test_loss=float(((net(tx)-ty)**2).mean())
 path=root/f'{name}.pt';torch.save({'state':best,'input_dim':x.shape[1],'function':name},path)
 manifest=root/f'{name}_dataset.json';atomic(manifest,{'labels_sha256':label_hash,'train_end':train_end,'val_end':val_end,'embargo_ms':embargo,'rows':{s:[{'record_id':a[2],'target_ts':a[3],'target_raw_ids':a[4]} for a in v] for s,v in rows.items()}})
 label_copy=root/f'{name}_labels.csv'
 if Path(labels).resolve()!=label_copy.resolve():shutil.copyfile(labels,label_copy)
 mark(root,r,name,'complete',labels=label_copy.name,checkpoint=path.name,sha256=file_hash(path),dataset=manifest.name,dataset_sha256=file_hash(manifest),counts={s:len(v) for s,v in rows.items()},validation_mse=best_loss,test_mse=test_loss,target_status='external research labels, not source-validated')

class LearnedFunctions(Functions):
 def __init__(self,root):
  self.models={};self.version='v10-frozen-individual';r=load(root)
  for i in range(1,8):
   n=f'F{i}';require(r,n);cp=artifact(root,r['stages'][n]['checkpoint']);
   if file_hash(cp)!=r['stages'][n]['sha256']:raise ValueError(f'{n} checkpoint hash mismatch')
   ck=torch.load(artifact(root,r['stages'][n]['checkpoint']),map_location='cpu',weights_only=True);m=Net(ck['input_dim']);m.load_state_dict(ck['state']);m.eval();self.models[n]=m
 def outputs(self,p,approved_direction,stored_parameters,market):
  proxy=super().outputs(p,approved_direction,stored_parameters,market);out={}
  for n,m in self.models.items():
   # Preserve existing hard availability gates, but do not use proxy values as predictions.
   ok=proxy[n]['available'];x=features(n,p[n],approved_direction,stored_parameters,market)
   with torch.no_grad():v=float(m(torch.tensor(x))) if ok else None
   if n=='F1' and v is not None:v=1 if v>.25 else -1 if v<-.25 else 0
   out[n]=dict(proxy[n],value=v,available=ok,version=self.version,training_status='trained_on_external_research_labels')
  return out

def train_pairs(root,split,epochs,max_steps=30):
 from train_ppo import Policy,OnlinePolicy,update,transitions,approvals
 from function_rl import Ledger,Coordinator
 import tempfile
 root=Path(root);r=load(root);verify_features(root,r)
 for s in STAGES[:STAGES.index('pair_ppo')]:require(r,s)
 fn=LearnedFunctions(root);torch.manual_seed(10);net=Policy();opt=torch.optim.Adam(net.parameters(),lr=.0003);cfg=Config(tick=r['tick'],max_steps=max_steps);db=root/'features.sqlite';history=[]
 def collect(path,lo,hi,det):
  l=Ledger(path);co=Coordinator(db,l,cfg,OnlinePolicy(net,cfg,det),functions=fn,approval=approvals(db,lo,hi),start_ts=lo,end_ts=hi);co.run_all();l.close()
 with tempfile.TemporaryDirectory() as td:
  for e in range(epochs):
   p=Path(td)/f't{e}.sqlite';collect(p,0,split,False);ep=transitions(p)
   if not ep:
    mark(root,r,'pair_ppo','blocked',reason='no complete training episodes; no PPO update or checkpoint');raise RuntimeError('no complete training episodes')
   history.append({'episodes':len(ep),'loss':update(net,opt,ep)})
  p=Path(td)/'v.sqlite';collect(p,split,2**63-1,True);ep=transitions(p)
  if not ep:
   mark(root,r,'pair_ppo','blocked',reason='no complete validation episodes; candidate not accepted');raise RuntimeError('no complete validation episodes')
  history.append({'validation_episodes':len(ep),'validation_reward':sum(x[3] for a in ep for x in a)})
 path=root/'pair_policy.pt';torch.save({'model':net.state_dict(),'config':cfg.__dict__},path);mark(root,r,'pair_ppo','complete',checkpoint=path.name,sha256=file_hash(path),history=history,scope='one joint masked PPO over six pair/action combinations, not six separate PPO models',approval='synthetic authorization only')

def replay(root,ledger,start=0,end=2**63-1,max_steps=80):
 from train_ppo import Policy,OnlinePolicy,approvals
 from function_rl import Ledger,Coordinator
 root=Path(root);r=load(root);verify_features(root,r);require(r,'pair_ppo');
 if file_hash(artifact(root,r['stages']['pair_ppo']['checkpoint']))!=r['stages']['pair_ppo']['sha256']:raise ValueError('pair checkpoint hash mismatch')
 net=Policy();net.load_state_dict(torch.load(artifact(root,r['stages']['pair_ppo']['checkpoint']),map_location='cpu',weights_only=True)['model']);net.eval();cfg=Config(tick=r['tick'],max_steps=max_steps);l=Ledger(ledger)
 co=Coordinator(root/'features.sqlite',l,cfg,OnlinePolicy(net,cfg,True),functions=LearnedFunctions(root),approval=approvals(root/'features.sqlite',start,end),start_ts=start,end_ts=end);co.run_all();l.close();atomic(str(ledger)+'.registry.json',r)

def marl_sets(root,ledger,out,train_end,val_end):
 root=Path(root);r=load(root);verify_features(root,r);require(r,'pair_ppo');c=sqlite3.connect(ledger);run=c.execute('select feature_sha256 from runs').fetchone();
 if run is None or run[0]!=file_hash(root/'features.sqlite'):raise ValueError('ledger feature hash mismatch')
 p=Path(out);p.mkdir(exist_ok=False);counts={'train':0,'validation':0,'test':0}
 files={s:(p/f'{s}.jsonl').open('w') for s in counts}
 try:
  for tid,entry,exit_ts,net in c.execute("select trade_id,entry_ts,exit_ts,net from rhs1 where status='CLOSED' order by exit_ts,trade_id"):
   if entry<train_end and exit_ts<train_end:split='train'
   elif entry>=train_end and exit_ts<val_end:split='validation'
   elif entry>=val_end:split='test'
   else:continue # embargo crossing trade boundaries
   ds=[]
   for did,t,state,outs,pair,action,reward in c.execute('select d.id,d.ts,d.state,d.function_outputs,d.pair,d.action,d.reward from lhs5 d join trade_decisions x on x.decision_id=d.id where x.trade_id=? order by d.id',(tid,)):
    st=json.loads(state);o=json.loads(outs);stage='entry' if st['inventory']==0 else 'exit';names=('F1','F2','F3') if stage=='entry' else ('F3','F4','F5');ds.append({'lhs5_id':did,'ts':t,'actor':stage,'observation':{n:o[n] for n in names},'pair':pair,'action':action,'reward':json.loads(reward)['total']})
   if not ds:raise ValueError('closed trade missing decisions')
   files[split].write(json.dumps({'trade_id':tid,'rhs1_net':net,'decisions':ds},sort_keys=True)+'\n');counts[split]+=1
 finally:
  for f in files.values():f.close()
  c.close()
 atomic(p/'manifest.json',{'counts':counts,'ledger_sha256':file_hash(ledger),'note':'observed trajectories only; not on-policy MAPPO rollouts; actor action interface and central critic state not final'})
 return counts

def trace_function(root,name,record_id):
 root=Path(root);r=load(root);require(r,name);stage=r['stages'][name];manifest=json.loads(artifact(root,stage['dataset']).read_text());found=None
 for split,rows in manifest['rows'].items():
  for row in rows:
   if row['record_id']==record_id:found={'split':split,**row};break
  if found:break
 if not found:raise KeyError('record not present in retained labelled split')
 graph=trace(root/'features.sqlite',[record_id]+found['target_raw_ids']);return {'function':name,'checkpoint_sha256':stage['sha256'],'dataset_sha256':stage['dataset_sha256'],'label_record':found,'dependency_and_target_graph':graph}

def trace_v10(root,ledger,trade_id):
 from trace_trade import trace_trade
 root=Path(root);r=json.loads(Path(str(ledger)+'.registry.json').read_text());g=trace_trade(root/'features.sqlite',ledger,trade_id)
 return {'trade_graph':g,'run_training_registry':r,'model_hashes_verified':{s:file_hash(artifact(root,v['checkpoint']))==v['sha256'] for s,v in r['stages'].items() if 'checkpoint' in v},'marl_status':r['stages']['function_marl']}

if __name__=='__main__':
 p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
 a=s.add_parser('init');a.add_argument('root');a.add_argument('--rhs',required=True);a.add_argument('--lhs',required=True);a.add_argument('--instrument',required=True);a.add_argument('--tick',type=float,required=True);a.add_argument('--bar-time',choices=['open','close'],required=True)
 a=s.add_parser('function');a.add_argument('root');a.add_argument('name',choices=[f'F{i}' for i in range(1,8)]);a.add_argument('--labels',required=True);a.add_argument('--train-end',type=int,required=True);a.add_argument('--val-end',type=int,required=True);a.add_argument('--embargo',type=int,default=0)
 a=s.add_parser('pairs');a.add_argument('root');a.add_argument('--split',type=int,required=True);a.add_argument('--epochs',type=int,default=2);a.add_argument('--max-steps',type=int,default=30)
 a=s.add_parser('train-all');a.add_argument('root');a.add_argument('--labels-dir',required=True);a.add_argument('--train-end',type=int,required=True);a.add_argument('--val-end',type=int,required=True);a.add_argument('--embargo',type=int,default=0);a.add_argument('--epochs',type=int,default=2);a.add_argument('--max-steps',type=int,default=30)
 a=s.add_parser('trace');a.add_argument('root');a.add_argument('ledger');a.add_argument('trade',type=int);a.add_argument('--out',required=True)
 a=s.add_parser('trace-function');a.add_argument('root');a.add_argument('name');a.add_argument('record',type=int);a.add_argument('--out',required=True)
 a=s.add_parser('replay');a.add_argument('root');a.add_argument('ledger');a.add_argument('--start',type=int,default=0);a.add_argument('--end',type=int,default=2**63-1);a.add_argument('--max-steps',type=int,default=80)
 a=s.add_parser('marl-sets');a.add_argument('root');a.add_argument('ledger');a.add_argument('out');a.add_argument('--train-end',type=int,required=True);a.add_argument('--val-end',type=int,required=True)
 a=p.parse_args()
 if a.cmd=='init':init(a.root,a.rhs,a.lhs,a.instrument,a.tick,a.bar_time)
 elif a.cmd=='function':train_function(a.root,a.name,a.labels,a.train_end,a.val_end,a.embargo)
 elif a.cmd=='pairs':train_pairs(a.root,a.split,a.epochs,a.max_steps)
 elif a.cmd=='train-all':
  for i in range(1,8):train_function(a.root,f'F{i}',Path(a.labels_dir)/f'F{i}.csv',a.train_end,a.val_end,a.embargo)
  train_pairs(a.root,a.train_end,a.epochs,a.max_steps)
 elif a.cmd=='replay':replay(a.root,a.ledger,a.start,a.end,a.max_steps)
 elif a.cmd=='marl-sets':print(marl_sets(a.root,a.ledger,a.out,a.train_end,a.val_end))
 elif a.cmd=='trace-function':atomic(a.out,trace_function(a.root,a.name,a.record))
 else:atomic(a.out,trace_v10(a.root,a.ledger,a.trade))
