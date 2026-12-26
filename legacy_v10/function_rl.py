"""Paper-only complete-trade coordination. Research proxies, not source-validated functions."""
import json, math, sqlite3, hashlib
from dataclasses import dataclass, asdict
from pathlib import Path

PAIRS=('F1+F2','F2+F3','F3+F4','F4+F5','F5+F6','F6+F7')
ACTIONS=('WAIT','ENTER','ALLOCATE','HOLD','PROTECT','REDUCE','EXIT','CANCEL','RECOVER')
SOURCES={'F1':'RHS2','F2':'LHS4+approved RHS direction','F3':'LHS4+approved RHS direction','F4':'LHS4+stored RHS parameters','F5':'LHS4+stored RHS parameters','F6':'LHS4+stored RHS parameters','F7':'LHS4+stored RHS parameters'}

def js(x):return json.dumps(x,sort_keys=True,allow_nan=False)
def sign(x):return 0 if x is None or x==0 else (1 if x>0 else -1)
def clip(x):return max(-1.,min(1.,x))
def imbalance(a,b):return (a-b)/(a+b) if a is not None and b is not None and a+b else None
@dataclass
class Config:
 tick:float=.005
 fee:float=.01
 max_inventory:int=2
 stop_ticks:float=4
 drawdown_weight:float=.05
 max_steps:int=80

class Ledger:
 def __init__(self,path):
  if Path(path).exists():raise FileExistsError(path)
  self.c=sqlite3.connect(path);self.c.execute('pragma foreign_keys=on')
  self.c.executescript('''CREATE TABLE runs(run_id TEXT PRIMARY KEY,feature_sha256 TEXT NOT NULL,config TEXT NOT NULL,policy_version TEXT NOT NULL,function_version TEXT NOT NULL,mode TEXT NOT NULL);CREATE TABLE lhs5(id INTEGER PRIMARY KEY,run_id TEXT NOT NULL REFERENCES runs,episode INTEGER NOT NULL,step INTEGER NOT NULL,ts INTEGER NOT NULL,seq INTEGER NOT NULL,feature_ids TEXT NOT NULL,trade_id INTEGER,stage TEXT NOT NULL,state TEXT NOT NULL,function_outputs TEXT NOT NULL,pair TEXT,action TEXT NOT NULL,preconditions TEXT NOT NULL,eligible_pairs TEXT NOT NULL,eligible_actions TEXT NOT NULL,policy_version TEXT NOT NULL,reward TEXT NOT NULL,UNIQUE(run_id,episode,step));CREATE TABLE rhs1(trade_id INTEGER PRIMARY KEY,run_id TEXT NOT NULL REFERENCES runs,episode INTEGER NOT NULL,status TEXT NOT NULL,entry_ts INTEGER,exit_ts INTEGER,side INTEGER NOT NULL,quantity INTEGER NOT NULL,entry_price REAL,exit_price REAL,gross REAL,fees REAL,net REAL,reason TEXT,terminal_attribution TEXT NOT NULL);CREATE TABLE trade_decisions(trade_id INTEGER NOT NULL REFERENCES rhs1,decision_id INTEGER NOT NULL REFERENCES lhs5,PRIMARY KEY(trade_id,decision_id));CREATE TABLE executions(id INTEGER PRIMARY KEY,trade_id INTEGER NOT NULL REFERENCES rhs1,decision_id INTEGER NOT NULL REFERENCES lhs5,ts INTEGER NOT NULL,kind TEXT NOT NULL,side INTEGER,qty INTEGER NOT NULL,price REAL NOT NULL,fee REAL NOT NULL,inventory_after INTEGER NOT NULL);''')
 def close(self):self.c.commit();self.c.close()

class Functions:
 """Independent deterministic interfaces. No claim of learned/source-complete intelligence."""
 version='proxy-v8.1'
 def outputs(self,p,approved_direction,stored_parameters,market):
  d=p['F2']['lhs4']['derived'];r=p['F1']['rhs2'];direction=None if r is None else r['direction']
  depth=d['depth_imbalance'];flow=d['flow'];spread=d['spread_ticks']
  available=bool(d['ready'] and depth is not None and flow is not None and spread is not None)
  atr=stored_parameters.get('atr') if stored_parameters else None
  values=[direction, None if not available else clip((depth+flow)/2),None if not available or approved_direction is None else clip((depth+flow)/2)*approved_direction,None if not available or approved_direction is None or atr is None else clip(flow*approved_direction),None if market['inventory']==0 or atr is None else clip((market['entry']-market['mark'])*market['side']/(max(atr,market['tick']))),None if not available or market['inventory']==0 else clip(-depth*market['side']),None if not available or market['inventory']==0 else clip(-flow*market['side'])]
  return {f'F{i+1}':{'value':v,'available':v is not None,'version':self.version,'dependency':SOURCES[f'F{i+1}'],'training_status':'not_trained','missing':p[f'F{i+1}']['unresolved']} for i,v in enumerate(values)}

class ResearchPolicy:
 version='rule-baseline-v8.1'
 def choose(self,s,pairs,actions,outputs):
  m=s['market']
  order=[]
  if m['working']:order=['CANCEL']
  elif m['inventory']:
   if outputs['F7']['available'] and outputs['F7']['value']>.7:order=['RECOVER']
   elif outputs['F6']['available'] and outputs['F6']['value']>.6:order=['REDUCE']
   elif outputs['F5']['available'] and outputs['F5']['value']>.25:order=['PROTECT']
   elif outputs['F3']['available'] and outputs['F3']['value']>.25:order=['ALLOCATE']
   order+=['HOLD']
  else:order=['ENTER']
  for a in order:
   for p in pairs:
    if a in actions[p]:return p,a
  return None,'WAIT'

class Coordinator:
 def __init__(self,feature_db,ledger,config=Config(),policy=None,functions=None,run_id='demo',approval=None,start_ts=None,end_ts=None):
  self.source=sqlite3.connect(feature_db);self.l=ledger;self.cfg=config;self.policy=policy or ResearchPolicy();self.functions=functions or Functions();self.run=run_id;self.approval=approval or {};self.start_ts=start_ts;self.end_ts=end_ts
  h=hashlib.sha256(Path(feature_db).read_bytes()).hexdigest();ledger.c.execute('insert into runs values(?,?,?,?,?,?)',(run_id,h,js(asdict(config)),self.policy.version,self.functions.version,'paper-only'))
 def rows(self):
  cur=self.source.execute("select ts,seq,layer,id,payload from records where layer in ('LHS1','RHS2','F1','F2','F3','F4','F5','F6','F7') order by ts,seq,case when layer='RHS2' then 0 when layer='LHS1' then 1 else 2 end,layer")
  key=None;group={};latest=None
  for t,q,layer,i,p in cur:
   if layer=='RHS2':latest=(i,json.loads(p));continue
   k=(t,q)
   if key is not None and k!=key:
    yield key,group,latest_at_tick
    group={}
   if k!=key:latest_at_tick=latest;key=k
   group[layer]=(i,json.loads(p))
  if group:yield key,group,latest_at_tick
 def run_all(self):
  episode=0;step=0;m=None;active=None;pending=[];prev=None;peak=0.;last_equity=0.;draw=0.
  for (t,q),g,rhs in self.rows():
   if (self.start_ts is not None and t<self.start_ts) or (self.end_ts is not None and t>=self.end_ts):continue
   if m is not None and active is None and step>=self.cfg.max_steps:m=None
   if 'LHS1' not in g or any(f'F{i}' not in g for i in range(1,8)):continue
   if m is None:
    episode+=1;step=0;pending=[];prev=None;peak=0.;last_equity=0.;draw=0.;m={'inventory':0,'side':0,'entry':None,'cash':0.,'fees':0.,'mark':0.,'tick':self.cfg.tick,'working':None,'stop_price':None,'stored':None,'approved':None,'age':0,'last_pair':None,'drawdown':0.}
   raw=g['LHS1'][1];p={f'F{i}':g[f'F{i}'][1] for i in range(1,8)};m['mark']=raw['bid'] if m['side']>=0 else raw['ask']
   proposal=p['F1']['rhs2']['direction'] if p['F1']['rhs2'] else None
   auth=self.approval.get(t);approved=auth if auth in (-1,1) and auth==proposal else None
   atr=None
   if p['F1']['rhs2']:
    tf=p['F1']['rhs2']['timeframes']['1m'];atr=tf['derived']['atr'] if tf['fresh'] and tf['derived'] else None
   stored={'atr':atr} if atr is not None else None
   outputs=self.functions.outputs(p,m['approved'] if active else approved,m['stored'] if active else stored,m)
   stop=active is not None and m['stop_price'] is not None and ((m['side']>0 and m['mark']<=m['stop_price']) or (m['side']<0 and m['mark']>=m['stop_price']))
   stage='FLAT' if active is None else ('ENTRY_WORKING' if m['working'] else 'OPEN')
   ready=all(outputs[f'F{i}']['available'] for i in (1,2,3));pair_actions={};pre={'approved_direction':approved,'proposal':proposal,'warm':ready,'stored_rhs_parameters':stored is not None,'hard_stop':stop,'inventory_limit':abs(m['inventory'])<self.cfg.max_inventory,'episode_flatten':step+1>=self.cfg.max_steps,'data_complete':all(p[f'F{i}']['lhs4']['derived']['ready'] for i in range(2,8))}
   allocation_safe=False
   if m['inventory'] and m['entry'] is not None:
    fill_price=raw['ask'] if m['side']>0 else raw['bid'];new_entry=(m['entry']*abs(m['inventory'])+fill_price)/(abs(m['inventory'])+1);candidate=new_entry-m['side']*self.cfg.stop_ticks*self.cfg.tick;candidate=max(m['stop_price'],candidate) if m['side']>0 else min(m['stop_price'],candidate);allocation_safe=(candidate<raw['bid']-self.cfg.tick) if m['side']>0 else (candidate>raw['ask']+self.cfg.tick)
   pre['allocation_safe']=allocation_safe
   if active is None:
    if approved and stored and ready and outputs['F2']['value']*approved>0:pair_actions[PAIRS[0]]=['ENTER']
   elif m['working']:
    if pre['episode_flatten'] or step-m['working']['created_step']>=3:pair_actions[PAIRS[0]]=['CANCEL']
   elif m['inventory']:
    if stop:pair_actions[PAIRS[3]]=['EXIT']
    elif pre['episode_flatten']:pair_actions[PAIRS[5]]=['EXIT']
    else:
     if outputs['F3']['available'] and outputs['F4']['available']:pair_actions[PAIRS[2]]=['HOLD','REDUCE']
     if outputs['F4']['available'] and outputs['F5']['available']:pair_actions[PAIRS[3]]=['PROTECT','EXIT']
     if outputs['F5']['available'] and outputs['F6']['available']:pair_actions[PAIRS[4]]=['PROTECT','REDUCE']
     if outputs['F6']['available'] and outputs['F7']['available']:pair_actions[PAIRS[5]]=['HOLD','RECOVER']
     if abs(m['inventory'])<self.cfg.max_inventory and allocation_safe and outputs['F2']['available'] and outputs['F3']['available']:pair_actions[PAIRS[1]]=['ALLOCATE']
   # The current baseline only chooses from valid masks. WAIT is always available unless forced.
   forced=stop or (active is not None and pre['episode_flatten'])
   if forced:
    if m['inventory']:pair,action=(PAIRS[3] if stop else PAIRS[5]),'EXIT'
    else:pair,action=PAIRS[0],'CANCEL'
   else:pair,action=self.policy.choose({'market':dict(m),'previous':prev,'step':step},list(pair_actions),pair_actions,outputs)
   if action=='WAIT' and pair is not None:raise ValueError('WAIT must not claim pair')
   if action!='WAIT' and (pair not in pair_actions or action not in pair_actions[pair]):raise ValueError('policy violated hard mask')
   m['observation']=encode_observation(m,prev,outputs,self.cfg)
   m['action_mask']=encode_mask(pair_actions,not forced)
   # A candidate decision is stored before a trade exists; later entry links the entire pre-entry bag.
   if action=='ENTER':
    cur=self.l.c.execute('insert into rhs1(run_id,episode,status,side,quantity,terminal_attribution) values(?,?,?,?,?,?)',(self.run,episode,'WORKING',approved,0,'{}'));active=cur.lastrowid;m.update(side=approved,approved=approved,stored=stored,working={'limit':raw['bid'] if approved>0 else raw['ask'],'side':approved,'created_step':step})
   decision=self.l.c.execute('insert into lhs5(run_id,episode,step,ts,seq,feature_ids,trade_id,stage,state,function_outputs,pair,action,preconditions,eligible_pairs,eligible_actions,policy_version,reward) values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(self.run,episode,step,t,q,js({k:v[0] for k,v in g.items()}),active,stage,js(m),js(outputs),pair,action,js(pre),js(list(pair_actions)),js(pair_actions),self.policy.version,'{}')).lastrowid
   if active is None:pending.append(decision)
   else:
    for d in pending+[decision]:self.l.c.execute('insert or ignore into trade_decisions values(?,?)',(active,d))
    pending=[]
   def fill(side,qty,price,kind):
    fee=self.cfg.fee*qty;m['cash']-=side*qty*price+fee;m['fees']+=fee;m['inventory']+=side*qty
    self.l.c.execute('insert into executions(trade_id,decision_id,ts,kind,side,qty,price,fee,inventory_after) values(?,?,?,?,?,?,?,?,?)',(active,decision,t,kind,side,qty,price,fee,m['inventory']))
    if kind in ('LIMIT_ENTRY','MARKET_ADD'):
     self.l.c.execute('update rhs1 set status=?,entry_ts=coalesce(entry_ts,?),entry_price=?,quantity=quantity+? where trade_id=?',('OPEN',t,m['entry'],qty,active))
   # Orders fill only on a later event, at most one unit; no queue model.
   if active and m['working'] and step>m['working']['created_step']:
    w=m['working'];cross=raw['price']<=w['limit'] if w['side']>0 else raw['price']>=w['limit']
    if cross:
     m['entry']=w['limit'];m['stop_price']=m['entry']-m['side']*self.cfg.stop_ticks*self.cfg.tick;fill(w['side'],1,w['limit'],'LIMIT_ENTRY');m['working']=None
   reason=None
   if active and m['working'] and pre['episode_flatten'] and not m['inventory']:m['working']=None;reason='UNFILLED_CANCEL'
   if active and m['working'] and action=='CANCEL':m['working']=None;reason='UNFILLED_CANCEL'
   if active and m['inventory'] and action in ('REDUCE','EXIT','RECOVER'):
    qty=abs(m['inventory']) if action=='EXIT' else 1;price=raw['bid'] if m['side']>0 else raw['ask'];fill(-m['side'],qty,price,action)
    if m['inventory']==0:reason='HARD_STOP' if stop else ('EPISODE_LIMIT' if pre['episode_flatten'] else action)
   if active and m['inventory'] and action=='PROTECT':
    proposed=m['entry']-m['side']*self.cfg.stop_ticks*self.cfg.tick/2
    m['stop_price']=max(m['stop_price'],proposed) if m['side']>0 else min(m['stop_price'],proposed)
   if active and m['inventory'] and action=='ALLOCATE' and abs(m['inventory'])<self.cfg.max_inventory:
    price=raw['ask'] if m['side']>0 else raw['bid'];old=abs(m['inventory']);m['entry']=(m['entry']*old+price)/(old+1);new_stop=m['entry']-m['side']*self.cfg.stop_ticks*self.cfg.tick;m['stop_price']=max(m['stop_price'],new_stop) if m['side']>0 else min(m['stop_price'],new_stop);fill(m['side'],1,price,'MARKET_ADD')
   equity=m['cash']+m['inventory']*(raw['bid'] if m['inventory']>0 else raw['ask']);peak=max(peak,equity);dd=max(0.,peak-equity);inc=max(0.,dd-draw);reward={'equity_change':equity-last_equity,'incremental_drawdown':inc,'risk_penalty':self.cfg.drawdown_weight*inc,'total':equity-last_equity-self.cfg.drawdown_weight*inc};self.l.c.execute('update lhs5 set reward=? where id=?',(js(reward),decision));last_equity=equity;draw=dd;m['drawdown']=dd;prev={'pair':pair,'action':action,'outputs':outputs};m['last_pair']=pair;m['age']+=1
   if reason:
    net=m['cash'];attr={'trade_net':net,'fees':m['fees'],'method':'descriptive pair participation; not causal credit or fixed weights','pair_statistics':{r[0]:{'decisions':r[1],'reward_sum':r[2]} for r in self.l.c.execute('select d.pair,count(*),sum(json_extract(d.reward,"$.total")) from lhs5 d join trade_decisions td on td.decision_id=d.id where td.trade_id=? and d.pair is not null group by d.pair',(active,))}};self.l.c.execute('update rhs1 set status=?,exit_ts=?,quantity=?,exit_price=?,gross=?,fees=?,net=?,reason=?,terminal_attribution=? where trade_id=?',('CANCELLED' if reason=='UNFILLED_CANCEL' else 'CLOSED',t,self.l.c.execute('select quantity from rhs1 where trade_id=?',(active,)).fetchone()[0],None if reason=='UNFILLED_CANCEL' else raw['bid'] if m['side']>0 else raw['ask'],net+m['fees'],m['fees'],net,reason,js(attr),active));active=None;m=None
   step+=1
  if active:
   self.l.c.execute('update rhs1 set status=?,reason=? where trade_id=?',('INCOMPLETE','DATA_END_NO_FORCED_MARKET_EXIT',active))
  self.l.c.commit();self.source.close();return episode

COMBINATIONS=[(None,'WAIT')]+[(p,a) for p in PAIRS for a in ACTIONS if a!='WAIT']
def encode_mask(pair_actions,allow_wait=True):return [bool(allow_wait) if p is None else a in pair_actions.get(p,[]) for p,a in COMBINATIONS]
def encode_observation(m,prev,outputs,cfg):
 cur=[outputs[f'F{i}']['value'] for i in range(1,8)];old=[prev['outputs'][f'F{i}']['value'] for i in range(1,8)] if prev else [None]*7
 working=m['working'];stop=m['stop_price'];atr=m['stored'].get('atr') if m['stored'] else None
 extra=[float(m['approved'] or 0),0. if not working else clip((working['limit']-m['mark'])/cfg.tick/20),0. if not working else (m['age']-working['created_step'])/cfg.max_steps,0. if stop is None else clip((m['mark']-stop)*m['side']/cfg.tick/20),0. if atr is None else clip(atr/cfg.tick/100),clip(m.get('drawdown',0.)/cfg.tick/100)]
 return [0. if x is None else x for x in cur+old]+[float(x is not None) for x in cur+old]+[m['inventory']/cfg.max_inventory,0. if m['entry'] is None else clip((m['mark']-m['entry'])/cfg.tick/20),float(working is not None),m['age']/cfg.max_steps]+[float(prev is not None and prev['pair']==p) for p in PAIRS]+extra
