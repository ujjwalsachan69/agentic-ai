"""On-policy masked PPO. Synthetic paper data only. No profitability claims."""
import argparse,json,sqlite3,tempfile
from pathlib import Path
import torch
from torch import nn
from torch.distributions import Categorical
from function_rl import *
class Policy(nn.Module):
 def __init__(self):
  super().__init__();self.body=nn.Sequential(nn.Linear(44,96),nn.Tanh(),nn.Linear(96,96),nn.Tanh());self.actor=nn.Linear(96,len(COMBINATIONS));self.critic=nn.Linear(96,1)
 def dist(self,x,mask):
  h=self.body(x);return Categorical(logits=self.actor(h).masked_fill(~mask,-1e9)),self.critic(h).squeeze(-1)
class OnlinePolicy:
 version='ppo-v8.1'
 def __init__(self,net,cfg,deterministic=False):self.net=net;self.cfg=cfg;self.deterministic=deterministic
 def choose(self,s,pairs,actions,outputs):
  x=torch.tensor([encode_observation(s['market'],s['previous'],outputs,self.cfg)],dtype=torch.float32);mask=torch.tensor([encode_mask(actions)],dtype=torch.bool)
  with torch.no_grad():
   d,_=self.net.dist(x,mask);i=int(d.probs.argmax(-1).item() if self.deterministic else d.sample().item())
  return COMBINATIONS[i]
def collect(db,path,net,cfg,lo,hi,det=False):
 l=Ledger(path);c=Coordinator(db,l,cfg,OnlinePolicy(net,cfg,det),run_id='eval' if det else 'train',approval=approvals(db,lo,hi),start_ts=lo,end_ts=hi);c.run_all();l.close()
def approvals(db,lo,hi):
 # Explicitly synthetic simulated authorization; never a human approval.
 c=sqlite3.connect(db);out={}
 for t,p in c.execute("select ts,payload from records where layer='RHS2' and ts>=? and ts<?",(lo,hi)):
  d=json.loads(p)['direction'];out[t]=d if d in (-1,1) else None
 # authorization is valid for each subsequent tick until next bar, generated from past RHS2 only.
 a={};last=None
 for t,layer,p in c.execute("select ts,layer,payload from records where layer in ('RHS2','LHS1') and ts>=? and ts<? order by ts,case when layer='RHS2' then 0 else 1 end",(lo,hi)):
  if layer=='RHS2':last=json.loads(p)['direction']
  elif last in (-1,1):a[t]=last
 c.close();return a
def transitions(path):
 c=sqlite3.connect(path);episodes=[]
 episode_ids=[r[0] for r in c.execute('select distinct episode from lhs5 order by episode')]
 for ep in episode_ids:
  rows=[]
  for st,o,mask,p,a,r in c.execute('select state,function_outputs,eligible_actions,pair,action,reward from lhs5 where episode=? order by step',(ep,)):
   state=json.loads(st);pairs=json.loads(mask);outputs=json.loads(o);obs=state['observation'];forced=state['action_mask'];rows.append((obs,forced,COMBINATIONS.index((p,a)),json.loads(r)['total']))
  if rows:
   if ep==episode_ids[-1]:
    last_ts=c.execute('select ts from lhs5 where episode=? order by step desc limit 1',(ep,)).fetchone()[0]
    terminal=c.execute("select count(*) from rhs1 where episode=? and status in ('CLOSED','CANCELLED') and exit_ts=?",(ep,last_ts)).fetchone()[0]>0
    if not terminal:continue
   episodes.append(rows)
 c.close();return episodes
def update(net,opt,episodes,gamma=.99,lam=.95,clip_eps=.2):
 allrows=[];advantages=[];returns=[]
 with torch.no_grad():
  for ep in episodes:
   x=torch.tensor([r[0] for r in ep],dtype=torch.float32);m=torch.tensor([r[1] for r in ep],dtype=torch.bool);a=torch.tensor([r[2] for r in ep]);d,v=net.dist(x,m);lp=d.log_prob(a);g=0.;ret=0.;adv=[];rs=[]
   for i in reversed(range(len(ep))):
    nxt=float(v[i+1]) if i+1<len(ep) else 0.;g=ep[i][3]+gamma*nxt-float(v[i])+gamma*lam*g;ret=ep[i][3]+gamma*ret;adv.append(g);rs.append(ret)
   allrows.extend((ep[i][0],ep[i][1],ep[i][2],float(lp[i])) for i in range(len(ep)));advantages.extend(reversed(adv));returns.extend(reversed(rs))
 if not allrows:return None
 x=torch.tensor([r[0] for r in allrows]);m=torch.tensor([r[1] for r in allrows],dtype=torch.bool);a=torch.tensor([r[2] for r in allrows]);old=torch.tensor([r[3] for r in allrows]);adv=torch.tensor(advantages);ret=torch.tensor(returns);adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
 for _ in range(4):
  d,v=net.dist(x,m);ratio=(d.log_prob(a)-old).exp();loss=-torch.minimum(ratio*adv,ratio.clamp(1-clip_eps,1+clip_eps)*adv).mean()+.5*(v-ret).pow(2).mean()-.01*d.entropy().mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
 return float(loss.detach())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('db');ap.add_argument('--split',type=int,required=True);ap.add_argument('--epochs',type=int,default=2);ap.add_argument('--out',required=True);args=ap.parse_args();torch.manual_seed(8);net=Policy();opt=torch.optim.Adam(net.parameters(),lr=.0003);cfg=Config()
 with tempfile.TemporaryDirectory() as tmp:
  for e in range(args.epochs):
   p=Path(tmp)/f'train{e}.sqlite';collect(args.db,p,net,cfg,0,args.split);eps=transitions(p);print('epoch',e,'episodes',len(eps),'loss',update(net,opt,eps))
  val=Path(tmp)/'val.sqlite';collect(args.db,val,net,cfg,args.split,2**63-1,True);eps=transitions(val);vc=sqlite3.connect(val);closed=vc.execute("select count(*),coalesce(sum(net),0) from rhs1 where status='CLOSED'").fetchone();incomplete=vc.execute("select count(*) from rhs1 where status='INCOMPLETE'").fetchone()[0];vc.close();print('frozen validation complete episodes',len(eps),'reward',sum(r[3] for ep in eps for r in ep),'closed trades/net',closed,'incomplete trades',incomplete);torch.save({'model':net.state_dict(),'config':asdict(cfg),'split':args.split,'policy_version':OnlinePolicy.version,'function_version':Functions.version,'feature_sha256':hashlib.sha256(Path(args.db).read_bytes()).hexdigest(),'training':'on-policy masked PPO','synthetic_only':True},args.out)
if __name__=='__main__':main()
