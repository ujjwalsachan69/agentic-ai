"""Supervised research baseline on pre-split data. Predictions are not RL actions."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from g1.training import atomic_lines

def main():
 p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--output',required=True); p.add_argument('--epochs',type=int,default=20); p.add_argument('--seed',type=int,default=7); a=p.parse_args()
 if a.epochs<1: p.error('epochs must be positive')
 random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
 base=Path(a.dataset); groups=[]
 for name in ('train','validation','test'):
  with open(base/f'{name}.jsonl') as f: groups.append([json.loads(x) for x in f])
 if any(not g for g in groups): raise ValueError('empty split')
 for g in groups:
  if any('label_end_ms' not in r or type(r['ts_ms']) is not int or type(r['label_end_ms']) is not int or r['label_end_ms']<r['ts_ms'] for r in g): raise ValueError('valid integer label_end_ms required')
 for left,right in zip(groups,groups[1:]):
  if max(r['label_end_ms'] for r in left)>=min(r['ts_ms'] for r in right): raise ValueError('chronological splits or label horizons overlap')
 names=list(groups[0][0]['features']);
 if any(list(r['features'])!=names for g in groups for r in g): raise ValueError('feature schema mismatch')
 def arr(g):
  x=np.array([[np.nan if r['features'][n] is None else float(r['features'][n]) for n in names] for r in g],dtype='float32'); y=np.array([r['label'] for r in g],dtype='float32');
  if np.isinf(x).any() or not np.isfinite(y).all(): raise ValueError('nonfinite')
  return x,y
 data=[arr(g) for g in groups]; x=data[0][0]; mu=np.array([np.nanmean(c) if not np.isnan(c).all() else 0 for c in x.T],dtype='float32'); sd=np.array([np.nanstd(c) if not np.isnan(c).all() else 1 for c in x.T],dtype='float32'); sd=np.where(sd>1e-8,sd,1)
 def encode(x): return torch.tensor(np.concatenate([(np.where(np.isnan(x),mu,x)-mu)/sd,np.isnan(x).astype('float32')],axis=1))
 X=[encode(d[0]) for d in data]; Y=[torch.tensor(d[1][:,None]) for d in data]; model=nn.Sequential(nn.Linear(X[0].shape[1],32),nn.ReLU(),nn.Linear(32,1)); opt=torch.optim.Adam(model.parameters(),lr=.001); loss=nn.MSELoss(); best=None; score=float('inf')
 for _ in range(a.epochs):
  model.train(); opt.zero_grad(); l=loss(model(X[0]),Y[0]); l.backward(); opt.step(); model.eval()
  with torch.no_grad(): v=loss(model(X[1]),Y[1]).item()
  if v<score: score=v; best={k:v.clone() for k,v in model.state_dict().items()}
 model.load_state_dict(best); model.eval()
 out=Path(a.output); out.mkdir(parents=True,exist_ok=True); torch.save({'state_dict':best,'features':names,'mean':mu.tolist(),'std':sd.tolist(),'seed':a.seed},out/'model.pt')
 preds=[]
 with torch.no_grad():
  for j in (1,2):
   vals=model(X[j]).flatten().tolist()
   for r,v in zip(groups[j],vals): preds.append({'ts_ms':r['ts_ms'],'trigger':r['trigger'],'features':r['features'],'prediction':v,'split':('validation','test')[j-1]})
 atomic_lines(out/'predictions.jsonl',preds)
 print(json.dumps({'validation_mse':score,'test_mse':loss(model(X[2]),Y[2]).item(),'counts':[len(g) for g in groups]}))
if __name__=='__main__': main()
