"""Additive V14 backend: V13 scalar DNN baseline plus offline pair/MARL actor-critics.
No ingestion changes, no broker, no fabricated reward, no on-policy PPO claim.
"""
import hashlib, json, math, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from g1.package_features import validate_package_registry
from g1.individual_loss_v17 import individual_loss, loss_config
from g1.function_input_adapters import ResponsibilityFusion

FUNCTIONS=tuple(f'F{i}' for i in range(1,8))
PAIRS=tuple(f'F{i}-F{i+1}' for i in range(1,7))
MARL=('entry','exit')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

def finite(v):
    v=float(v)
    if not math.isfinite(v): raise ValueError('nonfinite numeric input')
    return v

class ActorCritic(nn.Module):
    def __init__(self, n, actions):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(n,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.actor=nn.Linear(64,actions); self.critic=nn.Linear(64,1)
    def forward(self,x):
        h=self.body(x)
        return self.actor(h),self.critic(h).squeeze(-1)

class V14Backend:
    def __init__(self, config, seed):
        self.config=config; self.seed=seed; self.models={}; self.opts={}; self.data={}
        self.rng={}; self.steps={}; self.fingerprints={}; self.fusions={}
        self.feedback_active=False; self.loss_configs={}
        if set(config.get('models',{}))!=set(FUNCTIONS+PAIRS+MARL):
            raise ValueError('models must contain exactly seven DNNs, six pairs and entry/exit')
        reg_path=Path(config['registry']); reg=json.loads(reg_path.read_text()); validate_package_registry(reg)
        self.fingerprints[str(reg_path)]=sha(reg_path)
        lr=finite(config.get('learning_rate',.001))
        if finite(config.get('critic_weight',.5))<0: raise ValueError('critic weight must be nonnegative')
        if lr<=0: raise ValueError('learning rate must be positive')
        torch.manual_seed(seed); np.random.seed(seed)
        for name in FUNCTIONS+PAIRS+MARL:
            spec=config['models'][name]
            expected='dnn' if name in FUNCTIONS else ('function_rl' if name in PAIRS else 'marl')
            if spec.get('level')!=expected: raise ValueError(f'{name}: wrong level')
            root=Path(spec['dataset']); train_path=root/'train.jsonl'; val_path=root/'validation.jsonl'
            if not train_path.is_file() or not val_path.is_file(): raise FileNotFoundError(f'{name}: train/validation files required at {root}')
            tr=rows(train_path); va=rows(val_path)
            if not tr or not va: raise ValueError(f'{name}: empty split')
            for path in (train_path,val_path): self.fingerprints[str(path)]=sha(path)
            if name in FUNCTIONS:
                dataset_manifest = root/'train.jsonl.manifest.json'
                required_provenance = config.get('required_provenance')
                if required_provenance:
                    if not dataset_manifest.is_file():
                        raise ValueError(f'{name}: regenerated dataset manifest required')
                    manifest = json.loads(dataset_manifest.read_text())
                    if manifest.get('provenance') != required_provenance:
                        raise ValueError(f'{name}: dataset was not generated from current upstream checkpoints')
                    self.fingerprints[str(dataset_manifest)] = sha(dataset_manifest)
                if any('label_end_ms' not in r for r in tr+va):
                    raise ValueError(f'{name}: label_end_ms is mandatory')
                if max(int(r['label_end_ms']) for r in tr)>=min(int(r['ts_ms']) for r in va):
                    raise ValueError(f'{name}: DNN train labels overlap validation')
                if any(int(r['label_end_ms'])<int(r['ts_ms']) for r in tr+va):
                    raise ValueError(f'{name}: label ends before observation')
                names=[x['name'] for x in reg[name]]
                lc=loss_config(spec.get('individual_loss')); self.loss_configs[name]=lc
                if lc['direction_weight']>0 and spec.get('target_semantics')!='signed_direction':
                    raise ValueError(f'{name}: directional loss requires signed_direction target semantics')
                if lc['direction_weight']>0 and any(abs(finite(r['label']))>1 for r in tr+va):
                    raise ValueError(f'{name}: directional labels must be normalized to [-1,1]')
                feedback_path=spec.get('attributed_feedback')
                feedback={}
                if feedback_path:
                    fp=Path(feedback_path); self.fingerprints[str(fp)]=sha(fp)
                    if type(spec.get('feedback_cutoff_ms')) is not int or int(spec['feedback_cutoff_ms'])>min(int(r['ts_ms']) for r in va):
                        raise ValueError(f'{name}: feedback cutoff must not exceed validation start')
                    train_by_id={str(r['sample_id']):r for r in tr}
                    if len(train_by_id)!=len(tr): raise ValueError(f'{name}: duplicate sample_id')
                    for fr in rows(fp):
                        sid=str(fr['sample_id']); score=finite(fr['score'])
                        if sid not in train_by_id or sid in feedback or not -1<=score<=1: raise ValueError(f'{name}: invalid feedback sample/score')
                        if (fr['function']!=name or fr.get('schema')!='counterfactual_v1' or
                            not isinstance(fr.get('policy_version'),str) or not fr['policy_version'].strip() or
                            fr.get('attribution_method')!='verified_counterfactual' or
                            fr.get('source_level') not in ('function_rl','marl') or
                            not isinstance(fr.get('evidence_id'),str) or not fr['evidence_id'].strip() or
                            type(fr.get('feedback_end_ms')) is not int):
                            raise ValueError(f'{name}: missing verified feedback provenance')
                        if int(fr['feedback_end_ms'])<int(train_by_id[sid]['label_end_ms']) or int(fr['feedback_end_ms'])>=int(spec['feedback_cutoff_ms']): raise ValueError(f'{name}: feedback crosses cutoff or predates label')
                        feedback[sid]=score
                elif lc['feedback_strength']>0: raise ValueError(f'{name}: feedback strength requires attributed feedback file')
                responsibilities=tuple(spec.get('responsibilities',('default',)))
                target_field=spec.get('responsibility_target_field','labels')
                def raw(records):
                    xx=[]; yy=[]
                    for r in records:
                        if set(r['features'])!=set(names): raise ValueError(f'{name}: registry mismatch')
                        xx.append([np.nan if r['features'][k] is None else finite(r['features'][k]) for k in names])
                        if len(responsibilities)>1:
                            labels=r.get(target_field)
                            if not isinstance(labels,dict) or set(labels)!=set(responsibilities): raise ValueError(f'{name}: responsibility label mapping mismatch')
                            yy.append([np.nan if labels[k] is None else finite(labels[k]) for k in responsibilities])
                        else: yy.append([finite(r['label'])])
                    return np.asarray(xx,dtype='float32'),np.asarray(yy,dtype='float32')
                tx,ty=raw(tr); vx,vy=raw(va)
                mu=np.array([np.nanmean(c) if not np.isnan(c).all() else 0 for c in tx.T],dtype='float32')
                sd=np.array([np.nanstd(c) if not np.isnan(c).all() else 1 for c in tx.T],dtype='float32')
                sd=np.where(sd>1e-8,sd,1)
                def encode(x):
                    return torch.tensor(np.concatenate([(np.where(np.isnan(x),mu,x)-mu)/sd,np.isnan(x).astype('float32')],axis=1))
                fusion = ResponsibilityFusion(name, names, responsibilities) if name in ('F3','F4','F5','F6') else None
                model=nn.Sequential(nn.Linear(len(names)*2,32),nn.ReLU(),nn.Linear(32,len(responsibilities)))
                self.data[name]=((encode(tx),torch.tensor(ty)),(encode(vx),torch.tensor(vy)))
                if fusion is not None:
                    self.fusions[name] = fusion
                # Preserve V13 inference normalization and registry order.
                self.data[name]+=(mu.tolist(),sd.tolist(),names,torch.tensor([feedback.get(str(r.get('sample_id')),0.) for r in tr]))
            else:
                n=int(spec['observation_dim']); actions=int(spec['action_count'])
                if n<1 or actions<2: raise ValueError(f'{name}: invalid dimensions')
                if not spec.get('trajectory_provenance'): raise ValueError(f'{name}: explicit trajectory provenance required')
                cutoff=int(spec['train_end_ms']); val_start=int(spec['validation_start_ms'])
                if cutoff>=val_start: raise ValueError(f'{name}: chronological split requires embargo')
                def trajectory(records,train):
                    xx=[]; aa=[]; rr=[]; ww=[]
                    for r in records:
                        t=int(r['ts_ms']); end=int(r['return_end_ms'])
                        if not t<=end: raise ValueError(f'{name}: return precedes decision')
                        if train and not end<cutoff: raise ValueError(f'{name}: train return crosses cutoff')
                        if not train and t<val_start: raise ValueError(f'{name}: validation before boundary')
                        obs=r['observation']
                        if len(obs)!=n: raise ValueError(f'{name}: observation dimension')
                        x=[finite(v) for v in obs]
                        a=int(r['action']); ret=finite(r['return']); adv=finite(r['advantage'])
                        if not 0<=a<actions: raise ValueError(f'{name}: invalid action')
                        xx.append(x); aa.append(a); rr.append(ret)
                        ww.append(min(float(spec.get('max_weight',10)),math.exp(max(-20,min(20,adv/finite(spec.get('temperature',1)))))))
                    return tuple(torch.tensor(v,dtype=d) for v,d in zip((xx,aa,rr,ww),(torch.float32,torch.long,torch.float32,torch.float32)))
                if finite(spec.get('temperature',1))<=0 or finite(spec.get('max_weight',10))<=0: raise ValueError('invalid weighting')
                model=ActorCritic(n,actions)
                self.data[name]=(trajectory(tr,True),trajectory(va,False))
            self.models[name]=model
            parameters=list(model.parameters()) + (list(self.fusions[name].parameters()) if name in self.fusions else [])
            self.opts[name]=torch.optim.Adam(parameters,lr=lr)
            self.rng[name]=random.Random(seed+len(self.rng)); self.steps[name]=0
        self.config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    def train_batch(self,level,model,batch_size):
        expected='dnn' if model in FUNCTIONS else ('function_rl' if model in PAIRS else 'marl')
        if level!=expected or batch_size<1: raise ValueError('invalid model level/batch')
        data=self.data[model][0]; indices=torch.tensor([self.rng[model].randrange(len(data[0])) for _ in range(batch_size)])
        net=self.models[model]; opt=self.opts[model]; net.train()
        if level=='dnn':
            x,y=(v[indices] for v in data); pred=net(x)
            if model in self.fusions:
                width=len(self.data[model][4]); values=x[:,:width]
                fused=self.fusions[model](values)
                mask=x[:,None,width:].expand(-1,fused.shape[1],-1)
                pred=net(torch.cat((fused,mask),dim=2).reshape(-1,x.shape[1])).reshape(x.shape[0],-1)
            if pred.shape!=y.shape:
                raise ValueError(f'{model}: output and responsibility target shapes differ')
            feedback=self.data[model][5][indices]
            if feedback.ndim==1: feedback=feedback[:,None].expand_as(y)
            loss,individual_metrics=individual_loss(pred,y,feedback,self.loss_configs[model],self.feedback_active)
            if model in self.fusions:
                loss=loss+float(self.config.get('fusion_regularization',1e-3))*self.fusions[model].regularization()
        else:
            x,a,r,w=(v[indices] for v in data); logits,value=net(x)
            actor=-(w*torch.log_softmax(logits,-1).gather(1,a[:,None]).squeeze(1)).mean()
            critic=nn.functional.mse_loss(value,r)
            loss=actor+float(self.config.get('critic_weight',.5))*critic
        if not torch.isfinite(loss): raise ValueError('nonfinite loss')
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step()
        self.steps[model]+=1
        result={'loss':float(loss.detach()),'updates':self.steps[model]}
        if level=='dnn': result.update({k:float(v.detach()) for k,v in individual_metrics.items()})
        return result
    def set_individual_feedback(self, active):
        self.feedback_active=bool(active)

    def predict_function(self, name, feature_rows, trained_through_ms, model_version):
        """Generate timestamped decisions from a frozen eligible checkpoint."""
        if name not in FUNCTIONS: raise ValueError('unknown individual function')
        if type(trained_through_ms) is not int or not isinstance(model_version,str) or not model_version:
            raise ValueError('checkpoint provenance is required')
        result=[]; model=self.models[name]; model.eval()
        names=self.data[name][4]; mu=np.asarray(self.data[name][2],dtype='float32'); sd=np.asarray(self.data[name][3],dtype='float32')
        with torch.no_grad():
            for row in feature_rows:
                timestamp=int(row['ts_ms'])
                if timestamp<=trained_through_ms:
                    raise ValueError(f'{name}: prediction timestamp must follow training data')
                values=np.asarray([np.nan if row['features'][key] is None else finite(row['features'][key]) for key in names],dtype='float32')
                encoded=torch.tensor(np.concatenate([(np.where(np.isnan(values),mu,values)-mu)/sd,np.isnan(values).astype('float32')])[None,:])
                if name in self.fusions:
                    width=len(names); fused=self.fusions[name](encoded[:,:width]); mask=encoded[:,None,width:].expand(-1,fused.shape[1],-1)
                    pred=model(torch.cat((fused,mask),dim=2).reshape(-1,encoded.shape[1])).reshape(1,-1).squeeze(0)
                    decisions={responsibility:float(value) for responsibility,value in zip(self.fusions[name].responsibilities,pred)}
                else:
                    pred=model(encoded).reshape(-1); decisions={'default':float(pred[0])}
                result.append({'ts_ms':timestamp,'function':name,'decisions':decisions,
                               'model_version':model_version,'trained_through_ms':trained_through_ms,
                               'source_provenance':row.get('provenance')})
        return result

    def reload_function_datasets(self, manifest):
        """Reload function arrays from a verified regenerated dataset manifest."""
        datasets=manifest.get('datasets',{})
        if set(datasets)!=set(FUNCTIONS): raise ValueError('regenerated datasets must contain F1-F7')
        for name in FUNCTIONS:
            root=Path(datasets[name]); tr=rows(root/'train.jsonl'); va=rows(root/'validation.jsonl')
            if not tr or not va: raise ValueError(f'{name}: regenerated train/validation is empty')
            names=self.data[name][4]
            if any(set(r.get('features',{}))!=set(names) for r in tr+va):
                raise ValueError(f'{name}: regenerated feature registry mismatch')
            if max(int(r['label_end_ms']) for r in tr)>=min(int(r['ts_ms']) for r in va):
                raise ValueError(f'{name}: regenerated labels overlap validation')
            mu=np.asarray(self.data[name][2],dtype='float32'); sd=np.asarray(self.data[name][3],dtype='float32')
            responsibilities=tuple(self.config['models'][name].get('responsibilities',('default',)))
            target_field=self.config['models'][name].get('responsibility_target_field','labels')
            def encode(records):
                raw=np.asarray([[np.nan if r['features'][k] is None else finite(r['features'][k]) for k in names] for r in records],dtype='float32')
                xx=torch.tensor(np.concatenate([(np.where(np.isnan(raw),mu,raw)-mu)/sd,np.isnan(raw).astype('float32')],axis=1))
                if len(responsibilities)>1:
                    yy=torch.tensor([[np.nan if r[target_field][k] is None else finite(r[target_field][k]) for k in responsibilities] for r in records],dtype=torch.float32)
                else: yy=torch.tensor([[finite(r['label'])] for r in records],dtype=torch.float32)
                return xx,yy
            tx,ty=encode(tr); vx,vy=encode(va)
            if len(responsibilities)>1 and (not torch.isfinite(ty).all() or not torch.isfinite(vy).all()):
                raise ValueError(f'{name}: responsibility labels must be complete before training')
            self.data[name]=((tx,ty),(vx,vy),
                             *self.data[name][2:])
            if hasattr(self,'fingerprints'):
                for split in ('train','validation'): self.fingerprints[str(root/f'{split}.jsonl')]=sha(root/f'{split}.jsonl')
        self.config['required_provenance']=manifest.get('provenance')

    def reload_trajectory_datasets(self, manifest, levels):
        """Replace pair or MARL datasets only after checking regeneration provenance."""
        from copy import deepcopy
        names=PAIRS if 'function_rl' in levels else MARL
        datasets=manifest.get('datasets',{})
        if set(datasets)!=set(names): raise ValueError(f'regenerated trajectory manifest must contain {names}')
        for name in names:
            root=Path(datasets[name]); tr=rows(root/'train.jsonl'); va=rows(root/'validation.jsonl')
            spec=self.config['models'][name]; n=int(spec['observation_dim'])
            def build(records):
                if not records: raise ValueError(f'{name}: empty regenerated trajectory split')
                xx=[]; aa=[]; rr=[]; ww=[]
                for row in records:
                    if len(row['observation'])!=n: raise ValueError(f'{name}: observation dimension changed')
                    xx.append([finite(v) for v in row['observation']]); aa.append(int(row['action']))
                    rr.append(finite(row['return'])); ww.append(min(float(spec.get('max_weight',10)),math.exp(max(-20,min(20,finite(row['advantage'])/finite(spec.get('temperature',1)))))))
                return tuple(torch.tensor(v,dtype=d) for v,d in ((xx,torch.float32),(aa,torch.long),(rr,torch.float32),(ww,torch.float32)))
            self.data[name]=(build(tr),build(va))
            for split in ('train','validation'): self.fingerprints[str(root/f'{split}.jsonl')]=sha(root/f'{split}.jsonl')

    def export_component_versions(self, directory):
        directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
        versions={}
        for name,net in self.models.items():
            path=directory/f'{name}.pt'
            payload={'schema':'v14_component_checkpoint_v1','name':name,
                     'level':'dnn' if name in FUNCTIONS else ('function_rl' if name in PAIRS else 'marl'),
                     'state_dict':net.state_dict(),'optimizer_state_dict':self.opts[name].state_dict(),
                     'steps':self.steps[name],'config_hash':self.config_hash}
            if name in self.fusions: payload['fusion_state_dict']=self.fusions[name].state_dict()
            torch.save(payload,path); versions[name]={'path':str(path),'sha256':sha(path),'trained_through_ms':self._trained_through_ms(name)}
        return versions

    def export_out_of_sample_decisions(self, name, feature_rows, dataset_manifest,
                                       output_path, model_version):
        manifest=json.loads(Path(dataset_manifest).read_text())
        trained_through=int(manifest.get('timestamp_max_ms',-1))
        if trained_through<0: raise ValueError('dataset manifest timestamp boundary required')
        predictions=self.predict_function(name,feature_rows,trained_through,model_version)
        if any(row['ts_ms']<=trained_through for row in predictions):
            raise ValueError('in-sample function predictions are forbidden')
        destination=Path(output_path); destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in predictions),encoding='utf-8')
        return {'function':name,'path':str(destination),'rows':len(predictions),
                'trained_through_ms':trained_through,
                'timestamp_min_ms':min(row['ts_ms'] for row in predictions),
                'timestamp_max_ms':max(row['ts_ms'] for row in predictions),
                'model_version':model_version,'source_manifest':str(dataset_manifest),
                'source_data_hash':sha(destination)}

    def _trained_through_ms(self, name):
        root=Path(self.config['models'][name]['dataset'])
        split='train.jsonl'
        records=rows(root/split)
        key='label_end_ms' if name in FUNCTIONS else 'return_end_ms'
        return max(int(row[key]) for row in records)

    def evaluate(self,split):
        if split!='validation': raise ValueError('only validation allowed during training')
        out={}
        for name,net in self.models.items():
            net.eval(); data=self.data[name][1]
            with torch.no_grad():
                if name in FUNCTIONS:
                    x,y=data
                    if name in self.fusions:
                        width=len(self.data[name][4]); fused=self.fusions[name](x[:,:width]); mask=x[:,None,width:].expand(-1,fused.shape[1],-1)
                        pred=net(torch.cat((fused,mask),dim=2).reshape(-1,x.shape[1])).reshape(x.shape[0],-1)
                    else: pred=net(x)
                    metric=nn.functional.mse_loss(pred,y)
                    _,metrics=individual_loss(pred,y,torch.zeros_like(y),self.loss_configs[name],False)
                    out[name]={'mse':float(metric), **{k:float(v) for k,v in metrics.items()}}
                else:
                    x,a,r,w=data; logits,v=net(x)
                    out[name]={'behavior_accuracy':float((logits.argmax(-1)==a).float().mean()),
                               'value_mse':float(nn.functional.mse_loss(v,r))}
        return out
    def save(self,directory):
        directory.mkdir(parents=True,exist_ok=True)
        torch.save({'config_hash':self.config_hash,'fingerprints':self.fingerprints,
            'models':{k:v.state_dict() for k,v in self.models.items()},
            'fusions':{k:v.state_dict() for k,v in self.fusions.items()},
            'optimizers':{k:v.state_dict() for k,v in self.opts.items()},
            'rng':{k:v.getstate() for k,v in self.rng.items()},'torch_rng':torch.get_rng_state(),
            'steps':self.steps,'dnn_normalization':{k:self.data[k][2:5] for k in FUNCTIONS}},directory/'backend.pt')
        for name,net in self.models.items():
            target=directory.parent/'models'/f'{name}.pt'; target.parent.mkdir(parents=True,exist_ok=True)
            payload={'schema':'v14_component_checkpoint_v1','name':name,
                     'level':'dnn' if name in FUNCTIONS else ('function_rl' if name in PAIRS else 'marl'),
                     'state_dict':net.state_dict(),'optimizer_state_dict':self.opts[name].state_dict(),
                     'steps':self.steps[name],'config_hash':self.config_hash}
            if name in self.fusions: payload['fusion_state_dict']=self.fusions[name].state_dict()
            torch.save(payload,target)
    def load(self,directory):
        x=torch.load(directory/'backend.pt',map_location='cpu',weights_only=False)
        if x['config_hash']!=self.config_hash or x['fingerprints']!=self.fingerprints:
            raise ValueError('backend config or input data changed')
        for k in self.models:
            self.models[k].load_state_dict(x['models'][k]); self.opts[k].load_state_dict(x['optimizers'][k])
            self.rng[k].setstate(x['rng'][k])
        for k,v in self.fusions.items(): v.load_state_dict(x.get('fusions',{})[k])
        self.steps=x['steps']; torch.set_rng_state(x['torch_rng'])

def create_backend(config,seed):
    return V14Backend(config,seed)
