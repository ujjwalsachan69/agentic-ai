"""Generate strictly causal, session-isolated offline trajectories from logged decisions."""
import csv, json, math, hashlib, os, tempfile
from pathlib import Path
from .simulator_v15 import Quote, SimConfig, MarketSimulator, resolve_target
from .training import atomic_lines

PAIRS=tuple(f'F{i}-F{i+1}' for i in range(1,7)); AGENTS=PAIRS+('entry','exit'); FUNCTIONS=tuple(f'F{i}' for i in range(1,8))
SPLITS=('train','validation','test')

def number(x):
    if isinstance(x,bool): raise ValueError('boolean numeric value')
    v=float(x)
    if not math.isfinite(v): raise ValueError('nonfinite input')
    return v

def integer(x):
    if isinstance(x,bool) or int(x)!=float(x): raise ValueError('expected integer')
    return int(x)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def load_quotes(path,c):
    quotes=[]
    with open(path,newline='') as f:
        for r in csv.DictReader(f):
            t=integer(r['available_ms']); bid=number(r['bid']); ask=number(r['ask'])
            if t<0 or bid<=0 or ask<bid or any(abs(x/c.tick_size-round(x/c.tick_size))>1e-6 for x in (bid,ask)): raise ValueError('invalid quote')
            if quotes and t<=quotes[-1].ts_ms: raise ValueError('quote availability must strictly increase')
            quotes.append(Quote(t,bid,ask))
    if len(quotes)<2: raise ValueError('at least two quotes required')
    return quotes

def load_signals(path,quotes):
    bytime={q.ts_ms:i for i,q in enumerate(quotes)}; out=[]; previous=-1
    with open(path) as f:
        for line in f:
            if not line.strip(): continue
            r=json.loads(line); t=integer(r['ts_ms']); trained=integer(r['trained_through_ms'])
            if t<=previous or t not in bytime or t>=quotes[-1].ts_ms: raise ValueError('signal must match a nonterminal quote and strictly increase')
            if trained<0 or trained>=t or not r.get('model_version') or not r.get('behavior_version'): raise ValueError('causal model provenance required')
            if set(r['dnn'])!=set(FUNCTIONS) or set(r['actions'])!=set(AGENTS): raise ValueError('exact DNN/action keys required')
            dnn={k:number(r['dnn'][k]) for k in FUNCTIONS}; actions={}
            for k in AGENTS:
                a=r['actions'][k]
                if type(a)!=int or a not in ((0,1,2) if k in PAIRS else (0,1)): raise ValueError('invalid discrete action')
                actions[k]=a
            out.append((bytime[t],t,dnn,actions,r['model_version'],r['behavior_version'],trained)); previous=t
    if not out: raise ValueError('empty signals')
    return out

def common(sim,q):
    return [q.mid,(q.ask-q.bid)/sim.c.tick_size,float(sim.position),sim.unrealized_ticks(q),0. if sim.entry_ms is None else (q.ts_ms-sim.entry_ms)/1000,0. if sim.last_fill_ms is None else (q.ts_ms-sim.last_fill_ms)/1000,sim.equity(q)/sim.c.tick_value]

def observations(dnn,sim,q):
    state=common(sim,q); out={}
    for i,p in enumerate(PAIRS,1): out[p]=[dnn[f'F{i}'],dnn[f'F{i+1}']]+state
    out['entry']=[dnn['F1'],dnn['F2'],dnn['F3']]+state
    out['exit']=[dnn['F4'],dnn['F5'],dnn['F6'],dnn['F7']]+state
    return out

def replay(quotes,signals,c,session):
    sim=MarketSimulator(c); records=[]; audit=[]; pending_step=None; qi=0
    for idx,t,dnn,actions,model,behavior,trained in signals:
        while qi<=idx:
            sim.execute(quotes[qi]); qi+=1
        if sim.pending is not None: continue # no new decision while execution is unresolved
        q=quotes[idx]; eq=sim.equity(q)
        if pending_step is not None:
            pending_step['reward']=(eq-pending_step.pop('equity'))/c.reward_scale
            pending_step['reward_end_ms']=t
        obs=observations(dnn,sim,q); target=resolve_target(sim.position,actions)
        pending_step={'ts_ms':t,'observations':obs,'actions':actions,'equity':eq,'target':target,'model_version':model,'behavior_version':behavior}
        records.append(pending_step)
        audit.append({'session':session,'ts_ms':t,'trained_through_ms':trained,'model_version':model,'behavior_version':behavior,'dnn':dnn,'actions':actions,'target':target,'position':sim.position})
        sim.request(target,t)
    while qi<len(quotes):
        sim.execute(quotes[qi]); qi+=1
    terminal=quotes[-1]; eq=sim.force_flat(terminal)
    if pending_step is None: raise ValueError('no executable decisions')
    pending_step['reward']=(eq-pending_step.pop('equity'))/c.reward_scale
    pending_step['reward_end_ms']=terminal.ts_ms
    ret=0.
    for step in reversed(records):
        ret=step['reward']+c.gamma*ret
        step['return']=ret
        step['return_end_ms']=terminal.ts_ms
    output={a:[] for a in AGENTS}
    for step in records:
        for a in AGENTS:
            output[a].append({'ts_ms':step['ts_ms'],'return_end_ms':step['return_end_ms'],'reward_end_ms':step['reward_end_ms'],'observation':step['observations'][a],'action':step['actions'][a],'return':step['return'],'advantage':step['return'],'session':session,'model_version':step['model_version'],'behavior_version':step['behavior_version']})
    return output,audit,sim.fills,eq

def generate(config,output):
    c=SimConfig(**config['simulator']); embargo=integer(config['embargo_ms'])
    if embargo<0: raise ValueError('negative embargo')
    sessions=config['sessions']; seen=set(); grouped={s:[] for s in SPLITS}; prepared=[]
    for spec in sessions:
        sid=spec['id']; split=spec['split']
        if not isinstance(sid,str) or not sid or sid in seen or split not in SPLITS: raise ValueError('duplicate session or invalid split')
        seen.add(sid); quotes=load_quotes(spec['quotes'],c); signals=load_signals(spec['signals'],quotes)
        grouped[split].append((quotes[0].ts_ms,quotes[-1].ts_ms)); prepared.append((spec,quotes,signals))
    if any(not grouped[s] for s in SPLITS): raise ValueError('all three chronological splits required')
    for left,right in zip(SPLITS,SPLITS[1:]):
        if max(e for _,e in grouped[left])+embargo>=min(t for t,_ in grouped[right]): raise ValueError('session splits overlap or violate embargo')
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise FileExistsError('output must be empty; use a new directory')
    rows={a:{s:[] for s in SPLITS} for a in AGENTS}; audits=[]; fills=[]; summaries=[]; sources={}
    for spec,quotes,signals in prepared:
        data,audit,fill,pnl=replay(quotes,signals,c,spec['id'])
        for a in AGENTS: rows[a][spec['split']].extend(data[a])
        audits.extend(audit); fills.extend(dict(session=spec['id'],**x) for x in fill)
        summaries.append({'session':spec['id'],'split':spec['split'],'decisions':len(audit),'fills':len(fill),'net_pnl':pnl})
        for k in ('quotes','signals'): sources[spec[k]]=sha(spec[k])
    for a in AGENTS:
        for s in SPLITS:
            records=sorted(rows[a][s],key=lambda x:x['ts_ms']); atomic_lines(out/a/f'{s}.jsonl',records)
    atomic_lines(out/'decision_audit.jsonl',audits); atomic_lines(out/'fills.jsonl',fills)
    manifest={'version':'v16','simulator':config['simulator'],'embargo_ms':embargo,'sources':sources,'sessions':summaries,'observation_dims':{a:len(rows[a]['train'][0]['observation']) for a in AGENTS},'action_counts':{a:3 if a in PAIRS else 2 for a in AGENTS},'reward':'discounted future team equity changes / reward_scale; advantage=return (zero baseline)','execution':'next eligible historical quote; bid/ask, adverse slippage, fees; forced terminal close','trajectory_provenance':'v15 causal historical replay of explicitly supplied frozen/cross-fitted behavior decisions'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    return manifest

def backend_config(base,trajectory_root,output):
    config=json.loads(Path(base).read_text()); root=Path(trajectory_root).resolve(); manifest=json.loads((root/'manifest.json').read_text())
    for a in AGENTS:
        tr=[x for x in manifest['sessions'] if x['split']=='train']; va=[x for x in manifest['sessions'] if x['split']=='validation']
        # Exact row timestamps and reward ends, not inferred session times.
        train=[json.loads(x) for x in (root/a/'train.jsonl').read_text().splitlines()]
        val=[json.loads(x) for x in (root/a/'validation.jsonl').read_text().splitlines()]
        spec=config['models'][a]; spec.update(dataset=str(root/a),observation_dim=manifest['observation_dims'][a],action_count=manifest['action_counts'][a],train_end_ms=max(r['return_end_ms'] for r in train)+1,validation_start_ms=min(r['ts_ms'] for r in val),trajectory_provenance=manifest['trajectory_provenance'])
    dest=Path(output); dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+'.tmp'); tmp.write_text(json.dumps(config,indent=2)+'\n'); tmp.replace(dest); return config
