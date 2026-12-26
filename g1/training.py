"""V13 causal training interfaces. No broker or implicit label generation."""
import csv, hashlib, json, math, os, tempfile
from pathlib import Path
from .pipeline import Store, js, digest

GROUPS=tuple((i,i+1) for i in range(1,7))+((1,2,3),(4,5,6))

def validate_registry(reg):
    if set(reg)!={f'F{i}' for i in range(1,8)}: raise ValueError('registry must contain exactly F1-F7')
    valid_layers=('LHS1','LHS2','LHS3','LHS4','RHS5','RHS4','RHS3','RHS2')
    for fn,fields in reg.items():
        names=set()
        if not fields: raise ValueError(f'{fn}: empty')
        for s in fields:
            common={'name','path','max_age_ms'}
            is_layer=set(s)==common|{'layer'} and s.get('layer') in valid_layers
            is_function_source=set(s)==common|{'source_function'} and type(s.get('source_function')) is int and 1<=s['source_function']<int(fn[1:])
            if (not (is_layer or is_function_source) or type(s['max_age_ms']) is not int or
                s['max_age_ms']<0 or not isinstance(s['path'],str) or not s['path'] or
                not isinstance(s['name'],str) or not s['name'] or s['name'] in names):
                raise ValueError(f'{fn}: invalid field {s}')
            names.add(s['name'])

def causal_trade(x,asof):
    """Allowlist only information actually observable by cutoff. Completed-trade snapshots are not position history."""
    out={'trade_id':x['trade_id']}
    if x.get('entry_ms') is not None and x['entry_ms']<=asof:
        for k in ('entry_ms','entry_price','side','entry_qty'):
            if k in x: out[k]=x[k]
    if x.get('exit_ms') is not None and x['exit_ms']<=asof:
        for k in ('exit_ms','exit_price','exit_qty','realized_pnl','fees'):
            if k in x: out[k]=x[k]
    return out

def observation(root,trade_id,asof,functions):
    if tuple(functions) not in GROUPS: raise ValueError('invalid decision group')
    s=Store(root)
    try:
        row=s.db.execute('SELECT payload FROM trades WHERE trade_id=?',(trade_id,)).fetchone()
        if not row: raise ValueError('unknown trade')
        return {'asof_ms':asof,'rhs1':causal_trade(json.loads(row[0]),asof),'decisions':s.decisions(trade_id,functions,asof)}
    finally: s.db.close()

def outcome(root,trade_id,asof):
    s=Store(root)
    try:
        row=s.db.execute('SELECT payload FROM trades WHERE trade_id=?',(trade_id,)).fetchone()
        if not row: raise ValueError('unknown trade')
        x=json.loads(row[0]); end=x.get('exit_ms')
        if end is None or end>asof: raise ValueError('trade outcome not yet observable')
        if x.get('realized_pnl') is None or x.get('fees') is None: raise ValueError('explicit realized_pnl and fees required')
        if not all(math.isfinite(float(x[k])) for k in ('realized_pnl','fees')) or x['fees']<0: raise ValueError('invalid outcome')
        return {'trade_id':trade_id,'reward_available_ms':end,'net_reward':x['realized_pnl']-x['fees'],'source':'explicit_trade_record'}
    finally: s.db.close()

def atomic_lines(path,rows):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.tmp-')
    try:
        with os.fdopen(fd,'w') as f:
            for row in rows: f.write(js(row)+'\n')
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def split_labeled(features,labels,output,embargo_ms):
    """Split on unique timestamps; require labels with known end time and remove boundary overlap."""
    if embargo_ms<0: raise ValueError('negative embargo')
    lab={}
    with open(labels,newline='') as f:
        for r in csv.DictReader(f):
            k=(int(r['ts_ms']),r['trigger']); end=int(r['label_end_ms']); value=float(r['label'])
            if k in lab or end<k[0] or not math.isfinite(value): raise ValueError('invalid/duplicate label')
            lab[k]=(end,value)
    rows=[]; seen=set()
    with open(features) as f:
        for line in f:
            r=json.loads(line); k=(r['ts_ms'],r['trigger'])
            if k in seen: raise ValueError('duplicate feature key')
            seen.add(k)
            if k in lab: rows.append(dict(ts_ms=k[0],trigger=k[1],features=r['features'],label=lab[k][1],label_end_ms=lab[k][0]))
    times=sorted({r['ts_ms'] for r in rows}); n=len(times)
    if n<20: raise ValueError('at least 20 unique labeled timestamps required')
    b1,b2=times[int(n*.7)],times[int(n*.85)]; groups={'train':[],'validation':[],'test':[]}; excluded=0
    for r in rows:
        t,e=r['ts_ms'],r['label_end_ms']
        if t<b1 and e<b1-embargo_ms: g='train'
        elif t>=b1+embargo_ms and t<b2 and e<b2-embargo_ms: g='validation'
        elif t>=b2+embargo_ms: g='test'
        else: excluded+=1; continue
        groups[g].append(r)
    if any(not v for v in groups.values()): raise ValueError('empty split after embargo')
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    for g,v in groups.items(): atomic_lines(out/f'{g}.jsonl',v)
    manifest={'counts':{g:len(v) for g,v in groups.items()},'excluded':excluded,'embargo_ms':embargo_ms,'boundaries':[b1,b2],'policy':'label end strictly before next split minus embargo; timestamp group stays together'}
    (out/'manifest.json').write_text(js(manifest)+'\n'); return manifest

def write_predictions(root,function,rows,model_version,context_file=None):
    """Persist externally generated causal predictions; model inference remains separate."""
    if not model_version or not 1<=function<=7: raise ValueError('function/version')
    contexts={}
    if context_file:
        with open(context_file) as f:
            for line in f:
                x=json.loads(line); k=(x['ts_ms'],x['trigger'])
                if k in contexts: raise ValueError('duplicate context')
                contexts[k]=x['trade_id']
    s=Store(root)
    try:
        with s.db:
            s.db.execute('CREATE TABLE IF NOT EXISTS predictions(prediction_id TEXT PRIMARY KEY,function INTEGER,ts_ms INTEGER,trigger TEXT,model_version TEXT,value REAL,features TEXT,UNIQUE(function,ts_ms,trigger,model_version))')
            for x in rows:
                k=(x['ts_ms'],x['trigger']); value=float(x['prediction'])
                if not math.isfinite(value): raise ValueError('nonfinite prediction')
                pid=digest([function,*k,model_version]); features=js(x['features'])
                s.db.execute('INSERT INTO predictions VALUES(?,?,?,?,?,?,?) ON CONFLICT(prediction_id) DO NOTHING',(pid,function,*k,model_version,value,features))
                old=s.db.execute('SELECT value,features FROM predictions WHERE prediction_id=?',(pid,)).fetchone()
                if old!=(value,features): raise ValueError('prediction version collision')
                if k in contexts:
                    trade=contexts[k]; did=digest([pid,trade]); val=js({'prediction':value,'model_version':model_version,'prediction_id':pid})
                    s.db.execute('INSERT INTO decisions VALUES(?,?,?,?,?,?) ON CONFLICT(decision_id) DO NOTHING',(did,trade,function,k[0],val,features))
                    if s.db.execute('SELECT trade_id,value,features FROM decisions WHERE decision_id=?',(did,)).fetchone()!=(trade,val,features): raise ValueError('decision collision')
    finally: s.db.close()
