import csv, json, os, time
from pathlib import Path
from .pipeline import Engine,Store,key,digest,js

def peek(path,cursor,kind,engine,live=False):
    p=Path(path)
    with p.open('rb') as f:
        header=f.readline()
        if not header.endswith(b'\n'): return None
        identity=digest([str(p.resolve()),header.decode()]); offset=cursor.get('offset',len(header))
        if cursor and (cursor['identity']!=identity or p.stat().st_size<offset): raise ValueError('CSV replaced or truncated; replay required')
        f.seek(offset)
        while True:
            line=f.readline()
            if not line or (live and not line.endswith(b'\n')): return None
            end=f.tell(); raw=next(csv.DictReader([header.decode(),line.decode()]))
            if raw.get('instrument')!=engine.c['instrument']:
                offset=end; continue
            raw['kind']=kind
            return engine.validate(raw),{'offset':end,'identity':identity}

def run(root,config,lhs,rhs,live=False,limit=None):
    store=Store(root); ch=digest(config); batch,state,cursors=store.load(ch); engine=Engine(config,state)
    paths={'LHS1':lhs,'RHS5':rhs}; total=0
    try:
        while limit is None or total<limit:
            rows=[]; count=0; newc=dict(cursors)
            while count<config['batch_events'] and (limit is None or total+count<limit):
                pending=[]
                for kind,path in paths.items():
                    item=peek(path,newc.get(kind,{}),kind,engine,live)
                    if item and (not live or item[0]['available_ms']<=int(time.time()*1000)):
                        pending.append((key(item[0]),kind,*item))
                if not pending: break
                _,kind,r,cursor=min(pending); rows.extend(engine.process(r)); newc[kind]=cursor; count+=1
            if not count: break
            batch+=1; store.commit(batch,rows,engine.s,newc,ch); cursors=newc; total+=count
        return total
    finally: store.db.close()

def poll(root,config,lhs,rhs,interval):
    while True:
        n=run(root,config,lhs,rhs,live=True,limit=config['batch_events'])
        if n<config['batch_events']: time.sleep(interval)

def export_features(root,config,registry,function,dest):
    """Export an individual model's causal canonical LHS/RHS dependency values.

    No upstream-function predictions, approvals, or final decisions are injected.
    Function-pair records remain available to the separate Function RL layer.
    """
    import pyarrow.parquet as pq
    from .pipeline import Engine
    store=Store(root); _,_,_=store.load(digest(config)); engine=Engine(config)
    try:
        with open(dest,'w') as out:
            for (manifest,) in store.db.execute('SELECT files FROM batches ORDER BY batch'):
                records=[]
                for name in json.loads(manifest):
                    records.extend(pq.read_table(store.root/name).to_pylist())
                records.sort(key=lambda r:(r['available_ms'],0 if r['layer'].startswith('RHS') else 1,r['seq'],{'LHS1':0,'LHS2':1,'LHS3':2,'LHS4':3,'RHS5':0,'RHS4':1,'RHS3':2,'RHS2':3}[r['layer']]))
                for r in records:
                    r['payload']=json.loads(r.pop('payload_json')); engine.s['latest'][r['layer']]=r
                    if r['layer'] in trigger_layers_for(function):
                        asof=r['available_ms']
                        out.write(js({'ts_ms':asof,'trigger':r['layer'],'features':engine.features(function,registry,asof)})+'\n')
    finally:
        store.db.close()


def trigger_layers_for(function):
    """Dependency-chain completion triggers for each first-order function."""
    if function==1: return ('RHS2',)
    if function==2: return ('LHS4',)
    return ('LHS4','RHS2')

def _lines(path):
    with open(path) as f:
        yield from f

def import_ledger(root,decisions=None,trades=None):
    store=Store(root)
    try:
        with store.db:
            if decisions:
                for line in _lines(decisions):
                    x=json.loads(line)
                    if x['function'] not in range(1,8): raise ValueError('invalid function')
                    store.db.execute('INSERT INTO decisions VALUES(?,?,?,?,?,?)',(x['decision_id'],x['trade_id'],x['function'],x['ts_ms'],js(x['value']),js(x.get('features')) if x.get('features') is not None else None))
            if trades:
                for line in _lines(trades):
                    x=json.loads(line); old=store.db.execute('SELECT payload FROM trades WHERE trade_id=?',(x['trade_id'],)).fetchone()
                    if old and json.loads(old[0])!=x: raise ValueError('conflicting trade record')
                    store.db.execute('INSERT OR IGNORE INTO trades VALUES(?,?,?,?)',(x['trade_id'],x.get('entry_ms'),x.get('exit_ms'),js(x)))
    finally: store.db.close()

def export_rl(root,trade_id,asof,functions):
    from .training import observation
    return observation(root,trade_id,asof,functions)
