"""Append-only CSV, causal layer state, immutable Parquet batches and SQLite ledger."""
import csv, json, math, os, sqlite3, hashlib
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

LAYERS=('LHS1','LHS2','LHS3','LHS4','RHS5','RHS4','RHS3','RHS2')
def js(x): return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))
def digest(x): return hashlib.sha256(js(x).encode()).hexdigest()
def ratio(a,b): return (a-b)/(a+b) if a is not None and b is not None and a+b else None
def num(x):
    v=float(x)
    if not math.isfinite(v): raise ValueError('nonfinite value')
    return v
def key(r): return (r['available_ms'], 0 if r['layer']=='RHS5' else 1, r['seq'])

class Engine:
    def __init__(self,c,state=None):
        self.c=c; self.s=state or {'lhs':[],'rhs':[],'latest':{},'last':{},'last_key':None}
    def emit(self,layer,t,seq,payload,obs=None):
        r={'layer':layer,'available_ms':t,'observation_ms':t if obs is None else obs,'seq':seq,'payload':payload}
        self.s['latest'][layer]=r; return r
    def validate(self,r):
        t=int(r['ts_ms']); seq=int(r.get('seq') or 0)
        if t<0 or seq<0 or r['instrument']!=self.c['instrument']: raise ValueError('instrument/time/sequence')
        tick=self.c['tick_size']
        if r['kind']=='LHS1':
            v={k:num(r[k]) for k in ('price','bid','ask','bid_depth','ask_depth','buy_qty','sell_qty')}
            for k in ('cancel_bid_qty','cancel_ask_qty','add_bid_qty','add_ask_qty','execute_bid_qty','execute_ask_qty'):
                v[k]=num(r[k]) if r.get(k) not in (None,'') else None
            for k,x in r.items():
                if k not in v and x not in (None,''): v[k]=x
            if min(v['price'],v['bid'])<=0 or v['bid']>v['ask'] or any(x<0 for k,x in v.items() if isinstance(x,float) and k not in ('price','bid','ask')): raise ValueError('invalid LHS values')
            if any(abs(v[k]/tick-round(v[k]/tick))>1e-6 for k in ('price','bid','ask')): raise ValueError('off tick grid')
            available=int(r.get('available_ms') or t)
        else:
            if t%60000: raise ValueError('RHS timestamp not minute aligned')
            v={k:num(r[k]) for k in ('open','high','low','close','volume')}
            if v['low']<=0 or v['volume']<0 or not v['low']<=min(v['open'],v['close'])<=max(v['open'],v['close'])<=v['high']: raise ValueError('invalid OHLCV')
            if any(abs(v[k]/tick-round(v[k]/tick))>1e-6 for k in ('open','high','low','close')): raise ValueError('off tick grid')
            t=t+60000 if self.c['rhs_timestamp']=='open' else t
            available=int(r.get('available_ms') or t)
        if available<t: raise ValueError('availability precedes observation')
        return {'layer':r['kind'],'available_ms':available,'observation_ms':t,'seq':seq,'payload':v}
    def process(self,r):
        k=key(r)
        if self.s['last_key'] is not None and k<=tuple(self.s['last_key']): raise ValueError('late, duplicate or out-of-order cross-stream record; replay required')
        self.s['last_key']=list(k); layer=r['layer']; t=r['available_ms']; seq=r['seq']; v=r['payload']; obs=r['observation_ms']
        last=self.s['last'].get(layer); gap=bool(last and ((layer=='LHS1' and (t-last[0]>self.c['max_lhs_gap_ms'] or ((self.c.get('sequence_mode')=='global' or t==last[0]) and seq!=last[1]+1))) or (layer=='RHS5' and obs-last[2]!=60000)))
        self.s['last'][layer]=[t,seq,obs]
        out=[self.emit(layer,t,seq,v,obs)]
        if layer=='LHS1':
            if gap: self.s['lhs']=[]
            a=self.s['lhs']; a.append([obs,v]); a[:]=a[-self.c['lhs_window']:]
            first=a[0][1]; dt=(obs-a[0][0])/1000
            buy=sum(x[1]['buy_qty'] for x in a); sell=sum(x[1]['sell_qty'] for x in a)
            mid=(v['bid']+v['ask'])/2; oldmid=(first['bid']+first['ask'])/2
            d={'midpoint':mid,'spread':v['ask']-v['bid'],'spread_ticks':(v['ask']-v['bid'])/self.c['tick_size'],'mid_change':mid-oldmid,'mid_velocity':(mid-oldmid)/dt if dt else None,'bid_depth':v['bid_depth'],'ask_depth':v['ask_depth'],'resting_imbalance':ratio(v['bid_depth'],v['ask_depth']),'buy_volume':buy,'sell_volume':sell,'flow_imbalance':ratio(buy,sell),'window_count':len(a),'sequence_gap':gap}
            for name in ('cancel','add','execute'):
                for side in ('bid','ask'):
                    field=f'{name}_{side}_qty'; vals=[x[1][field] for x in a]; d[field]=sum(vals) if all(x is not None for x in vals) else None
            out.append(self.emit('LHS2',t,seq,d,obs))
            valid=not gap and len(a)>=self.c['lhs_min_count'] and dt<=self.c['max_lhs_gap_ms']*self.c['lhs_window']/1000
            c={'book_valid':not gap,'window_ready':valid,'flow_known':d['flow_imbalance'] is not None,'spread_valid':d['spread']>=0,'status':'KNOWN' if valid else 'UNKNOWN'}
            out.append(self.emit('LHS3',t,seq,c,obs))
            p={'conditions':c,'flow_imbalance':d['flow_imbalance'] if valid else None,'resting_imbalance':d['resting_imbalance'] if valid else None,'status':c['status']}
            out.append(self.emit('LHS4',t,seq,p,obs))
        else:
            a=self.s['rhs'];
            if gap: a.clear()
            a.append([obs,v]); a[:]=a[-self.c['rhs_window']:]
            d={'timeframes':{}}
            for n in self.c['rhs_timeframes']:
                if obs%(n*60000): continue
                bars=a[-n:]
                if len(bars)<n or any(bars[i][0]-bars[i-1][0]!=60000 for i in range(1,len(bars))): continue
                b=[x[1] for x in bars]; d['timeframes'][str(n)]={'open':b[0]['open'],'high':max(x['high'] for x in b),'low':min(x['low'] for x in b),'close':b[-1]['close'],'volume':sum(x['volume'] for x in b),'asof_ms':obs}
            one=d['timeframes'].get('1'); prev=a[-2][1] if len(a)>1 else None
            if one: one.update({'midpoint':(v['high']+v['low'])/2,'range':v['high']-v['low'],'close_change':v['close']-prev['close'] if prev else None})
            out.append(self.emit('RHS4',t,seq,d,obs))
            c={'timeframes':{n:{'direction':None if x.get('close_change') is None else (1 if x['close_change']>0 else -1 if x['close_change']<0 else 0)} for n,x in d['timeframes'].items()},'contiguous':not gap}
            out.append(self.emit('RHS3',t,seq,c,obs))
            p={'direction':c['timeframes'].get('1',{}).get('direction'),'timeframes':d['timeframes'],'conditions':c,'status':'KNOWN' if c['timeframes'].get('1',{}).get('direction') is not None else 'UNKNOWN'}
            out.append(self.emit('RHS2',t,seq,p,obs))
        return out
    def features(self,function,registry,asof):
        """Resolve first-order inputs from canonical LHS/RHS dependency layers only.

        Function-to-function combinations are deliberately excluded here and belong
        to the second-order Function RL layer.
        """
        result={}
        for spec in registry[f'F{function}']:
            if 'layer' not in spec or 'source_function' in spec:
                raise ValueError('individual intelligence may consume canonical LHS/RHS dependencies only')
            name=spec['name']; value=None
            r=self.s['latest'].get(spec['layer'])
            available=r['available_ms'] if r else None
            payload=r['payload'] if r else None
            if available is not None and 0<=asof-available<=spec['max_age_ms'] and isinstance(payload,dict):
                value=payload
                for part in spec['path'].split('.'):
                    if not isinstance(value,dict) or part not in value:
                        value=None; break
                    value=value[part]
            result[name]=value
        return result

class Store:
    def __init__(self,root):
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True)
        (self.root/'ledger').mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.root/'ledger'/'ledger.sqlite')
        self.db.execute('PRAGMA journal_mode=WAL'); self.db.executescript('''CREATE TABLE IF NOT EXISTS checkpoint(id INTEGER PRIMARY KEY CHECK(id=1),batch INTEGER,state TEXT,cursors TEXT,config_hash TEXT); CREATE TABLE IF NOT EXISTS decisions(decision_id TEXT PRIMARY KEY,trade_id TEXT NOT NULL,function INTEGER NOT NULL CHECK(function BETWEEN 1 AND 7),ts_ms INTEGER NOT NULL,value TEXT NOT NULL,features TEXT); CREATE TABLE IF NOT EXISTS trades(trade_id TEXT PRIMARY KEY,entry_ms INTEGER,exit_ms INTEGER,payload TEXT NOT NULL); CREATE TABLE IF NOT EXISTS batches(batch INTEGER PRIMARY KEY,files TEXT NOT NULL);''')
    def load(self,config_hash):
        x=self.db.execute('SELECT batch,state,cursors,config_hash FROM checkpoint WHERE id=1').fetchone()
        if x and x[3]!=config_hash: raise ValueError('config changed; use a new store or replay')
        return (x[0],json.loads(x[1]),json.loads(x[2])) if x else (0,None,{})
    def commit(self,batch,rows,state,cursors,config_hash):
        import pyarrow as pa, pyarrow.parquet as pq
        groups={}
        for r in rows:
            date=datetime.fromtimestamp(r['available_ms']/1000,timezone.utc).date().isoformat()
            groups.setdefault((r['layer'],date),[]).append(r)
        files=[]
        for (layer,date),items in groups.items():
            folder=self.root/'data'/layer/f'date={date}'; folder.mkdir(parents=True,exist_ok=True)
            dest=folder/f'batch-{batch:012d}.parquet'; tmp=dest.with_suffix('.tmp')
            table=pa.Table.from_pylist([dict(layer=x['layer'],available_ms=x['available_ms'],observation_ms=x['observation_ms'],seq=x['seq'],payload_json=js(x['payload'])) for x in items])
            pq.write_table(table,tmp,compression='zstd'); os.replace(tmp,dest); files.append(str(dest.relative_to(self.root)))
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO batches VALUES(?,?)',(batch,js(files)))
            self.db.execute('INSERT OR REPLACE INTO checkpoint VALUES(1,?,?,?,?)',(batch,js(state),js(cursors),config_hash))
    def decisions(self,trade,functions,asof):
        result=[]
        for f in functions:
            r=self.db.execute('SELECT decision_id,trade_id,function,ts_ms,value FROM decisions WHERE trade_id=? AND function=? AND ts_ms<=? ORDER BY ts_ms DESC,decision_id DESC LIMIT 1',(trade,f,asof)).fetchone()
            if not r: raise ValueError('incomplete decision group')
            result.append({'decision_id':r[0],'trade_id':r[1],'function':r[2],'ts_ms':r[3],'value':json.loads(r[4])})
        return result
