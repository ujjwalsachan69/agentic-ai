"""V6 causal dependency pipeline. UTC epoch ms; one instrument; paper research only."""
import csv,json,math,sqlite3,hashlib,os
from collections import deque
from pathlib import Path

VERSION='7.0.0'
OPT=('cancel_bid_qty','cancel_ask_qty','add_bid_qty','add_ask_qty','execute_bid_qty','execute_ask_qty')
# Source-grounded LHS2 family references; unresolved fields remain explicit.
LHS_FAMILIES={
 'F2':['F1','F2','F4','F5'], 'F3':['F2','F3','F6','F9'],
 'F4':['F2','F3','F4','F5','F6','F7','F9'], 'F5':['F1','F2','F4','F5','F8','F11'],
 'F6':['F2','F3','F4','F5','F6','F9','F10'], 'F7':['F1','F2','F3','F6','F7','F8','F9','F12']}
IMPLEMENTED_FAMILIES={'F1':['price','bid','ask','spread_ticks'],'F2':['bid_depth','ask_depth','depth_imbalance','depth_change'],'F3':['flow','flow_change'],'F4':['cancel_imbalance','add_imbalance','execute_imbalance']}
RHS_MODE={'F1':'live_rhs2','F2':'confirmed_direction','F3':'confirmed_direction','F4':'stored_parameters','F5':'stored_parameters','F6':'stored_parameters','F7':'stored_parameters'}
UNRESOLVED={
 'F2':['safe_distance','reach_fill_probability','replenishment','order_state'],
 'F3':['P1','P2','delta_tolerance','target_inventory','bid_ask_conversion','inventory_state'],
 'F4':['P1','P2','aggression_score','inventory_state','stored_rhs_parameters'],
 'F5':['stop_distance','opposite_order_distance','inventory_state','stored_rhs_parameters'],
 'F6':['live_delta','delta_tolerance','order_block_state','stored_rhs_parameters'],
 'F7':['exhaustion','recovery_quantity','inventory_state','stored_rhs_parameters']}

def dump(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def ratio(a,b):return a/b if b else None
def imb(a,b):return ratio(a-b,a+b) if a is not None and b is not None else None
def number(x):
 v=float(x)
 if not math.isfinite(v):raise ValueError('nonfinite')
 return v
def grid(v,t):return abs(v/t-round(v/t))<1e-7

def parse(path,kind,instrument,tick_size,time_mode):
 last=None
 with open(path,newline='') as f:
  for r in csv.DictReader(f):
   if r['instrument']!=instrument:continue
   t=int(r['ts_ms']);q=0 if kind=='RHS5' else int(r['seq'])
   if t<0 or q<0:raise ValueError('negative timestamp/sequence')
   if kind=='RHS5':
    if t%60000:raise ValueError('bar not minute aligned')
    if time_mode=='open':t+=60000
    v={k:number(r[k]) for k in ('open','high','low','close','volume')}
    if v['low']<=0 or v['volume']<0 or not v['low']<=min(v['open'],v['close'])<=max(v['open'],v['close'])<=v['high']:raise ValueError('invalid OHLC')
    if any(not grid(v[k],tick_size) for k in ('open','high','low','close')):raise ValueError('off-grid OHLC')
   else:
    v={k:number(r[k]) for k in ('price','bid','ask','bid_depth','ask_depth','buy_qty','sell_qty')}
    if min(v['price'],v['bid'])<=0 or v['bid']>v['ask'] or min(v[k] for k in ('bid_depth','ask_depth','buy_qty','sell_qty'))<0:raise ValueError('invalid tick')
    if any(not grid(v[k],tick_size) for k in ('price','bid','ask')):raise ValueError('off-grid tick')
    for k in OPT:
     v[k]=None if not r.get(k) else number(r[k])
     if v[k] is not None and v[k]<0:raise ValueError('negative optional quantity')
    for side in ('bid','ask'):
     k=side+'_levels_json'; levels=json.loads(r[k]) if r.get(k) else None
     if levels is not None:
      levels=[[number(p),number(z)] for p,z in levels]
      if any(p<=0 or z<0 or not grid(p,tick_size) for p,z in levels):raise ValueError('invalid book')
      if levels!=sorted(levels,reverse=side=='bid'):raise ValueError('unsorted book')
     v[k]=levels
   key=(t,q)
   if last is not None and key<=last:raise ValueError('unsorted or duplicate input')
   last=key;yield t,q,v

class DB:
 def __init__(self,path):
  self.c=sqlite3.connect(path);self.c.execute('PRAGMA foreign_keys=ON')
  self.c.executescript('''CREATE TABLE meta(k TEXT PRIMARY KEY,v TEXT); CREATE TABLE records(id INTEGER PRIMARY KEY,layer TEXT NOT NULL,ts INTEGER NOT NULL,seq INTEGER NOT NULL,res TEXT NOT NULL,payload TEXT NOT NULL,UNIQUE(layer,ts,seq,res));CREATE TABLE edges(child INTEGER NOT NULL REFERENCES records(id),parent INTEGER NOT NULL REFERENCES records(id),PRIMARY KEY(child,parent),CHECK(child!=parent));''')
 def put(self,layer,t,q,res,v,parents=()):
  cur=self.c.execute('INSERT INTO records(layer,ts,seq,res,payload) VALUES(?,?,?,?,?)',(layer,t,q,res,dump(v)));i=cur.lastrowid
  self.c.executemany('INSERT OR IGNORE INTO edges VALUES(?,?)',[(i,p) for p in parents]);return i
 def meta(self,k,v):self.c.execute('INSERT INTO meta VALUES(?,?)',(k,dump(v)))
 def close(self):self.c.commit();self.c.close()

class Engine:
 def __init__(self,db,tick=.25,window=5,imbalance=.5):
  self.d=db;self.tick=tick;self.w=window;self.threshold=imbalance;self.raw=deque(maxlen=5);self.bars={n:deque(maxlen=window) for n in (1,3,5)};self.prev={};self.ticks=deque(maxlen=window);self.lastbar=None;self.sec=None;self.secticks=[]
 def bar(self,t,v):
  if self.lastbar is not None and t-self.lastbar!=60000:
   self.raw.clear();[x.clear() for x in self.bars.values()];self.prev.clear()
  self.lastbar=t;rid=self.d.put('RHS5',t,0,'1m',v);self.raw.append((t,v,rid));self.bars[1].append((t,v,[rid]))
  for n in (3,5):
   a=list(self.raw)[-n:]
   if t%(n*60000)==0 and len(a)==n and all(a[i][0]-a[i-1][0]==60000 for i in range(1,n)):
    self.bars[n].append((t,{'open':a[0][1]['open'],'high':max(z[1]['high'] for z in a),'low':min(z[1]['low'] for z in a),'close':a[-1][1]['close'],'volume':sum(z[1]['volume'] for z in a)},[z[2] for z in a]))
  for n,hist in self.bars.items():
   if not hist or hist[-1][0]!=t:continue
   a=list(hist);b=a[-1][1];ready=len(a)==self.w and all(a[i][0]-a[i-1][0]==n*60000 for i in range(1,len(a)))
   trs=[max(z[1]['high']-z[1]['low'],abs(z[1]['high']-a[i-1][1]['close']),abs(z[1]['low']-a[i-1][1]['close'])) if i else z[1]['high']-z[1]['low'] for i,z in enumerate(a)]
   d=dict(b,sma_close=sum(z[1]['close'] for z in a)/len(a) if ready else None,momentum=b['close']-a[0][1]['close'] if ready else None,atr=sum(trs)/len(trs) if ready else None,rolling_vwap=ratio(sum((z[1]['high']+z[1]['low']+z[1]['close'])/3*z[1]['volume'] for z in a),sum(z[1]['volume'] for z in a)) if ready else None,ready=ready)
   parents=[p for z in a for p in z[2]]
   if ready and len(a)==self.w:
    # First ATR true range uses high-low, not previous close; no hidden parent.
    pass
   i=self.d.put('RHS4',t,0,f'{n}m',d,parents)
   self.prev[f'RHS4_{n}']=(t,i,d)
   c={'trend':None if not ready else (1 if d['momentum']>self.tick else -1 if d['momentum']<-self.tick else 0),'above_sma':None if not ready else b['close']>d['sma_close'],'ready':ready}
   ci=self.d.put('RHS3',t,0,f'{n}m',{'raw':b,'derived':d,'conditions':c},[i]+parents)
   self.prev[f'RHS3_{n}']=(t,ci,{'raw':b,'derived':d,'conditions':c})
  # RHS2 is a cumulative snapshot, not merely a direction scalar.
  snap={};deps=[]
  for n in (1,3,5):
   x=self.prev.get(f'RHS3_{n}');fresh=x is not None and 0<=t-x[0]<=120000*n and x[2]['conditions']['ready']
   snap[f'{n}m']={'record_id':x[1] if x else None,'asof':x[0] if x else None,'fresh':fresh,'raw':x[2]['raw'] if fresh else None,'derived':x[2]['derived'] if fresh else None,'conditions':x[2]['conditions'] if fresh else None}
   if fresh:deps.append(x[1])
  one=snap['1m'];c=one['conditions'];direction=None
  if c is not None:direction=c['trend'] if c['trend'] and c['above_sma']==(c['trend']>0) else 0
  ii=self.d.put('RHS2',t,0,'cumulative',{'timeframes':snap,'direction':direction,'human_approved':None,'status':'partial_research_spec'},deps)
  self.prev['RHS2']=(t,ii,{'direction':direction,'timeframes':snap})
 def tick_event(self,t,q,v):
  sec=t//1000*1000
  if self.sec is not None and sec!=self.sec:self.flush()
  if self.sec is None:self.sec=sec
  rid=self.d.put('LHS1',t,q,'tick',v);self.secticks.append((t,q,v,rid));self.ticks.append((t,q,v,rid));a=list(self.ticks)
  buy=sum(z[2]['buy_qty'] for z in a);sell=sum(z[2]['sell_qty'] for z in a)
  def total(k):return sum(z[2][k] for z in a) if all(z[2][k] is not None for z in a) else None
  def oi(prefix):return imb(total(prefix+'_bid_qty'),total(prefix+'_ask_qty'))
  old=a[-2][2] if len(a)>1 else None
  d={'spread_ticks':(v['ask']-v['bid'])/self.tick,'depth_imbalance':imb(v['bid_depth'],v['ask_depth']),'flow':imb(buy,sell),'flow_change':None,'depth_change':None,'bid_depth':v['bid_depth'],'ask_depth':v['ask_depth'],'cancel_imbalance':oi('cancel'),'execute_imbalance':oi('execute'),'add_imbalance':oi('add'),'ready':len(a)==self.w}
  if old:
   prior=list(a)[:-1];pb=sum(z[2]['buy_qty'] for z in prior);ps=sum(z[2]['sell_qty'] for z in prior);pf=imb(pb,ps);pd=imb(old['bid_depth'],old['ask_depth'])
   d['flow_change']=None if pf is None or d['flow'] is None else d['flow']-pf;d['depth_change']=None if pd is None or d['depth_imbalance'] is None else d['depth_imbalance']-pd
  di=self.d.put('LHS2',t,q,'tick',d,[z[3] for z in a]);c={'positive_flow':None if not d['ready'] or d['flow'] is None else d['flow']>self.threshold,'negative_flow':None if not d['ready'] or d['flow'] is None else d['flow']<-self.threshold,'ready':d['ready']};ci=self.d.put('LHS3',t,q,'tick',{'raw':v,'derived':d,'conditions':c},[rid,di])
  # LHS4 is the cumulative microscopic dependency. It is not a flat feature list.
  cumulative={'raw':v,'derived':d,'conditions':c,'families':{k:{n:(v[n] if n in v else d.get(n)) for n in names} for k,names in IMPLEMENTED_FAMILIES.items()},'source_ids':{'LHS1':rid,'LHS2':di,'LHS3':ci},'unimplemented_families':['F5','F6','F8','F9','F10','F11','F12']}
  li=self.d.put('LHS4',t,q,'cumulative',cumulative,[rid,di,ci])
  r=self.prev.get('RHS2');fresh=r is not None and 0<=t-r[0]<=120000
  for f in range(1,8):
   name=f'F{f}';mode=RHS_MODE[name];use_rhs=mode in ('live_rhs2','confirmed_direction');use_lhs=f!=1
   payload={'kind':'function_input','lhs4_id':li if use_lhs else None,'rhs2_id':r[1] if use_rhs and fresh else None,'lhs4':cumulative if use_lhs else None,'rhs2':r[2] if use_rhs and fresh else None,'lhs2_families':LHS_FAMILIES.get(name,[]),'selected_lhs4_families':{k:cumulative['families'][k] for k in LHS_FAMILIES.get(name,[]) if k in cumulative['families']},'rhs_mode':mode,'stored_rhs_parameters':None,'unresolved':UNRESOLVED.get(name,[]),'executable':False}
   if mode=='confirmed_direction':payload['human_confirmation']=None
   if mode=='stored_parameters':payload['unresolved'].append('stored_rhs_parameters')
   self.d.put(name,t,q,'input',payload,([li] if use_lhs else [])+([r[1]] if use_rhs and fresh else []))
 def flush(self):
  if not self.secticks:return
  a=self.secticks;b=sum(z[2]['buy_qty'] for z in a);s=sum(z[2]['sell_qty'] for z in a)
  self.d.put('LHS2',self.sec+1000,0,'1s',{'price':a[-1][2]['price'],'high':max(z[2]['price'] for z in a),'low':min(z[2]['price'] for z in a),'flow':imb(b,s),'tick_count':len(a)},[z[3] for z in a]);self.secticks=[];self.sec=None

def file_hash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def build(rhs,lhs,out,instrument,tick=.25,time_mode='close',window=5):
 if os.path.exists(out):raise FileExistsError('Use a new database; no append/resume')
 if time_mode not in ('open','close'):raise ValueError('explicit timestamp convention required')
 if tick<=0 or window<2:raise ValueError('invalid tick/window')
 d=DB(out)
 try:
  e=Engine(d,tick,window);d.meta('config',{'version':VERSION,'instrument':instrument,'tick':tick,'time_mode':time_mode,'window':window});d.meta('inputs',{str(Path(p).name):file_hash(p) for p in (rhs,lhs)})
  a=iter(parse(rhs,'RHS5',instrument,tick,time_mode));b=iter(parse(lhs,'LHS1',instrument,tick,time_mode));x=next(a,None);y=next(b,None);count=0
  while x or y:
   if x and (not y or x[0]<=y[0]):e.bar(x[0],x[2]);x=next(a,None)
   else:e.tick_event(*y);y=next(b,None)
   count+=1
   if count%5000==0:d.c.commit()
  e.flush();d.close()
 except BaseException:
  d.c.close();Path(out).unlink(missing_ok=True);raise

def export(db,out):
 c=sqlite3.connect(db);p=Path(out);p.mkdir(exist_ok=False)
 groups=c.execute('SELECT DISTINCT layer,res FROM records ORDER BY layer,res').fetchall()
 for layer,res in groups:
  rows=c.execute('SELECT id,ts,seq,payload FROM records WHERE layer=? AND res=? ORDER BY ts,seq',(layer,res)).fetchall();data=[(i,t,q,json.loads(v)) for i,t,q,v in rows]
  keys=sorted(set().union(*(set(x[3]) for x in data)));nested=any(isinstance(x[3].get(k),dict) for x in data for k in keys)
  if nested:
   keys=[f'{k}.{j}' for k in keys for j in sorted(set().union(*(set(x[3].get(k,{}) or {}) for x in data)))]
  with open(p/f'{layer}_{res}.csv','w',newline='') as f:
   w=csv.writer(f);w.writerow(['record_id','ts_ms','seq']+keys)
   for i,t,q,v in data:
    def val(k):
     if '.' in k:
      a,b=k.split('.');return v.get(a,{}).get(b)
     x=v.get(k);return dump(x) if isinstance(x,(dict,list)) else x
    w.writerow([i,t,q]+[val(k) for k in keys])
 with open(p/'edges.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['child_id','parent_id']);w.writerows(c.execute('SELECT child,parent FROM edges ORDER BY child,parent'))
 c.close()

def trace(db,ids):
 c=sqlite3.connect(db);out={};stack=list(ids)
 while stack:
  i=stack.pop()
  if i in out:continue
  row=c.execute('SELECT layer,ts,seq,res,payload FROM records WHERE id=?',(i,)).fetchone()
  if row is None:raise KeyError(i)
  ps=[r[0] for r in c.execute('SELECT parent FROM edges WHERE child=?',(i,))];out[i]={'layer':row[0],'ts':row[1],'seq':row[2],'res':row[3],'payload':json.loads(row[4]),'parents':ps};stack.extend(ps)
 c.close();return out
