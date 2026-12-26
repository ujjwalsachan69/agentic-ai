"""V15 causal single-contract historical bid/ask replay. No broker or live orders."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Quote:
    ts_ms:int
    bid:float
    ask:float
    @property
    def mid(self): return (self.bid+self.ask)/2

@dataclass(frozen=True)
class SimConfig:
    tick_size:float=.25
    tick_value:float=.50
    fee_per_side:float=0.
    slippage_ticks:int=0
    latency_ms:int=0
    reward_scale:float=1.
    gamma:float=.99
    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.tick_size,self.tick_value,self.fee_per_side,self.reward_scale,self.gamma)): raise ValueError('nonfinite simulator config')
        if self.tick_size<=0 or self.tick_value<=0 or self.fee_per_side<0 or self.reward_scale<=0 or not 0<=self.gamma<=1: raise ValueError('invalid simulator config')
        if type(self.latency_ms)!=int or self.latency_ms<0 or type(self.slippage_ticks)!=int or self.slippage_ticks<0: raise ValueError('latency/slippage must be nonnegative integers')

class MarketSimulator:
    """One position max. Buy at ask, sell at bid, adverse slippage and per-side fees."""
    def __init__(self, config):
        self.c=config; self.position=0; self.cash=0.; self.entry_price=None; self.entry_ms=None
        self.last_fill_ms=None; self.fills=[]; self.pending=None
    def equity(self,q): return self.cash+self.position*q.mid/self.c.tick_size*self.c.tick_value
    def unrealized_ticks(self,q): return 0. if not self.position else self.position*(q.mid-self.entry_price)/self.c.tick_size
    def request(self,target,ts):
        if target not in (-1,0,1) or self.pending: raise ValueError('invalid target or pending order')
        if target==self.position: return
        if self.position and target!=0: raise ValueError('reversal must close first')
        self.pending=(target,ts)
    def execute(self,q,forced=False):
        if self.pending is None: return None
        target,submitted=self.pending
        if not forced and (q.ts_ms<=submitted or q.ts_ms<submitted+self.c.latency_ms): return None
        delta=target-self.position
        if abs(delta)!=1: raise ValueError('one contract only')
        price=q.ask+self.c.slippage_ticks*self.c.tick_size if delta>0 else q.bid-self.c.slippage_ticks*self.c.tick_size
        self.cash-=delta*price/self.c.tick_size*self.c.tick_value+self.c.fee_per_side
        old=self.position; self.position=target
        if not old: self.entry_price=price; self.entry_ms=q.ts_ms
        if not target: self.entry_price=None; self.entry_ms=None
        self.last_fill_ms=q.ts_ms; self.pending=None
        fill={'ts_ms':q.ts_ms,'submitted_ms':submitted,'side':'buy' if delta>0 else 'sell','price':price,'fee':self.c.fee_per_side,'position':target,'forced':forced}
        self.fills.append(fill); return fill
    def force_flat(self,q):
        self.pending=None
        if self.position:
            self.request(0,q.ts_ms); self.execute(q,forced=True)
        return self.equity(q)

def resolve_target(position,actions):
    """Pair majority proposes direction; MARL entry/exit explicitly gates execution."""
    pairs=[actions[f'F{i}-F{i+1}'] for i in range(1,7)]
    vote=pairs.count(1)-pairs.count(2)
    if position:
        return 0 if actions['exit']==1 else position
    if actions['entry']!=1 or vote==0: return 0
    return 1 if vote>0 else -1
