"""Convert externally verified paired counterfactual evidence into frozen DNN feedback."""
import json, math
from pathlib import Path

FUNCTIONS={f'F{i}' for i in range(1,8)}
def build_feedback(evidence, function, cutoff_ms, scale):
    if function not in FUNCTIONS or type(cutoff_ms) is not int or cutoff_ms<=0: raise ValueError('invalid function/cutoff')
    scale=float(scale)
    if not math.isfinite(scale) or scale<=0: raise ValueError('invalid utility scale')
    seen=set(); result=[]
    for e in evidence:
        if e.get('function')!=function: raise ValueError('mixed function evidence')
        sid=e.get('sample_id')
        if not isinstance(sid,str) or not sid.strip() or sid in seen: raise ValueError('invalid or duplicate sample id')
        if e.get('method')!='verified_counterfactual' or e.get('source_level') not in ('function_rl','marl'): raise ValueError('unverified attribution')
        if any(not isinstance(e.get(k),str) or not e[k].strip() for k in ('policy_version','evidence_id')): raise ValueError('missing provenance')
        end=e.get('feedback_end_ms')
        if type(end) is not int or end<0 or end>=cutoff_ms: raise ValueError('feedback crosses cutoff')
        actual=float(e['observed_utility']); counter=float(e['counterfactual_utility'])
        if not math.isfinite(actual) or not math.isfinite(counter): raise ValueError('nonfinite utility')
        seen.add(sid)
        result.append({'schema':'counterfactual_v1','sample_id':sid,'function':function,
            'score':max(-1.,min(1.,(actual-counter)/scale)),
            'feedback_end_ms':end,'source_level':e['source_level'],'policy_version':e['policy_version'],
            'attribution_method':e['method'],'evidence_id':e['evidence_id']})
    return result

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def main():
    import argparse
    from g1.training import atomic_lines
    p=argparse.ArgumentParser(); p.add_argument('--evidence',required=True); p.add_argument('--function',required=True)
    p.add_argument('--cutoff-ms',required=True,type=int); p.add_argument('--utility-scale',required=True,type=float); p.add_argument('--output',required=True)
    a=p.parse_args(); atomic_lines(Path(a.output),build_feedback(read_jsonl(a.evidence),a.function,a.cutoff_ms,a.utility_scale))
if __name__=='__main__': main()
