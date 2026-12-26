#!/usr/bin/env python3
"""Generate V15 causal trajectories and optionally wire them into V14 backend config."""
import argparse,json
from g1.trajectory_v15 import generate,backend_config
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--config',required=True); p.add_argument('--output',required=True)
p.add_argument('--backend-base'); p.add_argument('--backend-output')
a=p.parse_args()
if bool(a.backend_base)!=bool(a.backend_output): p.error('supply both backend arguments')
m=generate(json.load(open(a.config)),a.output)
if a.backend_base: backend_config(a.backend_base,a.output,a.backend_output)
print(json.dumps(m,indent=2))
